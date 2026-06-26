from __future__ import annotations

import csv
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import socket
import subprocess
import time
from typing import Any

from .analysis.mac_model import attention_cost
from .analysis.report import summarize_iterations, write_report
from .backends import BackendError, select_backend
from .config import BenchmarkConfig
from .environment import collect_environment
from .telemetry.nvml_sampler import NVMLTelemetrySampler
from .timing import IterationRecord
from .workload import StageShape, select_stage, stage_shapes


class RunError(RuntimeError):
    """Raised for target-only benchmark execution errors."""


def create_result_dir(base: Path, prefix: str) -> Path:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    for suffix in range(100):
        name = f"{timestamp}_{prefix}" if suffix == 0 else f"{timestamp}_{prefix}_{suffix:02d}"
        candidate = base / name
        if not candidate.exists():
            candidate.mkdir(parents=True)
            (candidate / "logs").mkdir()
            return candidate
    raise RunError(f"Could not create a unique result directory under {base}")


def run_benchmark(
    cfg: BenchmarkConfig,
    *,
    mode: str,
    stage: int | None,
    replicas: int,
    warmup_sec: float | None,
    steady_sec: float | None,
    stage_dwell_sec: float | None,
    cycles: int | None,
    gpu_index: int,
    allow_backend_fallback: bool,
) -> Path:
    torch = _require_cuda_torch(gpu_index)
    backend_cfg = cfg.backend
    if allow_backend_fallback:
        from dataclasses import replace

        backend_cfg = replace(backend_cfg, allow_backend_fallback=True)
    backend = select_backend(backend_cfg)
    try:
        backend.smoke_test()
    except BackendError:
        raise
    except Exception as exc:
        raise RunError(f"Backend smoke test failed: {exc!r}") from exc

    if replicas not in cfg.replicas.allowed:
        raise RunError(f"replicas must be one of {cfg.replicas.allowed}")

    result_dir = create_result_dir(cfg.output.directory, f"{mode}_r{replicas}")
    metadata = _metadata(cfg, mode, stage, replicas, backend.info.actual_backend or backend.name, gpu_index)
    environment = collect_environment(gpu_index)
    (result_dir / "environment.json").write_text(json.dumps(environment, indent=2, sort_keys=True), encoding="utf-8")
    (result_dir / "run_metadata.json").write_text(json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8")
    (result_dir / "resolved_config.yaml").write_text(json.dumps(cfg.raw, indent=2, sort_keys=True), encoding="utf-8")

    sampler = NVMLTelemetrySampler(gpu_index=gpu_index, interval_ms=cfg.telemetry.interval_ms)
    sampler.start()
    iterations: list[IterationRecord] = []
    try:
        schedule = _schedule(cfg, mode=mode, stage=stage, stage_dwell_sec=stage_dwell_sec, cycles=cycles)
        warmup = cfg.timing.warmup_sec if warmup_sec is None else warmup_sec
        steady = cfg.timing.steady_sec if steady_sec is None else steady_sec
        if warmup > 0:
            _execute_schedule(torch, backend, schedule, replicas, duration_sec=warmup, measure=False, start_index=0)
        iterations = _execute_schedule(torch, backend, schedule, replicas, duration_sec=steady, measure=True, start_index=0)
    finally:
        sampler.stop()

    _write_iterations(result_dir / "iterations.csv", iterations)
    _write_telemetry(result_dir / "telemetry.csv", sampler.samples())
    summary = summarize_iterations([asdict(record) for record in iterations], cfg.analysis.latency_spike_mad_multiplier)
    _add_cost_summary(summary, cfg, iterations, replicas)
    write_report(result_dir, summary, metadata)
    return result_dir


def calibrate_replicas(cfg: BenchmarkConfig, *, gpu_index: int, replicas: list[int]) -> dict[str, Any]:
    if set(replicas) - set(cfg.replicas.allowed):
        raise RunError(f"replicas must be selected from {cfg.replicas.allowed}")
    _require_cuda_torch(gpu_index)
    return {
        "gpu_index": gpu_index,
        "requested_replicas": replicas,
        "message": "Run short fixed-stage measurements for each replica count and compare telemetry power against the enforced limit.",
    }


def _require_cuda_torch(gpu_index: int):
    try:
        import torch
    except Exception as exc:
        raise RunError(f"PyTorch import failed. Install CUDA-enabled PyTorch on the target workstation: {exc!r}") from exc
    if not torch.cuda.is_available():
        raise RunError("CUDA is not available. This benchmark command must be run on the lab workstation, not the laptop.")
    if gpu_index >= torch.cuda.device_count():
        raise RunError(f"GPU index {gpu_index} is out of range; torch sees {torch.cuda.device_count()} CUDA devices.")
    torch.cuda.set_device(gpu_index)
    return torch


def _schedule(
    cfg: BenchmarkConfig,
    *,
    mode: str,
    stage: int | None,
    stage_dwell_sec: float | None,
    cycles: int | None,
) -> list[tuple[StageShape, float | None]]:
    if mode == "fixed":
        if stage is None:
            raise RunError("--stage is required for fixed mode")
        return [(select_stage(cfg.workload, stage), None)]
    if mode == "stage-cycle":
        dwell = cfg.timing.stage_dwell_sec if stage_dwell_sec is None else stage_dwell_sec
        cycle_count = cfg.timing.cycles if cycles is None else cycles
        return [(shape, dwell) for _ in range(cycle_count) for shape in stage_shapes(cfg.workload)]
    raise RunError(f"Unsupported mode {mode!r}")


def _execute_schedule(torch, backend, schedule: list[tuple[StageShape, float | None]], replicas: int, *, duration_sec: float, measure: bool, start_index: int) -> list[IterationRecord]:
    records: list[IterationRecord] = []
    deadline = time.monotonic() + duration_sec
    index = start_index
    while time.monotonic() < deadline:
        for shape, dwell in schedule:
            stage_deadline = deadline if dwell is None else min(deadline, time.monotonic() + dwell)
            tensors = [_allocate_tensors(torch, shape) for _ in range(replicas)]
            while time.monotonic() < stage_deadline:
                host_start = time.monotonic_ns()
                start_event = torch.cuda.Event(enable_timing=True)
                end_event = torch.cuda.Event(enable_timing=True)
                err: str | None = None
                finite = True
                fingerprint = None
                try:
                    start_event.record()
                    outputs = [backend.run_attention(q, k, v, causal=shape.causal) for q, k, v in tensors]
                    end_event.record()
                    torch.cuda.synchronize()
                    duration_us = start_event.elapsed_time(end_event) * 1000.0
                    finite = all(bool(torch.isfinite(output).all().item()) for output in outputs)
                    fingerprint = _fingerprint(torch, outputs[0])
                except Exception as exc:
                    torch.cuda.synchronize()
                    duration_us = None
                    finite = False
                    err = repr(exc)
                host_end = time.monotonic_ns()
                if measure:
                    records.append(
                        IterationRecord(
                            iteration_index=index,
                            stage=shape.stage,
                            replica_count=replicas,
                            backend=backend.name,
                            host_start_timestamp_ns=host_start,
                            host_end_timestamp_ns=host_end,
                            cuda_duration_us=duration_us,
                            finite_output=finite,
                            output_fingerprint=fingerprint,
                            validation_status="ok" if finite and err is None else "failed",
                            error_text=err,
                        )
                    )
                    index += 1
    return records


def _allocate_tensors(torch, shape: StageShape):
    q = torch.randn(
        (shape.batch_size, shape.query_length, shape.query_heads, shape.head_dim),
        device="cuda",
        dtype=torch.bfloat16,
    )
    k = torch.randn(
        (shape.batch_size, shape.kv_length, shape.kv_heads, shape.head_dim),
        device="cuda",
        dtype=torch.bfloat16,
    )
    v = torch.randn_like(k)
    return q, k, v


def _fingerprint(torch, tensor) -> str:
    flat = tensor.detach().flatten()
    count = min(64, flat.numel())
    if count == 0:
        return "empty"
    sample = flat[:count].to("cpu", dtype=torch.float32).numpy().tobytes()
    return hashlib.sha256(sample).hexdigest()


def _write_iterations(path: Path, records: list[IterationRecord]) -> None:
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(IterationRecord.__dataclass_fields__.keys()))
        writer.writeheader()
        for record in records:
            writer.writerow(asdict(record))


def _write_telemetry(path: Path, samples) -> None:
    with path.open("w", newline="", encoding="utf-8") as fh:
        fieldnames = list(samples[0].__dataclass_fields__.keys()) if samples else []
        if not fieldnames:
            fieldnames = [
                "monotonic_timestamp_ns",
                "wall_clock_timestamp",
                "power_watts",
                "enforced_power_limit_watts",
                "temperature_c",
                "fan_speed_pct",
                "sm_clock_mhz",
                "memory_clock_mhz",
                "gpu_utilization_pct",
                "memory_utilization_pct",
                "pstate",
                "memory_total_mb",
                "memory_used_mb",
                "throttle_reasons_raw",
                "throttle_reasons",
                "warning",
            ]
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for sample in samples:
            writer.writerow(asdict(sample))


def _metadata(cfg: BenchmarkConfig, mode: str, stage: int | None, replicas: int, backend: str, gpu_index: int) -> dict[str, Any]:
    return {
        "config_name": cfg.name,
        "mode": mode,
        "stage": stage,
        "replica_count": replicas,
        "backend": backend,
        "gpu_index": gpu_index,
        "random_seed": cfg.correctness.seed,
        "hostname": socket.gethostname(),
        "platform": platform.platform(),
        "git_commit": _git(["rev-parse", "HEAD"]),
        "git_dirty": bool(_git(["status", "--short"])),
        "start_timestamp": datetime.now(timezone.utc).isoformat(),
        "temperature_policy": cfg.temperature.policy,
    }


def _git(args: list[str]) -> str | None:
    try:
        completed = subprocess.run(["git", *args], capture_output=True, text=True, check=False, timeout=10)
    except Exception:
        return None
    value = completed.stdout.strip()
    return value or None


def _add_cost_summary(summary: dict[str, Any], cfg: BenchmarkConfig, records: list[IterationRecord], replicas: int) -> None:
    by_stage: dict[int, list[float]] = {}
    for record in records:
        if record.cuda_duration_us is not None:
            by_stage.setdefault(record.stage, []).append(record.cuda_duration_us)
    costs = {}
    for shape in stage_shapes(cfg.workload):
        cost = attention_cost(shape)
        durations = by_stage.get(shape.stage, [])
        mean_duration = sum(durations) / len(durations) if durations else 0.0
        costs[str(shape.stage)] = {
            "macs_per_call": cost.attention_macs,
            "flops_per_call": cost.attention_flops,
            "effective_tmac_s": cost.tmac_per_second(mean_duration, replicas),
            "effective_tflop_s": cost.tflop_per_second(mean_duration, replicas),
            "nominal_mac_utilization": None
            if not cfg.analysis.nominal_bf16_peak_tflops
            else cost.tflop_per_second(mean_duration, replicas) / cfg.analysis.nominal_bf16_peak_tflops,
        }
    summary["attention_costs"] = costs
