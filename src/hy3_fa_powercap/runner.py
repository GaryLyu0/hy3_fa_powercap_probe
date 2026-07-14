from __future__ import annotations

import csv
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
import logging
from pathlib import Path
import platform
import socket
import subprocess
import sys
import time
from typing import Any

from .analysis.mac_model import attention_cost
from .analysis.report import summarize_iterations, write_report
from .backends import BackendError, select_backend
from .calibration import calibration_decision
from .config import BenchmarkConfig
from .correctness import compare_samples, deterministic_sample_indices, sample_output
from .environment import collect_environment
from .golden import (
    GoldenError,
    build_golden_document,
    index_golden_samples,
    load_golden,
    save_golden,
    validate_golden_metadata,
)
from .schedule import ScheduleEntry, ScheduleError, build_schedule, resolve_steady_duration
from .telemetry.nvml_sampler import NVMLTelemetrySampler
from .telemetry.summary import summarize_telemetry
from .temperature import (
    NVMLTemperatureProvider,
    TemperatureGateError,
    apply_temperature_policy,
)
from .timing import IterationRecord
from .workload import StageShape, stage_shapes


LOG = logging.getLogger(__name__)


class RunError(RuntimeError):
    """Raised for target-only benchmark execution errors."""


def create_result_dir(base: Path, prefix: str) -> Path:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    for suffix in range(100):
        name = f"{timestamp}_{prefix}" if suffix == 0 else f"{timestamp}_{prefix}_{suffix:02d}"
        candidate = base / name
        if not candidate.exists():
            _prepare_result_dir(candidate)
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
    stage_cycle_steady_sec: float | None = None,
    gpu_index: int,
    allow_backend_fallback: bool,
    result_dir: Path | None = None,
    save_golden_path: Path | None = None,
    load_golden_path: Path | None = None,
    overwrite_golden: bool = False,
    allow_golden_metadata_mismatch: bool = False,
    temperature_policy: str | None = None,
    temperature_gate_below_c: float | None = None,
    temperature_gate_timeout_sec: float = 900.0,
    temperature_gate_interval_sec: float = 5.0,
    temperature_gate_timeout_policy: str = "fail",
    allow_temperature_gate_bypass: bool = False,
) -> Path:
    if save_golden_path is not None and save_golden_path.exists() and not overwrite_golden:
        raise RunError(
            f"Golden file already exists: {save_golden_path}. Pass --overwrite-golden to replace it."
        )
    loaded_golden_document: dict[str, Any] | None = None
    if load_golden_path is not None:
        try:
            loaded_golden_document = load_golden(load_golden_path)
        except GoldenError as exc:
            raise RunError(str(exc)) from exc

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
    try:
        schedule = build_schedule(
            cfg,
            mode=mode,
            stage=stage,
            stage_dwell_sec=stage_dwell_sec,
            cycles=cycles,
        )
        steady = resolve_steady_duration(
            cfg,
            mode=mode,
            schedule=schedule,
            steady_sec=steady_sec,
            stage_cycle_steady_sec=stage_cycle_steady_sec,
        )
    except ScheduleError as exc:
        raise RunError(str(exc)) from exc
    warmup = cfg.timing.warmup_sec if warmup_sec is None else warmup_sec
    if warmup < 0:
        raise RunError("warmup duration cannot be negative")

    if result_dir is None:
        result_dir = create_result_dir(cfg.output.directory, f"{mode}_r{replicas}")
    else:
        _prepare_result_dir(result_dir)

    metadata = _metadata(
        cfg,
        mode,
        stage,
        replicas,
        backend.info.actual_backend or backend.name,
        gpu_index,
    )
    metadata["planned_stage_schedule"] = _schedule_description(schedule)
    metadata["warmup_sec"] = warmup
    metadata["steady_sec"] = steady
    golden_expected_metadata = _golden_metadata(
        cfg, schedule, replicas, backend.info.actual_backend or backend.name
    )
    loaded_golden_samples: dict[tuple[int, int], dict[str, Any]] = {}
    golden_metadata_status: dict[str, Any] = {"status": "not-loaded", "mismatches": {}}
    if loaded_golden_document is not None:
        try:
            golden_metadata_status = validate_golden_metadata(
                loaded_golden_document,
                golden_expected_metadata,
                allow_mismatch=allow_golden_metadata_mismatch,
            )
            loaded_golden_samples = index_golden_samples(loaded_golden_document)
            sample_status = _validate_golden_sample_metadata(
                loaded_golden_samples,
                cfg,
                schedule,
                replicas,
                allow_mismatch=allow_golden_metadata_mismatch,
            )
            if sample_status["mismatches"]:
                golden_metadata_status["mismatches"].update(sample_status["mismatches"])
                golden_metadata_status["status"] = "mismatch-allowed"
        except GoldenError as exc:
            raise RunError(str(exc)) from exc
    metadata["golden"] = {
        "loaded_path": None if load_golden_path is None else str(load_golden_path),
        "saved_path": None if save_golden_path is None else str(save_golden_path),
        "metadata_status": golden_metadata_status,
    }
    _write_common_inputs(result_dir, cfg, metadata, gpu_index)

    small_validation = _validate_backend_small_shape(torch, backend, cfg)
    metadata["small_shape_validation"] = small_validation
    if small_validation["status"] != "passed":
        metadata["end_timestamp"] = datetime.now(timezone.utc).isoformat()
        _write_json(result_dir / "run_metadata.json", metadata)
        raise RunError(f"Small-shape backend validation failed: {small_validation}")

    resolved_temperature_policy = temperature_policy or cfg.temperature.policy
    metadata["temperature_policy"] = resolved_temperature_policy
    resolved_gate_below_c = (
        cfg.temperature.gate_below_c
        if temperature_gate_below_c is None
        else temperature_gate_below_c
    )
    temperature_provider = None
    temperature_provider_error: str | None = None
    try:
        temperature_provider = NVMLTemperatureProvider(gpu_index)
    except TemperatureGateError as exc:
        temperature_provider_error = str(exc)
    try:
        gate_metadata = apply_temperature_policy(
            policy=resolved_temperature_policy,
            gate_below_c=resolved_gate_below_c,
            timeout_sec=temperature_gate_timeout_sec,
            interval_sec=temperature_gate_interval_sec,
            timeout_policy=temperature_gate_timeout_policy,
            allow_bypass=allow_temperature_gate_bypass,
            provider=temperature_provider,
            provider_error=temperature_provider_error,
            logger=LOG,
        )
    except TemperatureGateError as exc:
        gate_metadata = {
            "policy": resolved_temperature_policy,
            "gate_below_c": resolved_gate_below_c,
            "initial_temperature_c": None,
            "benchmark_start_temperature_c": None,
            "wait_duration_sec": 0.0,
            "timeout_occurred": False,
            "bypass_used": False,
            "provider_error": temperature_provider_error,
            **exc.metadata,
            "error": str(exc),
        }
        metadata["temperature_gate"] = gate_metadata
        metadata["end_timestamp"] = datetime.now(timezone.utc).isoformat()
        _write_json(result_dir / "run_metadata.json", metadata)
        raise RunError(str(exc)) from exc
    finally:
        if temperature_provider is not None:
            temperature_provider.close()
    metadata["temperature_gate"] = gate_metadata
    _write_json(result_dir / "run_metadata.json", metadata)

    if warmup > 0:
        _execute_schedule(
            torch,
            backend,
            schedule,
            replicas,
            duration_sec=warmup,
            measure=False,
            start_index=0,
            cfg=cfg,
            complete_schedule=False,
        )

    sampler = NVMLTelemetrySampler(gpu_index=gpu_index, interval_ms=cfg.telemetry.interval_ms)
    telemetry_warning: str | None = None
    try:
        sampler.start()
    except Exception as exc:
        telemetry_warning = f"NVML telemetry unavailable: {exc!r}"
        LOG.warning(telemetry_warning)

    iterations: list[IterationRecord] = []
    executed_schedule: list[dict[str, Any]] = []
    saved_golden_samples: list[dict[str, Any]] = []
    try:
        iterations, executed_schedule = _execute_schedule(
            torch,
            backend,
            schedule,
            replicas,
            duration_sec=steady,
            measure=True,
            start_index=0,
            cfg=cfg,
            complete_schedule=mode == "stage-cycle" and stage_cycle_steady_sec is None,
            loaded_golden=loaded_golden_samples,
            saved_golden=saved_golden_samples,
        )
    finally:
        sampler.stop()

    samples = sampler.samples()
    _write_iterations(result_dir / "iterations.csv", iterations)
    _write_telemetry(result_dir / "telemetry.csv", samples)
    summary = summarize_iterations(
        [asdict(record) for record in iterations], cfg.analysis.latency_spike_mad_multiplier
    )
    telemetry_summary = summarize_telemetry(
        samples, power_cap_proximity_watts=cfg.telemetry.power_cap_proximity_watts
    )
    if telemetry_warning:
        telemetry_summary["warnings"] = [*telemetry_summary["warnings"], telemetry_warning]
    summary["telemetry"] = telemetry_summary
    _add_cost_summary(summary, cfg, iterations, replicas)
    post_run_error: str | None = None
    golden_summary = {
        "loaded_path": None if load_golden_path is None else str(load_golden_path),
        "saved_path": None,
        "metadata_status": golden_metadata_status,
    }
    if summary["cross_run_golden_mismatch_count"] > 0:
        post_run_error = (
            f"Cross-run golden comparison found {summary['cross_run_golden_mismatch_count']} mismatches"
        )
    if save_golden_path is not None:
        unsafe_counts = {
            key: summary[key]
            for key in (
                "intra_run_drift_mismatch_count",
                "cross_run_golden_mismatch_count",
                "nan_count",
                "inf_count",
                "finite_output_failures",
                "backend_errors",
                "cuda_errors",
            )
            if summary[key]
        }
        expected_sample_entries = len({entry.shape.stage for entry in schedule}) * replicas
        if len(saved_golden_samples) != expected_sample_entries:
            unsafe_counts["missing_sample_entries"] = (
                expected_sample_entries - len(saved_golden_samples)
            )
        if unsafe_counts:
            post_run_error = post_run_error or f"Refusing to save an invalid golden: {unsafe_counts}"
            golden_summary["save_status"] = "not-saved-invalid-run"
        else:
            try:
                document = build_golden_document(
                    golden_expected_metadata, saved_golden_samples
                )
                save_golden(save_golden_path, document, overwrite=overwrite_golden)
                golden_summary["saved_path"] = str(save_golden_path)
                golden_summary["save_status"] = "saved"
            except GoldenError as exc:
                post_run_error = str(exc)
                golden_summary["save_status"] = "not-saved-error"
    summary["golden"] = golden_summary
    metadata["golden"] = golden_summary
    metadata["executed_stage_schedule"] = executed_schedule
    metadata["end_timestamp"] = datetime.now(timezone.utc).isoformat()
    _write_json(result_dir / "run_metadata.json", metadata)
    write_report(result_dir, summary, metadata)
    if post_run_error is not None:
        raise RunError(post_run_error)
    return result_dir


def calibrate_replicas(
    cfg: BenchmarkConfig,
    *,
    gpu_index: int,
    replicas: list[int],
    stage: int = 5,
    warmup_sec: float = 10.0,
    steady_sec: float = 30.0,
    residency_threshold: float = 0.9,
    allow_backend_fallback: bool = False,
) -> Path:
    if set(replicas) - set(cfg.replicas.allowed):
        raise RunError(f"replicas must be selected from {cfg.replicas.allowed}")
    if not replicas:
        raise RunError("at least one replica count is required")
    if not 0.0 <= residency_threshold <= 1.0:
        raise RunError("residency threshold must be between 0 and 1")
    _require_cuda_torch(gpu_index)

    result_dir = create_result_dir(cfg.output.directory, f"calibration_stage{stage}")
    root_metadata = _metadata(cfg, "calibration", stage, 0, "per-candidate", gpu_index)
    root_metadata.update(
        {
            "candidate_replicas": sorted(set(replicas)),
            "residency_threshold": residency_threshold,
            "warmup_sec": warmup_sec,
            "steady_sec": steady_sec,
            "separate_cuda_streams": True,
        }
    )
    _write_common_inputs(result_dir, cfg, root_metadata, gpu_index)

    candidates: list[dict[str, Any]] = []
    candidate_dirs: list[Path] = []
    for replica_count in sorted(set(replicas)):
        LOG.info("Calibrating replica_count=%s at stage=%s", replica_count, stage)
        candidate_dir = result_dir / f"candidate_r{replica_count}"
        try:
            run_benchmark(
                cfg,
                mode="fixed",
                stage=stage,
                replicas=replica_count,
                warmup_sec=warmup_sec,
                steady_sec=steady_sec,
                stage_dwell_sec=None,
                cycles=None,
                gpu_index=gpu_index,
                allow_backend_fallback=allow_backend_fallback,
                result_dir=candidate_dir,
            )
            candidate_dirs.append(candidate_dir)
            summary = json.loads((candidate_dir / "summary.json").read_text(encoding="utf-8"))
            telemetry = summary.get("telemetry", {})
            latency = summary.get("latency", {})
            candidates.append(
                {
                    "replica_count": replica_count,
                    "result_directory": str(candidate_dir),
                    "error": None,
                    "power_avg_w": telemetry.get("power_avg_w"),
                    "power_p95_w": telemetry.get("power_p95_w"),
                    "enforced_power_limit_w": telemetry.get("enforced_power_limit_w"),
                    "power_cap_residency": telemetry.get("power_cap_residency"),
                    "software_power_cap_event_residency": telemetry.get(
                        "software_power_cap_event_residency"
                    ),
                    "sm_clock_avg_mhz": telemetry.get("sm_clock_avg_mhz"),
                    "sm_clock_min_mhz": telemetry.get("sm_clock_min_mhz"),
                    "latency_p50_us": latency.get("p50_us"),
                    "latency_p95_us": latency.get("p95_us"),
                    "latency_p99_us": latency.get("p99_us"),
                    "finite_output_failures": summary.get("finite_output_failures", 0),
                    "backend_errors": summary.get("backend_errors", 0),
                    "cuda_errors": summary.get("cuda_errors", 0),
                }
            )
        except Exception as exc:
            error = repr(exc)
            LOG.error("Calibration candidate r%s failed: %s", replica_count, error)
            candidates.append(
                {
                    "replica_count": replica_count,
                    "result_directory": str(candidate_dir),
                    "error": error,
                    "power_avg_w": None,
                    "power_p95_w": None,
                    "enforced_power_limit_w": None,
                    "power_cap_residency": None,
                    "software_power_cap_event_residency": None,
                    "sm_clock_avg_mhz": None,
                    "sm_clock_min_mhz": None,
                    "latency_p50_us": None,
                    "latency_p95_us": None,
                    "latency_p99_us": None,
                    "finite_output_failures": 0,
                    "backend_errors": int("cuda" not in error.lower()),
                    "cuda_errors": int("cuda" in error.lower()),
                }
            )

    decision = calibration_decision(
        candidates, residency_threshold=residency_threshold
    )
    selected = decision["selected_replica_count"]
    calibration_summary = {
        "stage": stage,
        "gpu_index": gpu_index,
        "residency_threshold": residency_threshold,
        **decision,
        "candidates": candidates,
    }
    _combine_csv(candidate_dirs, "iterations.csv", result_dir / "iterations.csv")
    _combine_csv(candidate_dirs, "telemetry.csv", result_dir / "telemetry.csv")
    _write_json(result_dir / "calibration_summary.json", calibration_summary)
    _write_json(result_dir / "summary.json", calibration_summary)
    root_metadata["selected_replica_count"] = selected
    root_metadata["end_timestamp"] = datetime.now(timezone.utc).isoformat()
    _write_json(result_dir / "run_metadata.json", root_metadata)
    report = _calibration_markdown(calibration_summary)
    (result_dir / "calibration_report.md").write_text(report, encoding="utf-8")
    (result_dir / "report.md").write_text(report, encoding="utf-8")
    return result_dir


def smoke_backend(
    cfg: BenchmarkConfig,
    *,
    gpu_index: int,
    level: str,
    query_length: int,
    kv_length: int,
    allow_backend_fallback: bool,
) -> dict[str, Any]:
    torch = _require_cuda_torch(gpu_index)
    backend_cfg = cfg.backend
    if allow_backend_fallback:
        from dataclasses import replace

        backend_cfg = replace(backend_cfg, allow_backend_fallback=True)
    backend = select_backend(backend_cfg)
    backend.smoke_test()
    result = {
        "level": level,
        "backend_requested": cfg.backend.requested,
        "backend_actual": backend.info.actual_backend or backend.name,
        "gpu_index": gpu_index,
        "tiny_smoke": "passed",
    }
    if level == "representative":
        if query_length <= 0 or kv_length < query_length:
            raise RunError("representative smoke requires 0 < query_length <= kv_length")
        shape = StageShape(
            stage=0,
            batch_size=cfg.workload.batch_size,
            query_heads=cfg.workload.query_heads,
            kv_heads=cfg.workload.kv_heads,
            head_dim=cfg.workload.head_dim,
            query_length=query_length,
            kv_length=kv_length,
            history_length=kv_length - query_length,
            causal=cfg.workload.causal,
            dtype=cfg.workload.dtype,
        )
        q, k, v = _allocate_tensors(torch, shape, seed=cfg.correctness.seed)
        output = backend.run_attention(q, k, v, causal=shape.causal)
        torch.cuda.synchronize()
        result.update(
            {
                "representative_smoke": "passed",
                "query_length": shape.query_length,
                "kv_length": shape.kv_length,
                "query_heads": shape.query_heads,
                "kv_heads": shape.kv_heads,
                "head_dim": shape.head_dim,
                "dtype": shape.dtype,
                "causal": shape.causal,
                "output_finite": bool(torch.isfinite(output).all().item()),
            }
        )
        if not result["output_finite"]:
            raise RunError("representative smoke produced non-finite output")
    return result


def _prepare_result_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=False)
    (path / "logs").mkdir()


def _write_common_inputs(
    result_dir: Path, cfg: BenchmarkConfig, metadata: dict[str, Any], gpu_index: int
) -> None:
    _write_json(result_dir / "environment.json", collect_environment(gpu_index))
    _write_json(result_dir / "run_metadata.json", metadata)
    _write_yaml(result_dir / "resolved_config.yaml", cfg.raw)
    (result_dir / "command.txt").write_text(
        subprocess.list2cmdline(sys.argv) + "\n", encoding="utf-8"
    )


def _write_yaml(path: Path, data: dict[str, Any]) -> None:
    try:
        import yaml  # type: ignore
    except ModuleNotFoundError as exc:
        raise RunError("PyYAML is required to write resolved_config.yaml") from exc
    path.write_text(
        yaml.safe_dump(data, sort_keys=False, default_flow_style=False), encoding="utf-8"
    )


def _require_cuda_torch(gpu_index: int):
    try:
        import torch
    except Exception as exc:
        raise RunError(
            f"PyTorch import failed. Install CUDA-enabled PyTorch on the target workstation: {exc!r}"
        ) from exc
    if not torch.cuda.is_available():
        raise RunError(
            "CUDA is not available. This benchmark command must be run on the lab workstation, not the laptop."
        )
    if gpu_index < 0 or gpu_index >= torch.cuda.device_count():
        raise RunError(
            f"GPU index {gpu_index} is out of range; torch sees {torch.cuda.device_count()} CUDA devices."
        )
    torch.cuda.set_device(gpu_index)
    return torch


def _execute_schedule(
    torch,
    backend,
    schedule: list[ScheduleEntry],
    replicas: int,
    *,
    duration_sec: float,
    measure: bool,
    start_index: int,
    cfg: BenchmarkConfig,
    complete_schedule: bool,
    loaded_golden: dict[tuple[int, int], dict[str, Any]] | None = None,
    saved_golden: list[dict[str, Any]] | None = None,
) -> tuple[list[IterationRecord], list[dict[str, Any]]]:
    records: list[IterationRecord] = []
    executed: list[dict[str, Any]] = []
    deadline = time.monotonic() + duration_sec
    index = start_index
    streams = [torch.cuda.Stream() for _ in range(replicas)]
    intra_run_golden: dict[tuple[int, int], Any] = {}
    loaded_golden = loaded_golden or {}
    saved_keys: set[tuple[int, int]] = set()

    while complete_schedule or time.monotonic() < deadline:
        for entry in schedule:
            if not complete_schedule and time.monotonic() >= deadline:
                break
            stage_started_ns = time.monotonic_ns()
            tensors = [
                _allocate_tensors(
                    torch,
                    entry.shape,
                    seed=cfg.correctness.seed + entry.shape.stage * 100 + replica_index,
                )
                for replica_index in range(replicas)
            ]
            stage_deadline = (
                deadline
                if entry.dwell_sec is None
                else (
                    time.monotonic() + entry.dwell_sec
                    if complete_schedule
                    else min(deadline, time.monotonic() + entry.dwell_sec)
                )
            )
            stage_iterations = 0
            while time.monotonic() < stage_deadline:
                host_start = time.monotonic_ns()
                start_event = torch.cuda.Event(enable_timing=True)
                end_events = [torch.cuda.Event(enable_timing=True) for _ in range(replicas)]
                err: str | None = None
                duration_us: float | None = None
                stats = {
                    "mismatch_count": 0,
                    "intra_run_drift_mismatch_count": 0,
                    "cross_run_golden_mismatch_count": 0,
                    "nan_count": 0,
                    "inf_count": 0,
                    "finite_failure_count": 0,
                    "backend_error_count": 0,
                    "cuda_error_count": 0,
                }
                fingerprints: list[str] = []
                outputs: list[Any] = []
                try:
                    start_event.record()
                    for replica_index, (stream, tensor_group, end_event) in enumerate(
                        zip(streams, tensors, end_events)
                    ):
                        stream.wait_event(start_event)
                        with torch.cuda.stream(stream):
                            q, k, v = tensor_group
                            outputs.append(
                                backend.run_attention(q, k, v, causal=entry.shape.causal)
                            )
                            end_event.record(stream)
                    for end_event in end_events:
                        end_event.synchronize()
                    duration_us = max(
                        start_event.elapsed_time(end_event) for end_event in end_events
                    ) * 1000.0
                    if measure:
                        for replica_index, output in enumerate(outputs):
                            key = (entry.shape.stage, replica_index)
                            loaded_entry = loaded_golden.get(key)
                            indices = (
                                loaded_entry["indices"]
                                if loaded_entry is not None
                                else deterministic_sample_indices(
                                    int(output.numel()),
                                    cfg.correctness.sample_count,
                                    cfg.correctness.seed
                                    + entry.shape.stage * 100
                                    + replica_index,
                                )
                            )
                            actual = sample_output(torch, output, indices)
                            if key not in intra_run_golden:
                                intra_run_golden[key] = actual.clone()
                            intra_result = compare_samples(
                                torch,
                                actual,
                                intra_run_golden[key],
                                atol=cfg.correctness.atol,
                                rtol=cfg.correctness.rtol,
                            )
                            fingerprints.append(intra_result["fingerprint"])
                            stats["intra_run_drift_mismatch_count"] += int(
                                intra_result["mismatch_count"]
                            )
                            stats["nan_count"] += int(intra_result["nan_count"])
                            stats["inf_count"] += int(intra_result["inf_count"])
                            stats["finite_failure_count"] += int(
                                intra_result["finite_failure_count"]
                            )
                            if loaded_entry is not None:
                                expected = torch.tensor(
                                    loaded_entry["values"], dtype=torch.float32
                                )
                                cross_result = compare_samples(
                                    torch,
                                    actual,
                                    expected,
                                    atol=cfg.correctness.atol,
                                    rtol=cfg.correctness.rtol,
                                )
                                stats["cross_run_golden_mismatch_count"] += int(
                                    cross_result["mismatch_count"]
                                )
                            if saved_golden is not None and key not in saved_keys:
                                saved_golden.append(
                                    {
                                        "stage": entry.shape.stage,
                                        "kv_length": entry.shape.kv_length,
                                        "replica_index": replica_index,
                                        "indices": indices,
                                        "values": [float(value) for value in actual.tolist()],
                                    }
                                )
                                saved_keys.add(key)
                            stats["mismatch_count"] = (
                                stats["intra_run_drift_mismatch_count"]
                                + stats["cross_run_golden_mismatch_count"]
                            )
                except Exception as exc:
                    err = repr(exc)
                    stats["backend_error_count"] = int(isinstance(exc, BackendError))
                    stats["cuda_error_count"] = int("cuda" in err.lower())
                    stats["finite_failure_count"] += 1
                    try:
                        torch.cuda.synchronize()
                    except Exception as sync_exc:
                        stats["cuda_error_count"] += 1
                        err = f"{err}; synchronize failed: {sync_exc!r}"
                host_end = time.monotonic_ns()
                if measure:
                    fingerprint = (
                        hashlib.sha256("|".join(fingerprints).encode("ascii")).hexdigest()
                        if fingerprints
                        else None
                    )
                    valid = (
                        err is None
                        and stats["mismatch_count"] == 0
                        and stats["finite_failure_count"] == 0
                    )
                    records.append(
                        IterationRecord(
                            iteration_index=index,
                            stage=entry.shape.stage,
                            replica_count=replicas,
                            backend=backend.info.actual_backend or backend.name,
                            host_start_timestamp_ns=host_start,
                            host_end_timestamp_ns=host_end,
                            cuda_duration_us=duration_us,
                            timing_scope="whole_replica_group",
                            separate_cuda_streams=True,
                            finite_output=stats["finite_failure_count"] == 0,
                            output_fingerprint=fingerprint,
                            mismatch_count=stats["mismatch_count"],
                            intra_run_drift_mismatch_count=stats[
                                "intra_run_drift_mismatch_count"
                            ],
                            cross_run_golden_mismatch_count=stats[
                                "cross_run_golden_mismatch_count"
                            ],
                            nan_count=stats["nan_count"],
                            inf_count=stats["inf_count"],
                            finite_failure_count=stats["finite_failure_count"],
                            backend_error_count=stats["backend_error_count"],
                            cuda_error_count=stats["cuda_error_count"],
                            validation_status="ok" if valid else "failed",
                            error_text=err,
                        )
                    )
                    index += 1
                    stage_iterations += 1
            if measure:
                executed.append(
                    {
                        "cycle": entry.cycle,
                        "stage": entry.shape.stage,
                        "planned_dwell_sec": entry.dwell_sec,
                        "start_monotonic_ns": stage_started_ns,
                        "end_monotonic_ns": time.monotonic_ns(),
                        "iterations": stage_iterations,
                    }
                )
        if complete_schedule:
            break
    return records, executed


def _allocate_tensors(torch, shape: StageShape, *, seed: int):
    generator = torch.Generator(device="cuda")
    generator.manual_seed(seed)
    q = torch.randn(
        (shape.batch_size, shape.query_length, shape.query_heads, shape.head_dim),
        device="cuda",
        dtype=torch.bfloat16,
        generator=generator,
    )
    k = torch.randn(
        (shape.batch_size, shape.kv_length, shape.kv_heads, shape.head_dim),
        device="cuda",
        dtype=torch.bfloat16,
        generator=generator,
    )
    v = torch.randn(
        (shape.batch_size, shape.kv_length, shape.kv_heads, shape.head_dim),
        device="cuda",
        dtype=torch.bfloat16,
        generator=generator,
    )
    return q, k, v


def _validate_backend_small_shape(torch, backend, cfg: BenchmarkConfig) -> dict[str, Any]:
    try:
        import torch.nn.functional as F

        generator = torch.Generator(device="cuda")
        generator.manual_seed(cfg.correctness.seed)
        q = torch.randn((1, 32, 16, 128), device="cuda", dtype=torch.bfloat16, generator=generator)
        k = torch.randn((1, 32, 2, 128), device="cuda", dtype=torch.bfloat16, generator=generator)
        v = torch.randn((1, 32, 2, 128), device="cuda", dtype=torch.bfloat16, generator=generator)
        actual = backend.run_attention(q, k, v, causal=True)
        q_ref = q.transpose(1, 2)
        k_ref = k.transpose(1, 2).repeat_interleave(8, dim=1)
        v_ref = v.transpose(1, 2).repeat_interleave(8, dim=1)
        reference = F.scaled_dot_product_attention(
            q_ref, k_ref, v_ref, is_causal=True
        ).transpose(1, 2)
        torch.cuda.synchronize()
        close = torch.isclose(
            actual.float(),
            reference.float(),
            atol=cfg.correctness.atol,
            rtol=cfg.correctness.rtol,
            equal_nan=False,
        )
        mismatch_count = int((~close).sum().item())
        nan_count = int(torch.isnan(actual).sum().item())
        inf_count = int(torch.isinf(actual).sum().item())
        return {
            "status": "passed" if mismatch_count == 0 and nan_count == 0 and inf_count == 0 else "failed",
            "shape": [1, 32, 16, 128],
            "mismatch_count": mismatch_count,
            "nan_count": nan_count,
            "inf_count": inf_count,
            "atol": cfg.correctness.atol,
            "rtol": cfg.correctness.rtol,
        }
    except Exception as exc:
        return {"status": "error", "error": repr(exc)}


def _write_iterations(path: Path, records: list[IterationRecord]) -> None:
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(IterationRecord.__dataclass_fields__.keys()))
        writer.writeheader()
        for record in records:
            writer.writerow(asdict(record))


def _write_telemetry(path: Path, samples) -> None:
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
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for sample in samples:
            writer.writerow(asdict(sample))


def _metadata(
    cfg: BenchmarkConfig,
    mode: str,
    stage: int | None,
    replicas: int,
    backend: str,
    gpu_index: int,
) -> dict[str, Any]:
    return {
        "config_name": cfg.name,
        "mode": mode,
        "stage": stage,
        "replica_count": replicas,
        "backend_requested": cfg.backend.requested,
        "backend_actual": backend,
        "gpu_index": gpu_index,
        "random_seed": cfg.correctness.seed,
        "hostname": socket.gethostname(),
        "platform": platform.platform(),
        "git_commit": _git(["rev-parse", "HEAD"]),
        "git_dirty": bool(_git(["status", "--short"])),
        "start_timestamp": datetime.now(timezone.utc).isoformat(),
        "temperature_policy": cfg.temperature.policy,
        "separate_cuda_streams": True,
        "cuda_timing_scope": "whole_replica_group",
    }


def _git(args: list[str]) -> str | None:
    try:
        completed = subprocess.run(
            ["git", *args], capture_output=True, text=True, check=False, timeout=10
        )
    except Exception:
        return None
    value = completed.stdout.strip()
    return value or None


def _add_cost_summary(
    summary: dict[str, Any], cfg: BenchmarkConfig, records: list[IterationRecord], replicas: int
) -> None:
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
            "nominal_mac_utilization": (
                None
                if not cfg.analysis.nominal_bf16_peak_tflops
                else cost.tflop_per_second(mean_duration, replicas)
                / cfg.analysis.nominal_bf16_peak_tflops
            ),
        }
    summary["attention_costs"] = costs


def _schedule_description(schedule: list[ScheduleEntry]) -> list[dict[str, Any]]:
    return [
        {"cycle": entry.cycle, "stage": entry.shape.stage, "dwell_sec": entry.dwell_sec}
        for entry in schedule
    ]


def _golden_metadata(
    cfg: BenchmarkConfig,
    schedule: list[ScheduleEntry],
    replicas: int,
    backend_actual: str,
) -> dict[str, Any]:
    stages = []
    seen: set[int] = set()
    for entry in schedule:
        if entry.shape.stage not in seen:
            stages.append(
                {"stage": entry.shape.stage, "kv_length": entry.shape.kv_length}
            )
            seen.add(entry.shape.stage)
    canonical_config = json.dumps(
        cfg.raw, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode("utf-8")
    return {
        "repository_git_commit": _git(["rev-parse", "HEAD"]),
        "config_hash": hashlib.sha256(canonical_config).hexdigest(),
        "backend_actual": backend_actual,
        "dtype": cfg.workload.dtype,
        "batch_size": cfg.workload.batch_size,
        "query_heads": cfg.workload.query_heads,
        "kv_heads": cfg.workload.kv_heads,
        "head_dim": cfg.workload.head_dim,
        "query_length": cfg.workload.query_length,
        "stages": stages,
        "replica_count": replicas,
        "random_seed": cfg.correctness.seed,
        "sample_count": cfg.correctness.sample_count,
        "atol": cfg.correctness.atol,
        "rtol": cfg.correctness.rtol,
        "creation_timestamp": datetime.now(timezone.utc).isoformat(),
        "hostname": socket.gethostname(),
    }


def _validate_golden_sample_metadata(
    loaded: dict[tuple[int, int], dict[str, Any]],
    cfg: BenchmarkConfig,
    schedule: list[ScheduleEntry],
    replicas: int,
    *,
    allow_mismatch: bool,
) -> dict[str, Any]:
    mismatches: dict[str, Any] = {}
    unique_shapes = {entry.shape.stage: entry.shape for entry in schedule}
    expected_keys = {
        (stage, replica_index)
        for stage in unique_shapes
        for replica_index in range(replicas)
    }
    if set(loaded) != expected_keys:
        mismatches["sample_keys"] = {
            "golden": sorted(f"{stage}:{replica}" for stage, replica in loaded),
            "current": sorted(f"{stage}:{replica}" for stage, replica in expected_keys),
        }
    for key in sorted(set(loaded) & expected_keys):
        stage, replica_index = key
        shape = unique_shapes[stage]
        numel = (
            shape.batch_size
            * shape.query_length
            * shape.query_heads
            * shape.head_dim
        )
        expected_indices = deterministic_sample_indices(
            numel,
            cfg.correctness.sample_count,
            cfg.correctness.seed + stage * 100 + replica_index,
        )
        entry = loaded[key]
        if entry["indices"] != expected_indices:
            mismatches[f"indices:{stage}:{replica_index}"] = {
                "golden": entry["indices"],
                "current": expected_indices,
            }
        if int(entry.get("kv_length", -1)) != shape.kv_length:
            mismatches[f"kv_length:{stage}:{replica_index}"] = {
                "golden": entry.get("kv_length"),
                "current": shape.kv_length,
            }
        if any(index < 0 or index >= numel for index in entry["indices"]):
            mismatches[f"index_bounds:{stage}:{replica_index}"] = {
                "golden": entry["indices"],
                "output_numel": numel,
            }
    if mismatches and not allow_mismatch:
        raise GoldenError(
            "Golden sampled indices or stage coverage mismatch: "
            + json.dumps(mismatches, sort_keys=True)
        )
    return {
        "status": "mismatch-allowed" if mismatches else "matched",
        "mismatches": mismatches,
    }


def _write_json(path: Path, data: Any) -> None:
    path.write_text(json.dumps(data, indent=2, sort_keys=True), encoding="utf-8")


def _combine_csv(source_dirs: list[Path], filename: str, destination: Path) -> None:
    header: list[str] | None = None
    rows: list[dict[str, str]] = []
    for directory in source_dirs:
        with (directory / filename).open(newline="", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            if header is None:
                header = list(reader.fieldnames or [])
            rows.extend(reader)
    with destination.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=header or [])
        if header:
            writer.writeheader()
            writer.writerows(rows)


def _calibration_markdown(summary: dict[str, Any]) -> str:
    lines = [
        "# Hy3 Replica Calibration Report",
        "",
        f"- Stage: {summary['stage']}",
        f"- Residency threshold: {summary['residency_threshold']}",
        f"- Calibration succeeded: {summary['calibration_succeeded']}",
        f"- Selected replica count: {summary['selected_replica_count']}",
        f"- Status: {summary['status']}",
        "",
        "## Candidates",
        "",
        "| Replicas | Power avg W | Power p95 W | Cap residency | SW cap events | SM clock avg/min MHz | Latency p50/p95/p99 us | Failures |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for candidate in summary["candidates"]:
        failures = (
            int(candidate["finite_output_failures"])
            + int(candidate["backend_errors"])
            + int(candidate["cuda_errors"])
        )
        lines.append(
            "| {replica_count} | {power_avg_w} | {power_p95_w} | {power_cap_residency} | "
            "{software_power_cap_event_residency} | {sm_clock_avg_mhz}/{sm_clock_min_mhz} | "
            "{latency_p50_us}/{latency_p95_us}/{latency_p99_us} | {failures} |".format(
                failures=failures, **candidate
            )
        )
    lines.extend(
        [
            "",
            "A null telemetry value means NVML did not expose that field. No replica count is selected unless measured cap residency reaches the threshold and correctness/backend/CUDA failure counts are zero.",
        ]
    )
    return "\n".join(lines) + "\n"
