from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any


class ConfigError(ValueError):
    """Raised when a benchmark configuration is invalid."""


@dataclass(frozen=True)
class WorkloadConfig:
    batch_size: int
    query_heads: int
    kv_heads: int
    head_dim: int
    query_length: int
    kv_lengths: tuple[int, ...]
    dtype: str
    causal: bool


@dataclass(frozen=True)
class BackendConfig:
    requested: str
    allow_backend_fallback: bool
    sdpa_flash_only: bool
    optional_parameters: dict[str, Any]


@dataclass(frozen=True)
class TimingConfig:
    warmup_sec: float
    steady_sec: float
    timing_batch_size: int
    stage_dwell_sec: float
    cycles: int
    cuda_graph: bool


@dataclass(frozen=True)
class TelemetryConfig:
    interval_ms: int
    power_cap_proximity_watts: float


@dataclass(frozen=True)
class CorrectnessConfig:
    seed: int
    sample_count: int
    atol: float
    rtol: float


@dataclass(frozen=True)
class ReplicaConfig:
    allowed: tuple[int, ...]
    default: int
    shared_kv_cache: bool


@dataclass(frozen=True)
class AnalysisConfig:
    nominal_bf16_peak_tflops: float | None
    latency_spike_mad_multiplier: float


@dataclass(frozen=True)
class TemperatureConfig:
    policy: str
    gate_below_c: float | None


@dataclass(frozen=True)
class OutputConfig:
    directory: Path


@dataclass(frozen=True)
class BenchmarkConfig:
    name: str
    description: str
    workload: WorkloadConfig
    backend: BackendConfig
    timing: TimingConfig
    telemetry: TelemetryConfig
    correctness: CorrectnessConfig
    replicas: ReplicaConfig
    analysis: AnalysisConfig
    temperature: TemperatureConfig
    output: OutputConfig
    raw: dict[str, Any]


def _load_mapping(path: Path) -> dict[str, Any]:
    text = path.read_text(encoding="utf-8")
    try:
        import yaml  # type: ignore

        data = yaml.safe_load(text)
    except ModuleNotFoundError:
        data = json.loads(text)
    except Exception as exc:  # pragma: no cover - exact parser messages vary
        raise ConfigError(f"Failed to parse {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ConfigError(f"{path} must contain a mapping at the top level")
    return data


def _require_mapping(data: dict[str, Any], key: str) -> dict[str, Any]:
    value = data.get(key)
    if not isinstance(value, dict):
        raise ConfigError(f"Missing or invalid mapping: {key}")
    return value


def _positive_int(section: dict[str, Any], key: str) -> int:
    value = section.get(key)
    if not isinstance(value, int) or value <= 0:
        raise ConfigError(f"{key} must be a positive integer")
    return value


def load_config(path: str | Path) -> BenchmarkConfig:
    config_path = Path(path)
    data = _load_mapping(config_path)
    workload = _require_mapping(data, "workload")
    backend = _require_mapping(data, "backend")
    timing = _require_mapping(data, "timing")
    telemetry = _require_mapping(data, "telemetry")
    correctness = _require_mapping(data, "correctness")
    replicas = _require_mapping(data, "replicas")
    analysis = _require_mapping(data, "analysis")
    temperature = _require_mapping(data, "temperature")
    output = _require_mapping(data, "output")

    kv_lengths_raw = workload.get("kv_lengths")
    if not isinstance(kv_lengths_raw, list) or not kv_lengths_raw:
        raise ConfigError("workload.kv_lengths must be a non-empty list")
    kv_lengths = tuple(int(v) for v in kv_lengths_raw)
    if any(v <= 0 for v in kv_lengths):
        raise ConfigError("workload.kv_lengths entries must be positive")

    allowed_raw = replicas.get("allowed")
    if not isinstance(allowed_raw, list) or not allowed_raw:
        raise ConfigError("replicas.allowed must be a non-empty list")
    allowed = tuple(int(v) for v in allowed_raw)
    if set(allowed) - {1, 2, 4}:
        raise ConfigError("replicas.allowed may only contain 1, 2, or 4")

    cfg = BenchmarkConfig(
        name=str(data.get("name", config_path.stem)),
        description=str(data.get("description", "")),
        workload=WorkloadConfig(
            batch_size=_positive_int(workload, "batch_size"),
            query_heads=_positive_int(workload, "query_heads"),
            kv_heads=_positive_int(workload, "kv_heads"),
            head_dim=_positive_int(workload, "head_dim"),
            query_length=_positive_int(workload, "query_length"),
            kv_lengths=kv_lengths,
            dtype=str(workload.get("dtype")),
            causal=bool(workload.get("causal")),
        ),
        backend=BackendConfig(
            requested=str(backend.get("requested", "flash_attn")),
            allow_backend_fallback=bool(backend.get("allow_backend_fallback", False)),
            sdpa_flash_only=bool(backend.get("sdpa_flash_only", True)),
            optional_parameters=dict(backend.get("optional_parameters") or {}),
        ),
        timing=TimingConfig(
            warmup_sec=float(timing.get("warmup_sec", 0)),
            steady_sec=float(timing.get("steady_sec", 0)),
            timing_batch_size=_positive_int(timing, "timing_batch_size"),
            stage_dwell_sec=float(timing.get("stage_dwell_sec", 0)),
            cycles=int(timing.get("cycles", 1)),
            cuda_graph=bool(timing.get("cuda_graph", False)),
        ),
        telemetry=TelemetryConfig(
            interval_ms=_positive_int(telemetry, "interval_ms"),
            power_cap_proximity_watts=float(telemetry.get("power_cap_proximity_watts", 15.0)),
        ),
        correctness=CorrectnessConfig(
            seed=int(correctness.get("seed", 0)),
            sample_count=_positive_int(correctness, "sample_count"),
            atol=float(correctness.get("atol", 0.02)),
            rtol=float(correctness.get("rtol", 0.02)),
        ),
        replicas=ReplicaConfig(
            allowed=allowed,
            default=int(replicas.get("default", allowed[0])),
            shared_kv_cache=bool(replicas.get("shared_kv_cache", False)),
        ),
        analysis=AnalysisConfig(
            nominal_bf16_peak_tflops=(
                None
                if analysis.get("nominal_bf16_peak_tflops") is None
                else float(analysis["nominal_bf16_peak_tflops"])
            ),
            latency_spike_mad_multiplier=float(analysis.get("latency_spike_mad_multiplier", 5.0)),
        ),
        temperature=TemperatureConfig(
            policy=str(temperature.get("policy", "continuous")),
            gate_below_c=(
                None if temperature.get("gate_below_c") is None else float(temperature["gate_below_c"])
            ),
        ),
        output=OutputConfig(directory=Path(str(output.get("directory", "results")))),
        raw=data,
    )
    validate_config(cfg)
    return cfg


def validate_config(cfg: BenchmarkConfig) -> None:
    if cfg.workload.dtype != "bfloat16":
        raise ConfigError("Only bfloat16 is supported for the representative workload")
    if cfg.workload.query_heads != 16 or cfg.workload.kv_heads != 2:
        raise ConfigError("Per-replica Hy3 TP-rank shape must remain 16 query heads and 2 KV heads")
    expected = tuple(cfg.workload.query_length * i for i in range(1, 6))
    if cfg.workload.kv_lengths != expected:
        raise ConfigError(f"kv_lengths must be {expected}")
    if cfg.replicas.default not in cfg.replicas.allowed:
        raise ConfigError("replicas.default must appear in replicas.allowed")
    if cfg.backend.requested not in {"flash_attn", "sdpa"}:
        raise ConfigError("backend.requested must be flash_attn or sdpa")
    if cfg.temperature.policy not in {"continuous", "temperature-gated"}:
        raise ConfigError("temperature.policy must be continuous or temperature-gated")
