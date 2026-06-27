from __future__ import annotations

import logging
import time
from typing import Any, Callable, Protocol


class TemperatureGateError(RuntimeError):
    """Raised when a requested temperature gate cannot be satisfied."""

    def __init__(self, message: str, metadata: dict[str, Any] | None = None):
        super().__init__(message)
        self.metadata = metadata or {}


class TemperatureProvider(Protocol):
    def read_temperature_c(self) -> float | None:
        ...

    def close(self) -> None:
        ...


class NVMLTemperatureProvider:
    def __init__(self, gpu_index: int):
        try:
            import pynvml  # type: ignore

            pynvml.nvmlInit()
            self._nvml = pynvml
            self._handle = pynvml.nvmlDeviceGetHandleByIndex(gpu_index)
        except Exception as exc:
            raise TemperatureGateError(
                f"NVML temperature provider is unavailable for GPU {gpu_index}: {exc!r}"
            ) from exc

    def read_temperature_c(self) -> float | None:
        try:
            return float(
                self._nvml.nvmlDeviceGetTemperature(
                    self._handle, self._nvml.NVML_TEMPERATURE_GPU
                )
            )
        except Exception:
            return None

    def close(self) -> None:
        try:
            self._nvml.nvmlShutdown()
        except Exception:
            pass


def apply_temperature_policy(
    *,
    policy: str,
    gate_below_c: float | None,
    timeout_sec: float,
    interval_sec: float,
    timeout_policy: str,
    allow_bypass: bool,
    provider: TemperatureProvider | None,
    provider_error: str | None = None,
    monotonic: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
    logger: logging.Logger | None = None,
) -> dict[str, Any]:
    if policy not in {"continuous", "temperature-gated"}:
        raise TemperatureGateError(f"Unsupported temperature policy: {policy}")
    if timeout_policy not in {"fail", "continue"}:
        raise TemperatureGateError(f"Unsupported temperature gate timeout policy: {timeout_policy}")
    if timeout_sec < 0 or interval_sec <= 0:
        raise TemperatureGateError("Temperature gate timeout must be nonnegative and interval positive")

    initial = provider.read_temperature_c() if provider is not None else None
    metadata = {
        "policy": policy,
        "gate_below_c": gate_below_c,
        "initial_temperature_c": initial,
        "benchmark_start_temperature_c": initial,
        "wait_duration_sec": 0.0,
        "timeout_occurred": False,
        "bypass_used": False,
        "provider_error": provider_error,
    }
    if policy == "continuous":
        return metadata
    if gate_below_c is None:
        raise TemperatureGateError(
            "temperature-gated policy requires --temperature-gate-below-c or temperature.gate_below_c"
        )
    if provider is None or initial is None:
        if not allow_bypass:
            raise TemperatureGateError(
                "Temperature gating requires readable NVML temperature data; "
                "pass --allow-temperature-gate-bypass to continue explicitly"
            )
        metadata["bypass_used"] = True
        return metadata

    started = monotonic()
    current = initial
    while current > gate_below_c:
        elapsed = monotonic() - started
        if elapsed >= timeout_sec:
            metadata.update(
                {
                    "benchmark_start_temperature_c": current,
                    "wait_duration_sec": elapsed,
                    "timeout_occurred": True,
                }
            )
            if timeout_policy == "fail":
                raise TemperatureGateError(
                    f"Temperature gate timed out after {elapsed:.1f}s: "
                    f"{current:.1f} C is above {gate_below_c:.1f} C",
                    metadata,
                )
            metadata["bypass_used"] = True
            return metadata
        if logger is not None:
            logger.info(
                "Temperature gate waiting: %.1f C, target <= %.1f C, elapsed %.1fs",
                current,
                gate_below_c,
                elapsed,
            )
        sleep(min(interval_sec, max(0.0, timeout_sec - elapsed)))
        next_temperature = provider.read_temperature_c()
        if next_temperature is None:
            if not allow_bypass:
                raise TemperatureGateError("NVML temperature became unavailable while waiting", metadata)
            metadata.update(
                {
                    "benchmark_start_temperature_c": current,
                    "wait_duration_sec": monotonic() - started,
                    "bypass_used": True,
                }
            )
            return metadata
        current = next_temperature

    metadata.update(
        {
            "benchmark_start_temperature_c": current,
            "wait_duration_sec": monotonic() - started,
        }
    )
    return metadata
