from __future__ import annotations

from datetime import datetime, timezone
import threading
import time

from .base import TelemetrySample


class NVMLTelemetrySampler:
    def __init__(self, gpu_index: int = 0, interval_ms: int = 20):
        self.gpu_index = gpu_index
        self.interval_sec = interval_ms / 1000
        self._samples: list[TelemetrySample] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._nvml = None
        self._handle = None

    def start(self) -> None:
        try:
            import pynvml  # type: ignore

            pynvml.nvmlInit()
            self._nvml = pynvml
            self._handle = pynvml.nvmlDeviceGetHandleByIndex(self.gpu_index)
        except Exception as exc:
            raise RuntimeError(f"NVML is unavailable for GPU {self.gpu_index}: {exc!r}") from exc
        self._thread = threading.Thread(target=self._run, name="nvml-telemetry", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5)
        if self._nvml is not None:
            try:
                self._nvml.nvmlShutdown()
            except Exception:
                pass

    def samples(self) -> list[TelemetrySample]:
        return list(self._samples)

    def _run(self) -> None:
        assert self._nvml is not None
        assert self._handle is not None
        while not self._stop.is_set():
            self._samples.append(self._sample_once())
            self._stop.wait(self.interval_sec)

    def _try(self, fn, scale: float = 1.0):
        try:
            value = fn()
            return value if scale == 1.0 else value / scale
        except Exception:
            return None

    def _sample_once(self) -> TelemetrySample:
        n = self._nvml
        h = self._handle
        util = self._try(lambda: n.nvmlDeviceGetUtilizationRates(h))
        mem = self._try(lambda: n.nvmlDeviceGetMemoryInfo(h))
        raw_reasons = self._try(lambda: n.nvmlDeviceGetCurrentClocksThrottleReasons(h))
        return TelemetrySample(
            monotonic_timestamp_ns=time.monotonic_ns(),
            wall_clock_timestamp=datetime.now(timezone.utc).isoformat(),
            power_watts=self._try(lambda: n.nvmlDeviceGetPowerUsage(h), 1000),
            enforced_power_limit_watts=self._try(lambda: n.nvmlDeviceGetEnforcedPowerLimit(h), 1000),
            temperature_c=self._try(lambda: n.nvmlDeviceGetTemperature(h, n.NVML_TEMPERATURE_GPU)),
            fan_speed_pct=self._try(lambda: n.nvmlDeviceGetFanSpeed(h)),
            sm_clock_mhz=self._try(lambda: n.nvmlDeviceGetClockInfo(h, n.NVML_CLOCK_SM)),
            memory_clock_mhz=self._try(lambda: n.nvmlDeviceGetClockInfo(h, n.NVML_CLOCK_MEM)),
            gpu_utilization_pct=None if util is None else util.gpu,
            memory_utilization_pct=None if util is None else util.memory,
            pstate=self._try(lambda: f"P{n.nvmlDeviceGetPerformanceState(h)}"),
            memory_total_mb=None if mem is None else int(mem.total / 1024 / 1024),
            memory_used_mb=None if mem is None else int(mem.used / 1024 / 1024),
            throttle_reasons_raw=None if raw_reasons is None else int(raw_reasons),
            throttle_reasons=None if raw_reasons is None else _decode_throttle_reasons(int(raw_reasons), n),
        )


def _decode_throttle_reasons(raw: int, nvml) -> str:
    names: list[str] = []
    mapping = {
        "NVML_CLOCKS_THROTTLE_REASON_GPU_IDLE": "gpu_idle",
        "NVML_CLOCKS_THROTTLE_REASON_APPLICATIONS_CLOCKS_SETTING": "applications_clocks",
        "NVML_CLOCKS_THROTTLE_REASON_SW_POWER_CAP": "sw_power_cap",
        "NVML_CLOCKS_THROTTLE_REASON_HW_SLOWDOWN": "hw_slowdown",
        "NVML_CLOCKS_THROTTLE_REASON_SYNC_BOOST": "sync_boost",
        "NVML_CLOCKS_THROTTLE_REASON_SW_THERMAL_SLOWDOWN": "sw_thermal",
        "NVML_CLOCKS_THROTTLE_REASON_HW_THERMAL_SLOWDOWN": "hw_thermal",
        "NVML_CLOCKS_THROTTLE_REASON_HW_POWER_BRAKE_SLOWDOWN": "hw_power_brake",
    }
    for attr, name in mapping.items():
        value = getattr(nvml, attr, 0)
        if raw & int(value):
            names.append(name)
    return "|".join(names) if names else "none"
