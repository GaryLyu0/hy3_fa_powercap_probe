from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class TelemetrySample:
    monotonic_timestamp_ns: int
    wall_clock_timestamp: str
    power_watts: float | None = None
    enforced_power_limit_watts: float | None = None
    temperature_c: float | None = None
    fan_speed_pct: int | None = None
    sm_clock_mhz: int | None = None
    memory_clock_mhz: int | None = None
    gpu_utilization_pct: int | None = None
    memory_utilization_pct: int | None = None
    pstate: str | None = None
    memory_total_mb: int | None = None
    memory_used_mb: int | None = None
    throttle_reasons_raw: int | None = None
    throttle_reasons: str | None = None
    warning: str | None = None


class TelemetrySampler(Protocol):
    def start(self) -> None:
        ...

    def stop(self) -> None:
        ...

    def samples(self) -> list[TelemetrySample]:
        ...
