from __future__ import annotations

from dataclasses import asdict
from statistics import mean, pstdev
from typing import Any, Iterable

from ..analysis.stability import percentile
from .base import TelemetrySample


def summarize_telemetry(
    samples: Iterable[TelemetrySample | dict[str, Any]],
    *,
    power_cap_proximity_watts: float,
) -> dict[str, Any]:
    rows = [asdict(sample) if isinstance(sample, TelemetrySample) else sample for sample in samples]

    power = _values(rows, "power_watts")
    limits = _values(rows, "enforced_power_limit_watts")
    clocks = _values(rows, "sm_clock_mhz")
    temperatures = _values(rows, "temperature_c")
    gpu_util = _values(rows, "gpu_utilization_pct")
    memory_util = _values(rows, "memory_utilization_pct")
    memory_used = _values(rows, "memory_used_mb")

    cap_pairs = [
        (float(row["power_watts"]), float(row["enforced_power_limit_watts"]))
        for row in rows
        if row.get("power_watts") is not None and row.get("enforced_power_limit_watts") is not None
    ]
    throttle_rows = [row for row in rows if row.get("throttle_reasons") is not None]
    warnings = sorted({str(row["warning"]) for row in rows if row.get("warning")})
    optional_fields = (
        "power_watts",
        "enforced_power_limit_watts",
        "sm_clock_mhz",
        "temperature_c",
        "gpu_utilization_pct",
        "memory_utilization_pct",
        "memory_used_mb",
        "throttle_reasons",
    )
    for field in optional_fields:
        if not any(row.get(field) is not None for row in rows):
            warnings.append(f"telemetry field unavailable: {field}")

    return {
        "sample_count": len(rows),
        "power_avg_w": _mean(power),
        "power_std_w": _std(power),
        "power_p95_w": _percentile_or_none(power, 0.95),
        "power_max_w": max(power) if power else None,
        "enforced_power_limit_w": _mean(limits),
        "power_cap_residency": (
            sum(power_w >= limit_w - power_cap_proximity_watts for power_w, limit_w in cap_pairs)
            / len(cap_pairs)
            if cap_pairs
            else None
        ),
        "software_power_cap_event_residency": (
            sum("sw_power_cap" in str(row.get("throttle_reasons")) for row in throttle_rows)
            / len(throttle_rows)
            if throttle_rows
            else None
        ),
        "sm_clock_avg_mhz": _mean(clocks),
        "sm_clock_std_mhz": _std(clocks),
        "sm_clock_min_mhz": min(clocks) if clocks else None,
        "clock_drop_rate": _clock_drop_rate(clocks),
        "temperature_avg_c": _mean(temperatures),
        "temperature_max_c": max(temperatures) if temperatures else None,
        "temperature_slope_c_per_min": _temperature_slope(rows),
        "gpu_util_avg_pct": _mean(gpu_util),
        "memory_util_avg_pct": _mean(memory_util),
        "memory_used_max_mb": max(memory_used) if memory_used else None,
        "warnings": warnings,
    }


def _values(rows: list[dict[str, Any]], key: str) -> list[float]:
    return [float(row[key]) for row in rows if row.get(key) is not None]


def _mean(values: list[float]) -> float | None:
    return mean(values) if values else None


def _std(values: list[float]) -> float | None:
    return pstdev(values) if values else None


def _percentile_or_none(values: list[float], pct: float) -> float | None:
    return percentile(values, pct) if values else None


def _clock_drop_rate(clocks: list[float]) -> float | None:
    if not clocks:
        return None
    peak = max(clocks)
    if peak <= 0:
        return None
    return sum(clock < peak * 0.95 for clock in clocks) / len(clocks)


def _temperature_slope(rows: list[dict[str, Any]]) -> float | None:
    points = [
        (float(row["monotonic_timestamp_ns"]) / 60_000_000_000.0, float(row["temperature_c"]))
        for row in rows
        if row.get("monotonic_timestamp_ns") is not None and row.get("temperature_c") is not None
    ]
    if len(points) < 2:
        return None
    x0 = points[0][0]
    xs = [x - x0 for x, _ in points]
    ys = [y for _, y in points]
    x_mean = mean(xs)
    y_mean = mean(ys)
    denominator = sum((x - x_mean) ** 2 for x in xs)
    if denominator == 0:
        return None
    return sum((x - x_mean) * (y - y_mean) for x, y in zip(xs, ys)) / denominator
