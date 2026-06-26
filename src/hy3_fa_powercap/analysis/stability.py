from __future__ import annotations

from dataclasses import dataclass
from statistics import mean, median, pstdev


@dataclass(frozen=True)
class LatencyStats:
    count: int
    p50_us: float
    p95_us: float
    p99_us: float
    mean_us: float
    stddev_us: float
    coefficient_of_variation: float
    median_absolute_deviation_us: float
    spike_rate: float


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (len(ordered) - 1) * pct
    low = int(rank)
    high = min(low + 1, len(ordered) - 1)
    frac = rank - low
    return ordered[low] * (1 - frac) + ordered[high] * frac


def latency_stats(durations_us: list[float], spike_mad_multiplier: float = 5.0) -> LatencyStats:
    if not durations_us:
        return LatencyStats(0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    med = median(durations_us)
    deviations = [abs(value - med) for value in durations_us]
    mad = median(deviations)
    avg = mean(durations_us)
    std = pstdev(durations_us) if len(durations_us) > 1 else 0.0
    threshold = med + spike_mad_multiplier * mad
    spikes = sum(1 for value in durations_us if value > threshold)
    return LatencyStats(
        count=len(durations_us),
        p50_us=percentile(durations_us, 0.50),
        p95_us=percentile(durations_us, 0.95),
        p99_us=percentile(durations_us, 0.99),
        mean_us=avg,
        stddev_us=std,
        coefficient_of_variation=(std / avg) if avg else 0.0,
        median_absolute_deviation_us=mad,
        spike_rate=spikes / len(durations_us),
    )


def finite_failure_count(flags: list[bool]) -> int:
    return sum(1 for flag in flags if not flag)
