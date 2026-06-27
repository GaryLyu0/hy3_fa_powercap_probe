from __future__ import annotations

from typing import Any


def select_replica_count(
    candidates: list[dict[str, Any]],
    *,
    residency_threshold: float,
) -> int | None:
    if not 0.0 <= residency_threshold <= 1.0:
        raise ValueError("residency_threshold must be between 0 and 1")
    eligible = [
        int(candidate["replica_count"])
        for candidate in candidates
        if candidate.get("power_cap_residency") is not None
        and float(candidate["power_cap_residency"]) >= residency_threshold
        and int(candidate.get("finite_output_failures", 0)) == 0
        and int(candidate.get("backend_errors", 0)) == 0
        and int(candidate.get("cuda_errors", 0)) == 0
    ]
    return min(eligible) if eligible else None
