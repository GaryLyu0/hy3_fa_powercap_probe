from __future__ import annotations

from dataclasses import dataclass
import time


@dataclass(frozen=True)
class IterationRecord:
    iteration_index: int
    stage: int
    replica_count: int
    backend: str
    host_start_timestamp_ns: int
    host_end_timestamp_ns: int
    cuda_duration_us: float | None
    finite_output: bool
    output_fingerprint: str | None
    validation_status: str
    error_text: str | None = None


def host_timestamp_ns() -> int:
    return time.monotonic_ns()
