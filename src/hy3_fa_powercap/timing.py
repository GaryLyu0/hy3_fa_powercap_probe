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
    timing_scope: str
    separate_cuda_streams: bool
    finite_output: bool
    output_fingerprint: str | None
    mismatch_count: int
    intra_run_drift_mismatch_count: int
    cross_run_golden_mismatch_count: int
    nan_count: int
    inf_count: int
    finite_failure_count: int
    backend_error_count: int
    cuda_error_count: int
    validation_status: str
    error_text: str | None = None


def host_timestamp_ns() -> int:
    return time.monotonic_ns()
