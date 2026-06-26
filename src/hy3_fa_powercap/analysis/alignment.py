from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class AlignedSample:
    iteration_index: int
    nearest_telemetry_index: int | None
    delta_ns: int | None


def align_iterations_to_telemetry(iteration_midpoints_ns: list[int], telemetry_timestamps_ns: list[int]) -> list[AlignedSample]:
    if not telemetry_timestamps_ns:
        return [AlignedSample(i, None, None) for i, _ in enumerate(iteration_midpoints_ns)]
    aligned: list[AlignedSample] = []
    cursor = 0
    for index, ts in enumerate(iteration_midpoints_ns):
        while cursor + 1 < len(telemetry_timestamps_ns) and abs(telemetry_timestamps_ns[cursor + 1] - ts) <= abs(
            telemetry_timestamps_ns[cursor] - ts
        ):
            cursor += 1
        aligned.append(AlignedSample(index, cursor, telemetry_timestamps_ns[cursor] - ts))
    return aligned
