from __future__ import annotations

from dataclasses import dataclass

from .config import BenchmarkConfig
from .workload import StageShape, select_stage, stage_shapes


class ScheduleError(ValueError):
    """Raised when benchmark duration options are inconsistent."""


@dataclass(frozen=True)
class ScheduleEntry:
    shape: StageShape
    dwell_sec: float | None
    cycle: int | None


def build_schedule(
    cfg: BenchmarkConfig,
    *,
    mode: str,
    stage: int | None,
    stage_dwell_sec: float | None,
    cycles: int | None,
) -> list[ScheduleEntry]:
    if mode == "fixed":
        if stage is None:
            raise ScheduleError("--stage is required for fixed mode")
        return [ScheduleEntry(select_stage(cfg.workload, stage), None, None)]
    if mode != "stage-cycle":
        raise ScheduleError(f"Unsupported mode {mode!r}")

    dwell = cfg.timing.stage_dwell_sec if stage_dwell_sec is None else stage_dwell_sec
    cycle_count = cfg.timing.cycles if cycles is None else cycles
    if dwell <= 0:
        raise ScheduleError("stage dwell must be greater than zero")
    if cycle_count <= 0:
        raise ScheduleError("cycles must be greater than zero")
    return [
        ScheduleEntry(shape, dwell, cycle)
        for cycle in range(1, cycle_count + 1)
        for shape in stage_shapes(cfg.workload)
    ]


def resolve_steady_duration(
    cfg: BenchmarkConfig,
    *,
    mode: str,
    schedule: list[ScheduleEntry],
    steady_sec: float | None,
    stage_cycle_steady_sec: float | None,
) -> float:
    if mode == "fixed":
        if stage_cycle_steady_sec is not None:
            raise ScheduleError("--stage-cycle-steady-sec is only valid in stage-cycle mode")
        duration = cfg.timing.steady_sec if steady_sec is None else steady_sec
    else:
        if steady_sec is not None:
            raise ScheduleError(
                "--steady-sec applies only to fixed mode; use --stage-cycle-steady-sec "
                "to explicitly override cycles * stages * dwell"
            )
        duration = (
            sum(entry.dwell_sec or 0.0 for entry in schedule)
            if stage_cycle_steady_sec is None
            else stage_cycle_steady_sec
        )
    if duration <= 0:
        raise ScheduleError("steady duration must be greater than zero")
    return duration
