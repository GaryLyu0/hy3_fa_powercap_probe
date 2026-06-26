from __future__ import annotations

from dataclasses import dataclass

from .config import WorkloadConfig


@dataclass(frozen=True)
class StageShape:
    stage: int
    batch_size: int
    query_heads: int
    kv_heads: int
    head_dim: int
    query_length: int
    kv_length: int
    history_length: int
    causal: bool
    dtype: str


def stage_shapes(workload: WorkloadConfig) -> list[StageShape]:
    shapes: list[StageShape] = []
    for index, kv_length in enumerate(workload.kv_lengths, start=1):
        history = kv_length - workload.query_length
        if history < 0:
            raise ValueError(f"Stage {index} has kv_length smaller than query_length")
        shapes.append(
            StageShape(
                stage=index,
                batch_size=workload.batch_size,
                query_heads=workload.query_heads,
                kv_heads=workload.kv_heads,
                head_dim=workload.head_dim,
                query_length=workload.query_length,
                kv_length=kv_length,
                history_length=history,
                causal=workload.causal,
                dtype=workload.dtype,
            )
        )
    return shapes


def select_stage(workload: WorkloadConfig, stage: int) -> StageShape:
    shapes = stage_shapes(workload)
    for shape in shapes:
        if shape.stage == stage:
            return shape
    raise ValueError(f"Unknown stage {stage}; valid stages are 1 through {len(shapes)}")
