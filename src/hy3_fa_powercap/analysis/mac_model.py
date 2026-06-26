from __future__ import annotations

from dataclasses import dataclass

from hy3_fa_powercap.workload import StageShape


@dataclass(frozen=True)
class AttentionCost:
    stage: int
    valid_pairs: int
    attention_macs: int
    attention_flops: int

    def tmac_per_second(self, duration_us: float, replicas: int = 1) -> float:
        if duration_us <= 0:
            return 0.0
        return (self.attention_macs * replicas) / (duration_us * 1e-6) / 1e12

    def tflop_per_second(self, duration_us: float, replicas: int = 1) -> float:
        if duration_us <= 0:
            return 0.0
        return (self.attention_flops * replicas) / (duration_us * 1e-6) / 1e12


def attention_cost(shape: StageShape) -> AttentionCost:
    history = (shape.stage - 1) * shape.query_length
    valid_pairs = shape.query_length * history + shape.query_length * (shape.query_length + 1) // 2
    macs = 2 * shape.batch_size * shape.query_heads * shape.head_dim * valid_pairs
    return AttentionCost(stage=shape.stage, valid_pairs=valid_pairs, attention_macs=macs, attention_flops=2 * macs)
