import pytest

from hy3_fa_powercap.config import load_config
from hy3_fa_powercap.correctness import deterministic_sample_indices
from hy3_fa_powercap.golden import GoldenError
from hy3_fa_powercap.runner import _validate_golden_sample_metadata
from hy3_fa_powercap.schedule import build_schedule


def test_runner_validates_golden_sample_indices():
    config = load_config("configs/hy3_tp4_chunk16k.yaml")
    schedule = build_schedule(
        config, mode="fixed", stage=5, stage_dwell_sec=None, cycles=None
    )
    shape = schedule[0].shape
    numel = (
        shape.batch_size * shape.query_length * shape.query_heads * shape.head_dim
    )
    indices = deterministic_sample_indices(
        numel,
        config.correctness.sample_count,
        config.correctness.seed + shape.stage * 100,
    )
    samples = {
        (5, 0): {
            "stage": 5,
            "replica_index": 0,
            "kv_length": shape.kv_length,
            "indices": indices,
            "values": [0.0] * len(indices),
        }
    }
    assert (
        _validate_golden_sample_metadata(
            samples, config, schedule, 1, allow_mismatch=False
        )["status"]
        == "matched"
    )
    samples[(5, 0)]["indices"] = [*indices[:-1], indices[-1] + 1]
    with pytest.raises(GoldenError, match="indices"):
        _validate_golden_sample_metadata(
            samples, config, schedule, 1, allow_mismatch=False
        )
