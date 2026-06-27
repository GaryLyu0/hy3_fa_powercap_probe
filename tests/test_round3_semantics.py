from pathlib import Path

import pytest

from hy3_fa_powercap.backends.base import BackendError
from hy3_fa_powercap.backends.sdpa_backend import (
    causal_mask_pattern,
    from_sdpa_layout,
)
from hy3_fa_powercap.correctness import compare_samples
from hy3_fa_powercap.golden import (
    GoldenError,
    build_golden_document,
    index_golden_samples,
    load_golden,
    save_golden,
    validate_golden_metadata,
)
from hy3_fa_powercap.temperature import TemperatureGateError, apply_temperature_policy


def test_lower_right_causal_mask_exact_pattern():
    assert causal_mask_pattern(3, 5, causal=True) == [
        [True, True, True, False, False],
        [True, True, True, True, False],
        [True, True, True, True, True],
    ]


def test_square_causal_and_noncausal_masks():
    assert causal_mask_pattern(3, 3, causal=True) == [
        [True, False, False],
        [True, True, False],
        [True, True, True],
    ]
    assert causal_mask_pattern(2, 3, causal=False) == [
        [True, True, True],
        [True, True, True],
    ]


def test_causal_mask_rejects_query_longer_than_kv():
    with pytest.raises(BackendError, match="query_length <= kv_length"):
        causal_mask_pattern(4, 3, causal=True)


def test_sdpa_output_layout_conversion():
    torch = pytest.importorskip("torch")
    output = torch.zeros((2, 16, 7, 8))
    assert from_sdpa_layout(output).shape == (2, 7, 16, 8)


def _metadata() -> dict:
    return {
        "config_hash": "abc",
        "backend_actual": "flash_attn",
        "dtype": "bfloat16",
        "batch_size": 1,
        "query_heads": 16,
        "kv_heads": 2,
        "head_dim": 128,
        "query_length": 16,
        "stages": [{"stage": 5, "kv_length": 80}],
        "replica_count": 2,
        "random_seed": 1234,
        "sample_count": 3,
    }


def test_golden_json_round_trip_and_metadata_validation(tmp_path):
    path = tmp_path / "golden.json"
    document = build_golden_document(
        _metadata(),
        [{"stage": 5, "replica_index": 0, "indices": [1, 3, 7], "values": [1, 2, 3]}],
    )
    save_golden(path, document, overwrite=False)
    loaded = load_golden(path)
    assert validate_golden_metadata(loaded, _metadata(), allow_mismatch=False)["status"] == "matched"
    assert index_golden_samples(loaded)[(5, 0)]["values"] == [1.0, 2.0, 3.0]


def test_golden_metadata_mismatch_and_overwrite_protection(tmp_path):
    path = tmp_path / "golden.json"
    document = build_golden_document(_metadata(), [])
    save_golden(path, document, overwrite=False)
    mismatched = {**_metadata(), "replica_count": 4}
    with pytest.raises(GoldenError, match="replica_count"):
        validate_golden_metadata(load_golden(path), mismatched, allow_mismatch=False)
    assert (
        validate_golden_metadata(load_golden(path), mismatched, allow_mismatch=True)["status"]
        == "mismatch-allowed"
    )
    with pytest.raises(GoldenError, match="overwrite-golden"):
        save_golden(path, document, overwrite=False)


def test_cross_run_sample_mismatch_count():
    torch = pytest.importorskip("torch")
    result = compare_samples(
        torch,
        torch.tensor([1.0, 2.2, 3.0]),
        torch.tensor([1.0, 2.0, 4.0]),
        atol=0.1,
        rtol=0.0,
    )
    assert result["mismatch_count"] == 2


class _Provider:
    def __init__(self, values):
        self.values = iter(values)
        self.current = None

    def read_temperature_c(self):
        try:
            self.current = next(self.values)
        except StopIteration:
            pass
        return self.current

    def close(self):
        pass


class _Clock:
    def __init__(self):
        self.now = 0.0
        self.sleeps = []

    def monotonic(self):
        return self.now

    def sleep(self, duration):
        self.sleeps.append(duration)
        self.now += duration


def test_continuous_temperature_policy_does_not_wait():
    clock = _Clock()
    metadata = apply_temperature_policy(
        policy="continuous",
        gate_below_c=None,
        timeout_sec=10,
        interval_sec=1,
        timeout_policy="fail",
        allow_bypass=False,
        provider=_Provider([60]),
        monotonic=clock.monotonic,
        sleep=clock.sleep,
    )
    assert metadata["initial_temperature_c"] == 60
    assert clock.sleeps == []


def test_temperature_gate_waits_until_threshold():
    clock = _Clock()
    metadata = apply_temperature_policy(
        policy="temperature-gated",
        gate_below_c=45,
        timeout_sec=30,
        interval_sec=5,
        timeout_policy="fail",
        allow_bypass=False,
        provider=_Provider([60, 50, 44]),
        monotonic=clock.monotonic,
        sleep=clock.sleep,
    )
    assert metadata["benchmark_start_temperature_c"] == 44
    assert metadata["wait_duration_sec"] == 10
    assert metadata["bypass_used"] is False


def test_temperature_gate_timeout_and_unavailable_provider():
    clock = _Clock()
    with pytest.raises(TemperatureGateError, match="timed out"):
        apply_temperature_policy(
            policy="temperature-gated",
            gate_below_c=45,
            timeout_sec=2,
            interval_sec=1,
            timeout_policy="fail",
            allow_bypass=False,
            provider=_Provider([60, 59, 58]),
            monotonic=clock.monotonic,
            sleep=clock.sleep,
        )
    with pytest.raises(TemperatureGateError, match="readable NVML"):
        apply_temperature_policy(
            policy="temperature-gated",
            gate_below_c=45,
            timeout_sec=2,
            interval_sec=1,
            timeout_policy="fail",
            allow_bypass=False,
            provider=None,
        )
    bypassed = apply_temperature_policy(
        policy="temperature-gated",
        gate_below_c=45,
        timeout_sec=2,
        interval_sec=1,
        timeout_policy="continue",
        allow_bypass=True,
        provider=None,
    )
    assert bypassed["bypass_used"] is True
