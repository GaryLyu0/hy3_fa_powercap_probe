from pathlib import Path

import pytest

from hy3_fa_powercap.analysis.report import write_report
from hy3_fa_powercap.backends.base import BackendError
from hy3_fa_powercap.backends.sdpa_backend import expand_gqa_heads, to_sdpa_layout
from hy3_fa_powercap.calibration import calibration_decision, select_replica_count
from hy3_fa_powercap.config import load_config
from hy3_fa_powercap.schedule import ScheduleError, build_schedule, resolve_steady_duration
from hy3_fa_powercap.telemetry.base import TelemetrySample
from hy3_fa_powercap.telemetry.summary import summarize_telemetry


CONFIG = Path("configs/hy3_tp4_chunk16k.yaml")


def test_stage_cycle_schedule_and_derived_duration():
    cfg = load_config(CONFIG)
    schedule = build_schedule(
        cfg, mode="stage-cycle", stage=None, stage_dwell_sec=2.5, cycles=3
    )
    assert len(schedule) == 15
    assert [entry.shape.stage for entry in schedule[:5]] == [1, 2, 3, 4, 5]
    assert [entry.cycle for entry in schedule[::5]] == [1, 2, 3]
    assert (
        resolve_steady_duration(
            cfg,
            mode="stage-cycle",
            schedule=schedule,
            steady_sec=None,
            stage_cycle_steady_sec=None,
        )
        == 37.5
    )


def test_stage_cycle_requires_clearly_named_duration_override():
    cfg = load_config(CONFIG)
    schedule = build_schedule(
        cfg, mode="stage-cycle", stage=None, stage_dwell_sec=1.0, cycles=1
    )
    with pytest.raises(ScheduleError, match="stage-cycle-steady-sec"):
        resolve_steady_duration(
            cfg,
            mode="stage-cycle",
            schedule=schedule,
            steady_sec=10.0,
            stage_cycle_steady_sec=None,
        )
    assert (
        resolve_steady_duration(
            cfg,
            mode="stage-cycle",
            schedule=schedule,
            steady_sec=None,
            stage_cycle_steady_sec=4.0,
        )
        == 4.0
    )


def test_sdpa_layout_conversion_and_gqa_expansion():
    torch = pytest.importorskip("torch")
    q = torch.zeros((2, 7, 16, 8))
    k = torch.zeros((2, 11, 2, 8))
    v = torch.zeros((2, 11, 2, 8))
    q_sdpa, k_sdpa, v_sdpa = to_sdpa_layout(q, k, v)
    assert q_sdpa.shape == (2, 16, 7, 8)
    assert k_sdpa.shape == (2, 2, 11, 8)
    _, k_gqa, v_gqa = expand_gqa_heads(q_sdpa, k_sdpa, v_sdpa)
    assert k_gqa.shape == (2, 16, 11, 8)
    assert v_gqa.shape == (2, 16, 11, 8)


def test_gqa_rejects_non_divisible_head_counts():
    torch = pytest.importorskip("torch")
    with pytest.raises(BackendError, match="divisible"):
        expand_gqa_heads(
            torch.zeros((1, 3, 4, 8)),
            torch.zeros((1, 2, 4, 8)),
            torch.zeros((1, 2, 4, 8)),
        )


def test_telemetry_summary_is_null_safe_and_calculates_residency():
    rows = [
        TelemetrySample(
            monotonic_timestamp_ns=0,
            wall_clock_timestamp="a",
            power_watts=285.0,
            enforced_power_limit_watts=300.0,
            temperature_c=50.0,
            sm_clock_mhz=2500,
            throttle_reasons="none",
        ),
        TelemetrySample(
            monotonic_timestamp_ns=60_000_000_000,
            wall_clock_timestamp="b",
            power_watts=295.0,
            enforced_power_limit_watts=300.0,
            temperature_c=55.0,
            sm_clock_mhz=2300,
            throttle_reasons="sw_power_cap",
        ),
    ]
    summary = summarize_telemetry(rows, power_cap_proximity_watts=10.0)
    assert summary["power_avg_w"] == 290.0
    assert summary["power_std_w"] == 5.0
    assert summary["power_p95_w"] == pytest.approx(294.5)
    assert summary["power_max_w"] == 295.0
    assert summary["power_cap_residency"] == 0.5
    assert summary["software_power_cap_event_residency"] == 0.5
    assert summary["temperature_slope_c_per_min"] == pytest.approx(5.0)
    assert summary["memory_used_max_mb"] is None


def test_report_accepts_preexisting_result_directory(tmp_path):
    result_dir = tmp_path / "existing"
    result_dir.mkdir()
    report = write_report(
        result_dir,
        {"iteration_count": 0, "latency": {}, "telemetry": {}},
        {"backend_requested": "flash_attn", "backend_actual": "flash_attn"},
    )
    assert report.exists()
    assert (result_dir / "summary.json").exists()


def test_calibration_selects_smallest_clean_candidate_or_none():
    candidates = [
        {"replica_count": 4, "power_cap_residency": 0.99},
        {"replica_count": 2, "power_cap_residency": 0.95},
        {"replica_count": 1, "power_cap_residency": 0.4},
    ]
    assert select_replica_count(candidates, residency_threshold=0.9) == 2
    candidates[1]["finite_output_failures"] = 1
    candidates[0]["power_cap_residency"] = 0.8
    assert select_replica_count(candidates, residency_threshold=0.9) is None
    decision = calibration_decision(candidates, residency_threshold=0.9)
    assert decision["selected_replica_count"] is None
    assert "no candidate" in decision["status"]
