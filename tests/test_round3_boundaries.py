from hy3_fa_powercap.cli import build_parser
from hy3_fa_powercap.config import load_config
from hy3_fa_powercap.schedule import build_schedule, resolve_steady_duration
from hy3_fa_powercap.telemetry.summary import summarize_telemetry
from hy3_fa_powercap.temperature import apply_temperature_policy


class _HotProvider:
    def read_temperature_c(self):
        return 60.0

    def close(self):
        pass


class _Clock:
    def __init__(self):
        self.now = 0.0

    def monotonic(self):
        return self.now

    def sleep(self, duration):
        self.now += duration


def test_run_cli_accepts_golden_and_temperature_gate_options():
    args = build_parser().parse_args(
        [
            "run",
            "--config",
            "config.yaml",
            "--mode",
            "fixed",
            "--stage",
            "5",
            "--save-golden",
            "baseline.json",
            "--temperature-policy",
            "temperature-gated",
            "--temperature-gate-below-c",
            "45",
            "--temperature-gate-timeout-sec",
            "900",
        ]
    )
    assert args.save_golden.name == "baseline.json"
    assert args.temperature_policy == "temperature-gated"
    assert args.temperature_gate_below_c == 45


def test_fixed_schedule_uses_explicit_steady_duration():
    config = load_config("configs/hy3_tp4_chunk16k.yaml")
    schedule = build_schedule(
        config, mode="fixed", stage=5, stage_dwell_sec=None, cycles=None
    )
    assert [entry.shape.stage for entry in schedule] == [5]
    assert (
        resolve_steady_duration(
            config,
            mode="fixed",
            schedule=schedule,
            steady_sec=12.5,
            stage_cycle_steady_sec=None,
        )
        == 12.5
    )


def test_empty_telemetry_returns_nulls_and_warnings():
    summary = summarize_telemetry([], power_cap_proximity_watts=10)
    assert summary["power_avg_w"] is None
    assert summary["temperature_slope_c_per_min"] is None
    assert summary["warnings"]


def test_temperature_timeout_continue_is_explicit_bypass():
    clock = _Clock()
    metadata = apply_temperature_policy(
        policy="temperature-gated",
        gate_below_c=45,
        timeout_sec=2,
        interval_sec=1,
        timeout_policy="continue",
        allow_bypass=False,
        provider=_HotProvider(),
        monotonic=clock.monotonic,
        sleep=clock.sleep,
    )
    assert metadata["timeout_occurred"] is True
    assert metadata["bypass_used"] is True
