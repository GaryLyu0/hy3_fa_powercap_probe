import time

from hy3_fa_powercap.telemetry.mock_sampler import MockTelemetrySampler


def test_mock_sampler_records_null_safe_samples():
    sampler = MockTelemetrySampler(interval_ms=1)
    sampler.start()
    time.sleep(0.01)
    sampler.stop()
    samples = sampler.samples()
    assert samples
    assert samples[0].power_watts is None
    assert samples[0].warning == "mock telemetry"
