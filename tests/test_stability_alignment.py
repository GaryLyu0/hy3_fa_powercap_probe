from hy3_fa_powercap.analysis.alignment import align_iterations_to_telemetry
from hy3_fa_powercap.analysis.stability import latency_stats


def test_latency_stats_spike_rate():
    stats = latency_stats([10.0, 10.0, 11.0, 10.5, 100.0])
    assert stats.count == 5
    assert stats.p50_us == 10.5
    assert stats.p95_us > 80.0
    assert stats.spike_rate == 0.2


def test_alignment_nearest_sample():
    aligned = align_iterations_to_telemetry([100, 260, 390], [90, 250, 400])
    assert [a.nearest_telemetry_index for a in aligned] == [0, 1, 2]
    assert [a.delta_ns for a in aligned] == [-10, -10, 10]


def test_alignment_without_telemetry():
    aligned = align_iterations_to_telemetry([1, 2], [])
    assert all(a.nearest_telemetry_index is None for a in aligned)
