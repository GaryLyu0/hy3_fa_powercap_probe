from hy3_fa_powercap.analysis.report import summarize_iterations, write_report


def test_report_generation(tmp_path):
    rows = [
        {"cuda_duration_us": 10.0, "finite_output": True, "error_text": None},
        {"cuda_duration_us": 12.0, "finite_output": False, "error_text": "nan"},
    ]
    summary = summarize_iterations(rows)
    assert summary["iteration_count"] == 2
    assert summary["finite_output_failures"] == 1
    path = write_report(tmp_path / "run", summary, {"backend": "mock", "stage": 1, "replica_count": 1})
    assert path.exists()
    assert "not proof" in path.read_text(encoding="utf-8")
