import json
from types import SimpleNamespace

import pytest

from hy3_fa_powercap import cli


@pytest.mark.parametrize(
    ("succeeded", "expected_code"),
    [(True, 0), (False, 3)],
)
def test_calibration_cli_exit_code(monkeypatch, tmp_path, capsys, succeeded, expected_code):
    result_dir = tmp_path / "calibration"
    result_dir.mkdir()
    (result_dir / "calibration_summary.json").write_text(
        json.dumps(
            {
                "calibration_succeeded": succeeded,
                "selected_replica_count": 2 if succeeded else None,
                "status": "selected" if succeeded else "no candidate reached threshold",
            }
        ),
        encoding="utf-8",
    )
    (result_dir / "calibration_report.md").write_text(
        "# Calibration\n", encoding="utf-8"
    )

    monkeypatch.setattr(cli, "load_config", lambda _path: object())
    monkeypatch.setattr(cli, "calibrate_replicas", lambda *_args, **_kwargs: result_dir)
    args = SimpleNamespace(
        config="config.yaml",
        gpu=0,
        replicas=[1, 2, 4],
        stage=5,
        warmup_sec=10.0,
        steady_sec=30.0,
        residency_threshold=0.9,
        allow_backend_fallback=False,
    )

    assert cli.cmd_calibrate(args) == expected_code
    assert (result_dir / "calibration_report.md").exists()
    captured = capsys.readouterr()
    assert f'"calibration_succeeded": {str(succeeded).lower()}' in captured.out
    assert f"wrote calibration result directory: {result_dir}" in captured.out
    if succeeded:
        assert captured.err == ""
    else:
        assert "did not find a valid power-cap-saturating replica count" in captured.err
