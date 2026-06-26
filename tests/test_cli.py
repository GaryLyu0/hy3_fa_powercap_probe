from pathlib import Path

import pytest

from hy3_fa_powercap.cli import main


def test_cli_help_is_cpu_safe(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["--help"])
    assert exc.value.code == 0
    assert "validate-config" in capsys.readouterr().out


def test_cli_validate_config(capsys):
    assert main(["validate-config", "--config", str(Path("configs/hy3_tp4_chunk16k.yaml"))]) == 0
    out = capsys.readouterr().out
    assert "valid config" in out
    assert "stage 5" in out
