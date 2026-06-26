"""Source-checkout shim for `python -m hy3_fa_powercap`.

The real package lives under src/hy3_fa_powercap. This shim makes direct
commands from a fresh checkout work before an editable install.
"""
from __future__ import annotations

from pathlib import Path

_src_pkg = Path(__file__).resolve().parent.parent / "src" / "hy3_fa_powercap"
__path__ = [str(_src_pkg)]

_init = _src_pkg / "__init__.py"
if _init.is_file():
    exec(compile(_init.read_text(encoding="utf-8"), str(_init), "exec"))
