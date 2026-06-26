"""Allow `python -m hy3_fa_powercap` from a fresh source checkout."""
from __future__ import annotations

import sys
from pathlib import Path

src = Path(__file__).resolve().parent / "src"
if src.is_dir() and str(src) not in sys.path:
    sys.path.insert(0, str(src))
