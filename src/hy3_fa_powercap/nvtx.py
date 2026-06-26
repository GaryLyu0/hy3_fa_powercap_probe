from __future__ import annotations

from contextlib import contextmanager
from typing import Iterator


@contextmanager
def nvtx_range(name: str) -> Iterator[None]:
    try:
        import torch

        torch.cuda.nvtx.range_push(name)
        try:
            yield
        finally:
            torch.cuda.nvtx.range_pop()
    except Exception:
        yield
