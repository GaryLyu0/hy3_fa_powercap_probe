from __future__ import annotations

from importlib import metadata
from typing import Any

from hy3_fa_powercap.config import BackendConfig

from .base import BackendError, BackendInfo


class SDPABackend:
    name = "sdpa"

    def __init__(self, config: BackendConfig):
        self.config = config
        try:
            import torch  # noqa: F401
        except Exception as exc:
            self.info = BackendInfo("sdpa", None, False, repr(exc))
            raise BackendError("PyTorch is required for the SDPA backend.") from exc
        self.info = BackendInfo("sdpa", self.name, True, None, version=_package_version("torch"))

    def smoke_test(self) -> None:
        import torch

        if not torch.cuda.is_available():
            raise BackendError("SDPA smoke test requires CUDA; no CUDA device is available.")
        q = torch.randn((1, 16, 16, 128), device="cuda", dtype=torch.bfloat16)
        k = torch.randn((1, 2, 16, 128), device="cuda", dtype=torch.bfloat16).repeat_interleave(8, dim=1)
        v = torch.randn((1, 2, 16, 128), device="cuda", dtype=torch.bfloat16).repeat_interleave(8, dim=1)
        self.run_attention(q, k, v, causal=True)
        torch.cuda.synchronize()

    def run_attention(self, q: Any, k: Any, v: Any, *, causal: bool) -> Any:
        import torch
        import torch.nn.functional as F

        try:
            if self.config.sdpa_flash_only:
                with torch.backends.cuda.sdp_kernel(enable_flash=True, enable_mem_efficient=False, enable_math=False):
                    return F.scaled_dot_product_attention(q, k, v, is_causal=causal)
            return F.scaled_dot_product_attention(q, k, v, is_causal=causal)
        except Exception as exc:
            raise BackendError(f"PyTorch SDPA execution failed: {exc!r}") from exc


def _package_version(name: str) -> str | None:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None
