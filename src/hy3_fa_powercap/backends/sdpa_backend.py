from __future__ import annotations

from importlib import metadata
from typing import Any

from hy3_fa_powercap.config import BackendConfig

from .base import BackendError, BackendInfo


def to_sdpa_layout(q: Any, k: Any, v: Any) -> tuple[Any, Any, Any]:
    """Convert [batch, sequence, heads, dim] tensors to SDPA layout."""
    return q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)


def expand_gqa_heads(q: Any, k: Any, v: Any) -> tuple[Any, Any, Any]:
    query_heads = int(q.shape[1])
    kv_heads = int(k.shape[1])
    if int(v.shape[1]) != kv_heads:
        raise BackendError("K and V must have the same number of heads")
    if query_heads % kv_heads != 0:
        raise BackendError(
            f"query_heads ({query_heads}) must be divisible by kv_heads ({kv_heads})"
        )
    repeat = query_heads // kv_heads
    if repeat > 1:
        k = k.repeat_interleave(repeat, dim=1)
        v = v.repeat_interleave(repeat, dim=1)
    return q, k, v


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
        k = torch.randn((1, 16, 2, 128), device="cuda", dtype=torch.bfloat16)
        v = torch.randn((1, 16, 2, 128), device="cuda", dtype=torch.bfloat16)
        self.run_attention(q, k, v, causal=True)
        torch.cuda.synchronize()

    def run_attention(self, q: Any, k: Any, v: Any, *, causal: bool) -> Any:
        import torch
        import torch.nn.functional as F

        try:
            q_sdpa, k_sdpa, v_sdpa = expand_gqa_heads(*to_sdpa_layout(q, k, v))
            if self.config.sdpa_flash_only:
                with torch.backends.cuda.sdp_kernel(
                    enable_flash=True, enable_mem_efficient=False, enable_math=False
                ):
                    output = F.scaled_dot_product_attention(
                        q_sdpa, k_sdpa, v_sdpa, is_causal=causal
                    )
            else:
                output = F.scaled_dot_product_attention(
                    q_sdpa, k_sdpa, v_sdpa, is_causal=causal
                )
            return output.transpose(1, 2)
        except Exception as exc:
            raise BackendError(f"PyTorch SDPA execution failed: {exc!r}") from exc


def _package_version(name: str) -> str | None:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None
