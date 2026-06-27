from __future__ import annotations

from importlib import metadata
from typing import Any

from hy3_fa_powercap.config import BackendConfig

from .base import BackendError, BackendInfo


def to_sdpa_layout(q: Any, k: Any, v: Any) -> tuple[Any, Any, Any]:
    """Convert [batch, sequence, heads, dim] tensors to SDPA layout."""
    return q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)


def from_sdpa_layout(output: Any) -> Any:
    """Convert [batch, heads, sequence, dim] output to the common layout."""
    return output.transpose(1, 2)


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


def causal_mask_pattern(query_length: int, kv_length: int, *, causal: bool) -> list[list[bool]]:
    if query_length <= 0 or kv_length <= 0:
        raise BackendError("query_length and kv_length must be positive")
    if causal and query_length > kv_length:
        raise BackendError(
            f"causal chunked prefill requires query_length <= kv_length; got {query_length} > {kv_length}"
        )
    if not causal:
        return [[True] * kv_length for _ in range(query_length)]
    history_length = kv_length - query_length
    return [
        [key_index <= history_length + query_index for key_index in range(kv_length)]
        for query_index in range(query_length)
    ]


def sdpa_causal_parameters(
    torch: Any,
    *,
    query_length: int,
    kv_length: int,
    causal: bool,
    device: Any,
) -> tuple[Any | None, bool]:
    if not causal:
        return None, False
    if query_length > kv_length:
        raise BackendError(
            f"causal chunked prefill requires query_length <= kv_length; got {query_length} > {kv_length}"
        )
    if query_length == kv_length:
        return None, True
    try:
        from torch.nn.attention.bias import causal_lower_right

        return causal_lower_right(query_length, kv_length), False
    except (ImportError, AttributeError, RuntimeError, TypeError):
        diagonal = kv_length - query_length
        mask = torch.ones(
            (query_length, kv_length), dtype=torch.bool, device=device
        ).tril(diagonal=diagonal)
        return mask, False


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
            query_length = int(q_sdpa.shape[2])
            kv_length = int(k_sdpa.shape[2])
            attention_mask, use_is_causal = sdpa_causal_parameters(
                torch,
                query_length=query_length,
                kv_length=kv_length,
                causal=causal,
                device=q_sdpa.device,
            )
            kwargs = {"attn_mask": attention_mask, "is_causal": use_is_causal}
            if self.config.sdpa_flash_only:
                with torch.backends.cuda.sdp_kernel(
                    enable_flash=True, enable_mem_efficient=False, enable_math=False
                ):
                    output = F.scaled_dot_product_attention(q_sdpa, k_sdpa, v_sdpa, **kwargs)
            else:
                output = F.scaled_dot_product_attention(q_sdpa, k_sdpa, v_sdpa, **kwargs)
            return from_sdpa_layout(output)
        except BackendError:
            raise
        except Exception as exc:
            raise BackendError(f"PyTorch SDPA execution failed: {exc!r}") from exc


def _package_version(name: str) -> str | None:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None
