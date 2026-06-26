from __future__ import annotations

from importlib import metadata
from typing import Any

from hy3_fa_powercap.config import BackendConfig

from .base import BackendError, BackendInfo


class FlashAttentionBackend:
    name = "flash_attn"

    def __init__(self, config: BackendConfig):
        self.config = config
        try:
            from flash_attn import flash_attn_with_kvcache  # type: ignore
        except Exception as exc:
            self.info = BackendInfo("flash_attn", None, False, repr(exc))
            raise BackendError(
                "Requested FlashAttention backend could not be imported. "
                "Install a target-compatible FlashAttention build or rerun with "
                "--allow-backend-fallback for SDPA fallback."
            ) from exc
        self._impl = flash_attn_with_kvcache
        self.info = BackendInfo(
            requested_backend="flash_attn",
            actual_backend=self.name,
            import_ok=True,
            import_error=None,
            version=_package_version("flash-attn"),
        )

    def smoke_test(self) -> None:
        try:
            import torch

            if not torch.cuda.is_available():
                raise BackendError("FlashAttention smoke test requires CUDA; no CUDA device is available.")
            q = torch.randn((1, 1, 16, 128), device="cuda", dtype=torch.bfloat16)
            k = torch.randn((1, 1, 2, 128), device="cuda", dtype=torch.bfloat16)
            v = torch.randn((1, 1, 2, 128), device="cuda", dtype=torch.bfloat16)
            self.run_attention(q, k, v, causal=True)
            torch.cuda.synchronize()
        except BackendError:
            raise
        except Exception as exc:
            raise BackendError(f"FlashAttention smoke test failed with actionable error: {exc!r}") from exc

    def run_attention(self, q: Any, k: Any, v: Any, *, causal: bool) -> Any:
        try:
            kwargs = {"causal": causal}
            num_splits = self.config.optional_parameters.get("num_splits")
            if num_splits is not None:
                kwargs["num_splits"] = num_splits
            return self._impl(q, k, v, **kwargs)
        except Exception as exc:
            raise BackendError(f"FlashAttention execution failed: {exc!r}") from exc


def _package_version(name: str) -> str | None:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None
