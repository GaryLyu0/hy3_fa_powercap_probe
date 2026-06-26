from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

from hy3_fa_powercap.config import BackendConfig


class BackendError(RuntimeError):
    """Raised when a requested attention backend is unavailable or fails."""


@dataclass(frozen=True)
class BackendInfo:
    requested_backend: str
    actual_backend: str | None
    import_ok: bool
    import_error: str | None
    fallback_reason: str | None = None
    version: str | None = None


class AttentionBackend(Protocol):
    name: str
    info: BackendInfo

    def smoke_test(self) -> None:
        ...

    def run_attention(self, q: Any, k: Any, v: Any, *, causal: bool) -> Any:
        ...


def select_backend(config: BackendConfig) -> AttentionBackend:
    if config.requested == "flash_attn":
        from .flash_attn_backend import FlashAttentionBackend

        try:
            return FlashAttentionBackend(config)
        except BackendError as exc:
            if not config.allow_backend_fallback:
                raise
            from .sdpa_backend import SDPABackend

            backend = SDPABackend(config)
            object.__setattr__(
                backend,
                "info",
                BackendInfo(
                    requested_backend="flash_attn",
                    actual_backend=backend.name,
                    import_ok=backend.info.import_ok,
                    import_error=backend.info.import_error,
                    fallback_reason=str(exc),
                    version=backend.info.version,
                ),
            )
            return backend
    if config.requested == "sdpa":
        from .sdpa_backend import SDPABackend

        return SDPABackend(config)
    raise BackendError(f"Unsupported backend {config.requested!r}")
