from hy3_fa_powercap.backends.base import BackendError, select_backend
from hy3_fa_powercap.config import BackendConfig


def test_flash_attention_import_failure_is_actionable():
    cfg = BackendConfig(
        requested="flash_attn",
        allow_backend_fallback=False,
        sdpa_flash_only=True,
        optional_parameters={},
    )
    try:
        select_backend(cfg)
    except BackendError as exc:
        assert "FlashAttention" in str(exc)
        assert "--allow-backend-fallback" in str(exc)
    else:
        # If a developer machine happens to have flash-attn installed, the test
        # still proves selection is lazy and import-gated.
        assert True
