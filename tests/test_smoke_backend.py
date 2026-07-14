import pytest

from hy3_fa_powercap import runner
from hy3_fa_powercap.backends.base import BackendInfo
from hy3_fa_powercap.config import load_config


class _FakeCuda:
    def __init__(self):
        self.synchronized = False

    def synchronize(self):
        self.synchronized = True


class _FiniteResult:
    def all(self):
        return self

    def item(self):
        return True


class _FakeTorch:
    def __init__(self):
        self.cuda = _FakeCuda()

    def isfinite(self, _output):
        return _FiniteResult()


class _FakeBackend:
    name = "fake_backend"
    info = BackendInfo(
        requested_backend="flash_attn",
        actual_backend="fake_backend",
        import_ok=True,
        import_error=None,
    )

    def __init__(self):
        self.smoked = False
        self.causal = None

    def smoke_test(self):
        self.smoked = True

    def run_attention(self, q, k, v, *, causal):
        self.causal = causal
        return object()


def test_representative_smoke_builds_stage_shape_from_config(monkeypatch):
    cfg = load_config("configs/hy3_tp4_chunk16k.yaml")
    fake_torch = _FakeTorch()
    fake_backend = _FakeBackend()
    recorded = {}

    def fake_select_backend(backend_cfg):
        recorded["allow_backend_fallback"] = backend_cfg.allow_backend_fallback
        return fake_backend

    def fake_allocate_tensors(torch, shape, *, seed):
        recorded["torch"] = torch
        recorded["shape"] = shape
        recorded["seed"] = seed
        return object(), object(), object()

    monkeypatch.setattr(runner, "_require_cuda_torch", lambda gpu_index: fake_torch)
    monkeypatch.setattr(runner, "select_backend", fake_select_backend)
    monkeypatch.setattr(runner, "_allocate_tensors", fake_allocate_tensors)

    result = runner.smoke_backend(
        cfg,
        gpu_index=0,
        level="representative",
        query_length=1024,
        kv_length=4096,
        allow_backend_fallback=True,
    )

    shape = recorded["shape"]
    assert shape.batch_size == cfg.workload.batch_size
    assert shape.query_heads == cfg.workload.query_heads
    assert shape.kv_heads == cfg.workload.kv_heads
    assert shape.head_dim == cfg.workload.head_dim
    assert shape.query_length == 1024
    assert shape.kv_length == 4096
    assert shape.history_length == 4096 - 1024
    assert shape.dtype == cfg.workload.dtype
    assert shape.causal == cfg.workload.causal
    assert recorded["seed"] == cfg.correctness.seed
    assert recorded["torch"] is fake_torch
    assert recorded["allow_backend_fallback"] is True
    assert fake_backend.smoked is True
    assert fake_backend.causal == cfg.workload.causal
    assert fake_torch.cuda.synchronized is True
    assert result["representative_smoke"] == "passed"
    assert result["query_length"] == 1024
    assert result["kv_length"] == 4096
    assert result["query_heads"] == cfg.workload.query_heads
    assert result["kv_heads"] == cfg.workload.kv_heads
    assert result["head_dim"] == cfg.workload.head_dim
    assert result["dtype"] == cfg.workload.dtype
    assert result["causal"] == cfg.workload.causal
    assert result["output_finite"] is True


@pytest.mark.parametrize(
    ("query_length", "kv_length"),
    [
        (0, 4096),
        (4097, 4096),
    ],
)
def test_representative_smoke_keeps_shape_validation(monkeypatch, query_length, kv_length):
    cfg = load_config("configs/hy3_tp4_chunk16k.yaml")

    monkeypatch.setattr(runner, "_require_cuda_torch", lambda gpu_index: _FakeTorch())
    monkeypatch.setattr(runner, "select_backend", lambda backend_cfg: _FakeBackend())

    with pytest.raises(runner.RunError, match="0 < query_length <= kv_length"):
        runner.smoke_backend(
            cfg,
            gpu_index=0,
            level="representative",
            query_length=query_length,
            kv_length=kv_length,
            allow_backend_fallback=False,
        )