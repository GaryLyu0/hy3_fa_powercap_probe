from __future__ import annotations

import hashlib
from typing import Any


def deterministic_sample_indices(numel: int, sample_count: int, seed: int) -> list[int]:
    if numel <= 0 or sample_count <= 0:
        return []
    count = min(numel, sample_count)
    # A local linear congruential sequence is stable across Python and torch versions.
    state = seed & 0x7FFFFFFF
    indices: list[int] = []
    seen: set[int] = set()
    while len(indices) < count:
        state = (1103515245 * state + 12345) & 0x7FFFFFFF
        index = state % numel
        if index not in seen:
            seen.add(index)
            indices.append(index)
    return indices


def sample_output(torch: Any, tensor: Any, indices: list[int]) -> Any:
    if not indices:
        return torch.empty(0, dtype=torch.float32)
    index_tensor = torch.tensor(indices, device=tensor.device, dtype=torch.long)
    return tensor.detach().flatten().index_select(0, index_tensor).to("cpu", dtype=torch.float32)


def compare_samples(torch: Any, actual: Any, golden: Any, *, atol: float, rtol: float) -> dict[str, Any]:
    nan_count = int(torch.isnan(actual).sum().item())
    inf_count = int(torch.isinf(actual).sum().item())
    finite = torch.isfinite(actual)
    close = torch.isclose(actual, golden, atol=atol, rtol=rtol, equal_nan=False)
    mismatch_count = int((~close).sum().item())
    return {
        "mismatch_count": mismatch_count,
        "nan_count": nan_count,
        "inf_count": inf_count,
        "finite_failure_count": int((~finite).sum().item()),
        "fingerprint": hashlib.sha256(actual.numpy().tobytes()).hexdigest(),
    }
