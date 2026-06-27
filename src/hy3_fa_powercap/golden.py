from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any


SCHEMA_VERSION = 1


class GoldenError(ValueError):
    """Raised when a golden file is unsafe or incompatible with a run."""


def load_golden(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise GoldenError(f"Golden file does not exist: {path}") from exc
    except (OSError, json.JSONDecodeError) as exc:
        raise GoldenError(f"Could not read golden file {path}: {exc}") from exc
    if not isinstance(data, dict) or data.get("schema_version") != SCHEMA_VERSION:
        raise GoldenError(f"Unsupported or missing golden schema_version in {path}")
    if not isinstance(data.get("metadata"), dict) or not isinstance(data.get("samples"), list):
        raise GoldenError(f"Golden file {path} must contain metadata and samples")
    return data


def save_golden(path: Path, data: dict[str, Any], *, overwrite: bool) -> None:
    if path.exists() and not overwrite:
        raise GoldenError(
            f"Golden file already exists: {path}. Pass --overwrite-golden to replace it."
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def build_golden_document(
    metadata: dict[str, Any], samples: list[dict[str, Any]]
) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "metadata": metadata,
        "samples": samples,
    }


def validate_golden_metadata(
    loaded: dict[str, Any],
    expected: dict[str, Any],
    *,
    allow_mismatch: bool,
) -> dict[str, Any]:
    actual = loaded["metadata"]
    checked_fields = (
        "config_hash",
        "backend_actual",
        "dtype",
        "batch_size",
        "query_heads",
        "kv_heads",
        "head_dim",
        "query_length",
        "stages",
        "replica_count",
        "random_seed",
        "sample_count",
    )
    mismatches = {
        field: {"golden": actual.get(field), "current": expected.get(field)}
        for field in checked_fields
        if actual.get(field) != expected.get(field)
    }
    if mismatches and not allow_mismatch:
        details = "; ".join(
            f"{field}: golden={values['golden']!r}, current={values['current']!r}"
            for field, values in mismatches.items()
        )
        raise GoldenError(f"Golden metadata mismatch: {details}")
    return {
        "status": "mismatch-allowed" if mismatches else "matched",
        "mismatches": mismatches,
    }


def index_golden_samples(
    loaded: dict[str, Any],
) -> dict[tuple[int, int], dict[str, Any]]:
    indexed: dict[tuple[int, int], dict[str, Any]] = {}
    for sample in loaded["samples"]:
        if not isinstance(sample, dict):
            raise GoldenError("Golden samples must be JSON objects")
        try:
            key = (int(sample["stage"]), int(sample["replica_index"]))
            indices = [int(value) for value in sample["indices"]]
            values = [float(value) for value in sample["values"]]
        except (KeyError, TypeError, ValueError) as exc:
            raise GoldenError(f"Invalid golden sample entry: {sample!r}") from exc
        if len(indices) != len(values):
            raise GoldenError(f"Golden indices/value length mismatch for stage/replica {key}")
        if key in indexed:
            raise GoldenError(f"Duplicate golden sample for stage/replica {key}")
        indexed[key] = {**sample, "indices": indices, "values": values}
    return indexed
