from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .stability import latency_stats


def summarize_iterations(iterations: list[dict[str, Any]], spike_mad_multiplier: float = 5.0) -> dict[str, Any]:
    durations = [float(row["cuda_duration_us"]) for row in iterations if row.get("cuda_duration_us") is not None]
    finite_flags = [bool(row.get("finite_output", True)) for row in iterations]
    stats = latency_stats(durations, spike_mad_multiplier)
    return {
        "iteration_count": len(iterations),
        "latency": stats.__dict__,
        "finite_output_failures": sum(1 for flag in finite_flags if not flag),
        "backend_errors": sum(1 for row in iterations if row.get("error_text")),
    }


def write_report(result_dir: Path, summary: dict[str, Any], metadata: dict[str, Any]) -> Path:
    result_dir.mkdir(parents=True, exist_ok=False)
    (result_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    lines = [
        "# Hy3 FlashAttention Power-Cap Probe Report",
        "",
        f"- Backend: {metadata.get('backend', 'unknown')}",
        f"- Stage: {metadata.get('stage', 'mixed')}",
        f"- Replica count: {metadata.get('replica_count', 'unknown')}",
        f"- Power limit: {metadata.get('power_limit_watts', 'unknown')}",
        f"- Iterations: {summary.get('iteration_count', 0)}",
        f"- Latency p50 us: {summary.get('latency', {}).get('p50_us', 0):.3f}",
        f"- Latency p95 us: {summary.get('latency', {}).get('p95_us', 0):.3f}",
        f"- Latency p99 us: {summary.get('latency', {}).get('p99_us', 0):.3f}",
        f"- Finite-output failures: {summary.get('finite_output_failures', 0)}",
        f"- Backend errors: {summary.get('backend_errors', 0)}",
        "",
        "This report is generated from local result files. It is not proof that a target RTX 5090 benchmark passed unless produced on that workstation.",
    ]
    report_path = result_dir / "report.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report_path
