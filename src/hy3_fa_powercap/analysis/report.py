from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .stability import latency_stats


def summarize_iterations(
    iterations: list[dict[str, Any]], spike_mad_multiplier: float = 5.0
) -> dict[str, Any]:
    durations = [
        float(row["cuda_duration_us"])
        for row in iterations
        if row.get("cuda_duration_us") is not None
    ]
    stats = latency_stats(durations, spike_mad_multiplier)
    return {
        "iteration_count": len(iterations),
        "latency": stats.__dict__,
        "mismatch_count": sum(int(row.get("mismatch_count", 0)) for row in iterations),
        "intra_run_drift_mismatch_count": sum(
            int(row.get("intra_run_drift_mismatch_count", row.get("mismatch_count", 0)))
            for row in iterations
        ),
        "cross_run_golden_mismatch_count": sum(
            int(row.get("cross_run_golden_mismatch_count", 0)) for row in iterations
        ),
        "nan_count": sum(int(row.get("nan_count", 0)) for row in iterations),
        "inf_count": sum(int(row.get("inf_count", 0)) for row in iterations),
        "finite_output_failures": sum(
            int(row.get("finite_failure_count", not bool(row.get("finite_output", True))))
            for row in iterations
        ),
        "backend_errors": sum(
            int(row.get("backend_error_count", bool(row.get("error_text"))))
            for row in iterations
        ),
        "cuda_errors": sum(int(row.get("cuda_error_count", 0)) for row in iterations),
    }


def write_report(result_dir: Path, summary: dict[str, Any], metadata: dict[str, Any]) -> Path:
    result_dir.mkdir(parents=True, exist_ok=True)
    (result_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8"
    )
    latency = summary.get("latency", {})
    telemetry = summary.get("telemetry", {})
    correctness = metadata.get("small_shape_validation", {})
    golden = summary.get("golden", {})
    gate = metadata.get("temperature_gate", {})
    lines = [
        "# Hy3 FlashAttention Power-Cap Probe Report",
        "",
        "## Run",
        "",
        f"- Backend requested: {_display(metadata.get('backend_requested'))}",
        f"- Backend actual: {_display(metadata.get('backend_actual', metadata.get('backend')))}",
        f"- Stage or schedule: {_display(metadata.get('executed_stage_schedule', metadata.get('stage')))}",
        f"- Replica count: {_display(metadata.get('replica_count'))}",
        f"- Separate CUDA stream per replica: {_display(metadata.get('separate_cuda_streams'))}",
        "- CUDA timing scope: whole replica group, from a shared start event to the latest replica end event",
        f"- Small-shape backend validation: {_display(correctness.get('status'))}",
        "",
        "## Temperature Gate",
        "",
        f"- Policy: {_display(gate.get('policy'))}",
        f"- Gate threshold C: {_number(gate.get('gate_below_c'))}",
        f"- Initial/start temperature C: {_number(gate.get('initial_temperature_c'))} / {_number(gate.get('benchmark_start_temperature_c'))}",
        f"- Wait duration sec: {_number(gate.get('wait_duration_sec'))}",
        f"- Timeout occurred: {_display(gate.get('timeout_occurred'))}",
        f"- Bypass used: {_display(gate.get('bypass_used'))}",
        "",
        "## Performance",
        "",
        f"- Iterations: {summary.get('iteration_count', 0)}",
        f"- Latency p50 us: {_number(latency.get('p50_us'))}",
        f"- Latency p95 us: {_number(latency.get('p95_us'))}",
        f"- Latency p99 us: {_number(latency.get('p99_us'))}",
        f"- Latency coefficient of variation: {_number(latency.get('coefficient_of_variation'))}",
        f"- Latency spike rate: {_number(latency.get('spike_rate'))}",
        f"- Effective rates by stage: {_display(summary.get('attention_costs'))}",
        "",
        "## Telemetry",
        "",
        f"- Power average/std/p95/max W: {_number(telemetry.get('power_avg_w'))} / {_number(telemetry.get('power_std_w'))} / {_number(telemetry.get('power_p95_w'))} / {_number(telemetry.get('power_max_w'))}",
        f"- Enforced power limit W: {_number(telemetry.get('enforced_power_limit_w'))}",
        f"- Power-cap residency: {_number(telemetry.get('power_cap_residency'))}",
        f"- Software power-cap event residency: {_number(telemetry.get('software_power_cap_event_residency'))}",
        f"- SM clock average/std/min MHz: {_number(telemetry.get('sm_clock_avg_mhz'))} / {_number(telemetry.get('sm_clock_std_mhz'))} / {_number(telemetry.get('sm_clock_min_mhz'))}",
        f"- Clock drop rate: {_number(telemetry.get('clock_drop_rate'))}",
        f"- Temperature average/max C: {_number(telemetry.get('temperature_avg_c'))} / {_number(telemetry.get('temperature_max_c'))}",
        f"- Temperature slope C/min: {_number(telemetry.get('temperature_slope_c_per_min'))}",
        f"- GPU/memory utilization average pct: {_number(telemetry.get('gpu_util_avg_pct'))} / {_number(telemetry.get('memory_util_avg_pct'))}",
        f"- Maximum memory used MB: {_number(telemetry.get('memory_used_max_mb'))}",
        f"- Telemetry warnings: {_display(telemetry.get('warnings'))}",
        "",
        "## Correctness",
        "",
        f"- Intra-run drift mismatches: {summary.get('intra_run_drift_mismatch_count', 0)}",
        f"- Cross-run golden mismatches: {summary.get('cross_run_golden_mismatch_count', 0)}",
        f"- Golden saved path: {_display(golden.get('saved_path'))}",
        f"- Golden loaded path: {_display(golden.get('loaded_path'))}",
        f"- Golden metadata status: {_display(golden.get('metadata_status'))}",
        f"- NaN count: {summary.get('nan_count', 0)}",
        f"- Inf count: {summary.get('inf_count', 0)}",
        f"- Finite-output failures: {summary.get('finite_output_failures', 0)}",
        f"- Backend errors: {summary.get('backend_errors', 0)}",
        f"- CUDA errors: {summary.get('cuda_errors', 0)}",
        "",
        "Missing telemetry fields are reported as null. This report is not proof that an RTX 5090 benchmark passed unless it was produced on that workstation.",
    ]
    report_path = result_dir / "report.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report_path


def _number(value: Any) -> str:
    return "null" if value is None else f"{float(value):.6g}"


def _display(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, (dict, list)):
        return json.dumps(value, sort_keys=True)
    return str(value)
