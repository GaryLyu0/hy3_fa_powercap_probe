from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
import sys

from .config import ConfigError, load_config
from .environment import write_environment
from .runner import RunError, calibrate_replicas, run_benchmark, smoke_backend
from .workload import stage_shapes


LOG_FORMAT = "%(levelname)s %(name)s: %(message)s"


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(level=getattr(logging, args.log_level), format=LOG_FORMAT)
    try:
        return int(args.func(args) or 0)
    except (ConfigError, RunError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="hy3_fa_powercap", description="Hy3 FlashAttention power-cap probe"
    )
    parser.add_argument(
        "--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"]
    )
    sub = parser.add_subparsers(required=True)

    validate = sub.add_parser(
        "validate-config", help="Validate a benchmark configuration without CUDA imports"
    )
    validate.add_argument("--config", required=True, type=Path)
    validate.set_defaults(func=cmd_validate_config)

    env = sub.add_parser("preflight", help="Collect environment data; does not modify power limits")
    env.add_argument("--gpu", type=int, default=0)
    env.add_argument("--output", type=Path, default=Path("environment.json"))
    env.set_defaults(func=cmd_preflight)

    run = sub.add_parser("run", help="Run a target-GPU benchmark")
    add_common_run_args(run, include_single_replicas=True)
    run.add_argument("--mode", choices=["fixed", "stage-cycle"], required=True)
    run.add_argument("--stage", type=int)
    run.add_argument("--stage-dwell-sec", type=float)
    run.add_argument("--cycles", type=int)
    run.add_argument(
        "--stage-cycle-steady-sec",
        type=float,
        help="Explicit stage-cycle duration override; otherwise cycles * stages * dwell is used",
    )
    run.add_argument("--save-golden", type=Path)
    run.add_argument("--load-golden", type=Path)
    run.add_argument("--overwrite-golden", action="store_true")
    run.add_argument("--allow-golden-metadata-mismatch", action="store_true")
    run.add_argument(
        "--temperature-policy", choices=["continuous", "temperature-gated"]
    )
    run.add_argument("--temperature-gate-below-c", type=float)
    run.add_argument("--temperature-gate-timeout-sec", type=float, default=900.0)
    run.add_argument("--temperature-gate-interval-sec", type=float, default=5.0)
    run.add_argument(
        "--temperature-gate-timeout-policy",
        choices=["fail", "continue"],
        default="fail",
    )
    run.add_argument("--allow-temperature-gate-bypass", action="store_true")
    run.set_defaults(func=cmd_run)

    smoke = sub.add_parser("smoke", help="Run tiny or representative backend smoke checks")
    smoke.add_argument("--config", required=True, type=Path)
    smoke.add_argument("--gpu", type=int, default=0)
    smoke.add_argument("--level", choices=["tiny", "representative"], default="tiny")
    smoke.add_argument("--query-length", type=int, default=1024)
    smoke.add_argument("--kv-length", type=int, default=4096)
    smoke.add_argument("--allow-backend-fallback", action="store_true")
    smoke.set_defaults(func=cmd_smoke)

    calibrate = sub.add_parser(
        "calibrate", help="Calibrate replica count against the enforced power limit"
    )
    add_common_run_args(calibrate, include_single_replicas=False)
    calibrate.set_defaults(warmup_sec=10.0, steady_sec=30.0)
    calibrate.add_argument("--stage", type=int, default=5)
    calibrate.add_argument("--replicas", type=int, nargs="+", default=[1, 2, 4])
    calibrate.add_argument("--residency-threshold", type=float, default=0.9)
    calibrate.set_defaults(func=cmd_calibrate)
    return parser


def add_common_run_args(parser: argparse.ArgumentParser, *, include_single_replicas: bool) -> None:
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--gpu", type=int, default=0)
    if include_single_replicas:
        parser.add_argument("--replicas", type=int, default=None)
    parser.add_argument("--warmup-sec", type=float)
    parser.add_argument("--steady-sec", type=float)
    parser.add_argument("--allow-backend-fallback", action="store_true")


def cmd_validate_config(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    print(f"valid config: {cfg.name}")
    for shape in stage_shapes(cfg.workload):
        print(
            f"stage {shape.stage}: q={shape.query_length} kv={shape.kv_length} "
            f"heads={shape.query_heads}/{shape.kv_heads} d={shape.head_dim} causal={shape.causal}"
        )
    return 0


def cmd_preflight(args: argparse.Namespace) -> int:
    env = write_environment(args.output, gpu_index=args.gpu)
    print(json.dumps(env, indent=2, sort_keys=True))
    print(f"wrote {args.output}")
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    result_dir = run_benchmark(
        cfg,
        mode=args.mode,
        stage=args.stage,
        replicas=args.replicas or cfg.replicas.default,
        warmup_sec=args.warmup_sec,
        steady_sec=args.steady_sec,
        stage_dwell_sec=args.stage_dwell_sec,
        cycles=args.cycles,
        stage_cycle_steady_sec=args.stage_cycle_steady_sec,
        gpu_index=args.gpu,
        allow_backend_fallback=args.allow_backend_fallback,
        save_golden_path=args.save_golden,
        load_golden_path=args.load_golden,
        overwrite_golden=args.overwrite_golden,
        allow_golden_metadata_mismatch=args.allow_golden_metadata_mismatch,
        temperature_policy=args.temperature_policy,
        temperature_gate_below_c=args.temperature_gate_below_c,
        temperature_gate_timeout_sec=args.temperature_gate_timeout_sec,
        temperature_gate_interval_sec=args.temperature_gate_interval_sec,
        temperature_gate_timeout_policy=args.temperature_gate_timeout_policy,
        allow_temperature_gate_bypass=args.allow_temperature_gate_bypass,
    )
    print(f"wrote result directory: {result_dir}")
    return 0


def cmd_smoke(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    result = smoke_backend(
        cfg,
        gpu_index=args.gpu,
        level=args.level,
        query_length=args.query_length,
        kv_length=args.kv_length,
        allow_backend_fallback=args.allow_backend_fallback,
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


def cmd_calibrate(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    result_dir = calibrate_replicas(
        cfg,
        gpu_index=args.gpu,
        replicas=args.replicas,
        stage=args.stage,
        warmup_sec=args.warmup_sec,
        steady_sec=args.steady_sec,
        residency_threshold=args.residency_threshold,
        allow_backend_fallback=args.allow_backend_fallback,
    )
    summary = json.loads((result_dir / "calibration_summary.json").read_text(encoding="utf-8"))
    print(json.dumps(summary, indent=2, sort_keys=True))
    print(f"wrote calibration result directory: {result_dir}")
    if summary["calibration_succeeded"]:
        return 0
    print(
        "calibration did not find a valid power-cap-saturating replica count; "
        "review calibration_report.md",
        file=sys.stderr,
    )
    return 3


if __name__ == "__main__":
    raise SystemExit(main())
