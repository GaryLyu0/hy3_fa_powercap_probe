from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
import sys

from .config import ConfigError, load_config
from .environment import write_environment
from .runner import RunError, calibrate_replicas, run_benchmark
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
    parser = argparse.ArgumentParser(prog="hy3_fa_powercap", description="Hy3 FlashAttention power-cap probe")
    parser.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    sub = parser.add_subparsers(required=True)

    validate = sub.add_parser("validate-config", help="Validate a benchmark configuration without CUDA imports")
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
    run.set_defaults(func=cmd_run)

    calibrate = sub.add_parser("calibrate", help="Calibrate replica count against the enforced power limit")
    add_common_run_args(calibrate, include_single_replicas=False)
    calibrate.add_argument("--replicas", type=int, nargs="+", default=[1, 2, 4])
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
        gpu_index=args.gpu,
        allow_backend_fallback=args.allow_backend_fallback,
    )
    print(f"wrote result directory: {result_dir}")
    return 0


def cmd_calibrate(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    data = calibrate_replicas(cfg, gpu_index=args.gpu, replicas=args.replicas)
    print(json.dumps(data, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
