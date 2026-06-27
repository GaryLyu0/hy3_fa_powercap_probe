# Hy3 FlashAttention Power-Cap Probe

This repository contains a reproducible benchmark harness for studying a representative Hy3-preview FlashAttention workload under RTX 5090 software power limits, such as 400 W. It does not download or run the full Hy3-preview model and does not require Hy3 model weights.

The repository is designed for two machines:

- Development laptop: edit code, run CPU-only tests, validate configuration, prepare release or offline bundle files.
- Internal lab workstation: run the RTX 5090 preflight, smoke test, calibration, power-cap matrix, Nsight characterization, and result export.

Codex cannot inspect the lab workstation, so this repository does not claim that the target GPU benchmark has passed until it is actually run there.

## Representative workload

The default configuration in `configs/hy3_tp4_chunk16k.yaml` preserves one tensor-parallel rank of the Hy3-preview shape:

- batch size 1
- 16 query heads
- 2 KV heads
- head dimension 128
- BF16
- causal attention
- query length 16384
- cumulative KV lengths 16384, 32768, 49152, 65536, 81920

The five stages represent consecutive 16K chunked-prefill stages. The workload keeps the per-replica shape fixed and uses replica count 1, 2, or 4 to increase attention-derived load. Each replica owns independent Q/K/V tensors and a separate CUDA stream. Reported CUDA Event latency covers the whole concurrent replica group, from a shared start event to the latest replica end event.

## Laptop workflow

From the repository root:

```powershell
python -m hy3_fa_powercap validate-config `
  --config configs/hy3_tp4_chunk16k.yaml

pytest

powershell -ExecutionPolicy Bypass `
  -File scripts/laptop/verify_release.ps1
```

These commands are CPU-safe. They must not initialize CUDA or treat a missing NVIDIA GPU as a repository failure.

To prepare ordinary Python wheels for a restricted-network deployment:

```powershell
powershell -ExecutionPolicy Bypass `
  -File scripts/laptop/prepare_offline_bundle.ps1 `
  -PythonVersion 3.10 `
  -Platform win_amd64
```

GPU-specific packages, especially CUDA-enabled PyTorch and FlashAttention for the target stack, may need to be prepared on a compatible GPU/CUDA build machine. This repository does not assume FlashAttention SM120 wheels are universally available.

## Git workflow

On the laptop:

1. Create or modify code.
2. Run CPU-only tests.
3. Commit changes.
4. Push the repository.

On the internal laboratory workstation:

1. Pull the selected commit.
2. Record the commit hash.
3. Perform preflight.
4. Install dependencies from local or offline sources if necessary.
5. Run the smoke test.
6. Calibrate replica count.
7. Run the selected power-cap matrix.
8. Run short Nsight characterization separately.
9. Export results to a ZIP archive.
10. Restore the original power limit.

The lab workstation is not required to push code or benchmark results.

## Lab command examples

Preflight, read-only:

```powershell
powershell -ExecutionPolicy Bypass `
  -File scripts/lab/preflight.ps1 `
  -GpuIndex 0
```

Smoke tests:

```powershell
powershell -ExecutionPolicy Bypass `
  -File scripts/lab/run_smoke.ps1 `
  -GpuIndex 0 `
  -Level tiny

powershell -ExecutionPolicy Bypass `
  -File scripts/lab/run_smoke.ps1 `
  -GpuIndex 0 `
  -Level representative `
  -QueryLength 1024 `
  -KvLength 4096
```

The representative level preserves 16 query heads, 2 KV heads, head dimension 128, BF16, and causal attention without allocating the full 16K/80K workload.

Calibration:

```powershell
python -m hy3_fa_powercap calibrate `
  --config configs/hy3_tp4_chunk16k.yaml `
  --gpu 0 `
  --stage 5 `
  --replicas 1 2 4 `
  --warmup-sec 10 `
  --steady-sec 30
```

Fixed stage:

```powershell
python -m hy3_fa_powercap run `
  --config configs/hy3_tp4_chunk16k.yaml `
  --mode fixed `
  --stage 5 `
  --replicas 2 `
  --warmup-sec 60 `
  --steady-sec 180
```

Stage cycle:

```powershell
python -m hy3_fa_powercap run `
  --config configs/hy3_tp4_chunk16k.yaml `
  --mode stage-cycle `
  --stage-dwell-sec 20 `
  --cycles 10
```

In stage-cycle mode the default steady duration is derived as `cycles * 5 stages * stage_dwell_sec`; `--stage-cycle-steady-sec` is the explicit override.

Set 400 W explicitly:

```powershell
powershell -ExecutionPolicy Bypass `
  -File scripts/lab/set_power_limit.ps1 `
  -GpuIndex 0 `
  -PowerLimitWatts 400
```

Restore the default limit:

```powershell
powershell -ExecutionPolicy Bypass `
  -File scripts/lab/restore_power_limit.ps1 `
  -GpuIndex 0
```

## Outputs

Each benchmark run writes a unique timestamped directory under `results/` containing true YAML resolved configuration, the command, environment and run metadata, telemetry, sampled correctness data, per-iteration timing, summary JSON, logs, and a Markdown report. Calibration additionally writes `calibration_summary.json` and `calibration_report.md`, and exits nonzero when no candidate reaches the configured cap-residency threshold. Generated results, profiler reports, wheels, ZIP exports, and virtual environments are ignored by Git.

## Backend policy

The preferred backend is official FlashAttention through `flash_attn_with_kvcache`. The fallback backend is PyTorch SDPA with the CUDA Flash Attention implementation requested when available. Fallback is explicit: if FlashAttention imports but fails on the target workload, the run exits unless `--allow-backend-fallback` is supplied.

Nsight Compute characterization is separate from stability data because profiling can replay kernels and perturb timings.
