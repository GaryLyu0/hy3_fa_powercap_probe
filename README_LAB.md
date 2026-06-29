# Laboratory Guide

Use this guide on the internal RTX 5090 workstation after pulling the selected Git commit. Do not push benchmark outputs back to the repository unless a separate process explicitly asks for that.

## First commands after pulling

```powershell
git rev-parse HEAD

powershell -ExecutionPolicy Bypass `
  -File scripts/lab/preflight.ps1 `
  -GpuIndex 0

python -m hy3_fa_powercap validate-config `
  --config configs/hy3_tp4_chunk16k.yaml
```

Inspect `environment.json` before running benchmarks. Unsupported optional fields such as fan speed or clock-event reasons should be recorded as unavailable rather than treated as fatal.

## Dependencies

Approach A: Git pull plus locally available dependencies. Confirm CUDA-enabled PyTorch, FlashAttention, NVML bindings, Nsight Systems, and Nsight Compute are already installed.

Approach B: offline wheelhouse.

```powershell
powershell -ExecutionPolicy Bypass `
  -File scripts/lab/install_offline.ps1 `
  -Wheelhouse wheelhouse `
  -Requirements requirements/gpu.txt `
  -Venv .venv
```

Installation uses `pip --no-index` and must not contact public package indexes. FlashAttention may need a target-compatible wheel or a separately documented source build for the exact CUDA, compiler, PyTorch, driver, and SM120 environment.

## Smoke and calibration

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

powershell -ExecutionPolicy Bypass `
  -File scripts/lab/calibrate_power.ps1 `
  -GpuIndex 0 `
  -Stage 5 `
  -Replicas 1,2,4 `
  -WarmupSec 10 `
  -SteadySec 30 `
  -ResidencyThreshold 0.9
```

The representative smoke preserves the attention head geometry but deliberately defaults to shorter 1024/4096 sequences. Calibration runs stage 5 for each candidate, uses separate CUDA streams per replica, writes candidate subdirectories plus calibration reports, and fails clearly if no clean candidate reaches the residency threshold. Power loading must come from the attention workload. Do not add burn kernels, unrelated GEMMs, artificial spin kernels, or CPU busy loops.

## Formal experiment sequence

Use one exact Git commit and one validated backend for every baseline/capped comparison. FlashAttention is preferred. SDPA is for compatibility and debugging unless separately validated; its non-square causal path uses a lower-right mask required by chunked prefill.

1. Pull and record the exact commit, then run preflight.
2. Run the tiny FlashAttention smoke and the configurable representative smoke.
3. Capture the original power limit and establish the approved default/high-cap baseline limit.
4. Run stage 5 with the selected replica count and save a golden JSON.
5. Set 400 W, verify the enforced limit, and repeat the same run while loading the golden.
6. Calibrate replicas if the count is not already established.
7. Run the fixed-stage matrix and the temperature-gated stage-cycle transition test.
8. Run Nsight Systems and Nsight Compute separately as characterization runs.
9. Export the result ZIP and restore and verify the original power limit.

Baseline:

```powershell
python -m hy3_fa_powercap run `
  --config configs/hy3_tp4_chunk16k.yaml `
  --mode fixed `
  --stage 5 `
  --replicas 2 `
  --warmup-sec 60 `
  --steady-sec 180 `
  --save-golden results/golden/stage5_rep2.json
```

Matched 400 W comparison after setting and verifying that limit:

```powershell
python -m hy3_fa_powercap run `
  --config configs/hy3_tp4_chunk16k.yaml `
  --mode fixed `
  --stage 5 `
  --replicas 2 `
  --warmup-sec 60 `
  --steady-sec 180 `
  --load-golden results/golden/stage5_rep2.json
```

Temperature-normalized transition test:

```powershell
python -m hy3_fa_powercap run `
  --config configs/hy3_tp4_chunk16k.yaml `
  --mode stage-cycle `
  --stage-dwell-sec 20 `
  --cycles 10 `
  --temperature-policy temperature-gated `
  --temperature-gate-below-c 45 `
  --temperature-gate-timeout-sec 900
```

A golden metadata mismatch, unreadable temperature during a required gate, or gate timeout fails by default. Overrides are deliberately named and recorded. Do not overwrite baseline goldens without `--overwrite-golden`.
## First RTX 5090 lab run checklist

1. Pull the exact commit on the lab workstation and record its hash.
2. Run preflight and inspect `environment.json`.
3. Run the tiny FlashAttention smoke.
4. Run the representative smoke.
5. Capture the original limit, then set or confirm the approved default/high power limit.
6. Run the stage-5 baseline and save its golden JSON.
7. Set and verify the 400 W power limit.
8. Repeat the same stage and replica count while loading the baseline golden.
9. Run calibration if the replica count is still unknown.
10. Run the fixed-stage matrix only after smoke, golden comparison, and calibration are valid.
11. Run Nsight Systems and Nsight Compute separately from native timing.
12. Export the selected result directories.
13. Restore and verify the original power limit.
## Power limits

Preflight never modifies the power limit. Only `set_power_limit.ps1` and matrix runs with `-ManagePowerLimit` change it.

```powershell
powershell -ExecutionPolicy Bypass `
  -File scripts/lab/set_power_limit.ps1 `
  -GpuIndex 0 `
  -PowerLimitWatts 400
```

The script validates the requested value against the device-reported supported range and verifies the enforced value after modification.

Restore when finished:

```powershell
powershell -ExecutionPolicy Bypass `
  -File scripts/lab/restore_power_limit.ps1 `
  -GpuIndex 0
```

## Suggested matrix

Start with a short matrix if the environment is new:

```powershell
powershell -ExecutionPolicy Bypass `
  -File scripts/lab/run_matrix.ps1 `
  -GpuIndex 0 `
  -Stages 1,3,5 `
  -Repeats 1 `
  -Replicas 1 `
  -WarmupSec 5 `
  -SteadySec 10
```

For managed power-limit runs, supply explicit limits and `-ManagePowerLimit`. The matrix script captures the original enforced limit and attempts and verifies restoration in a `finally` block. Do not assume 500 W, 450 W, or 400 W is supported; each requested limit is checked by `set_power_limit.ps1`.

## Profiling

Nsight Systems:

```powershell
powershell -ExecutionPolicy Bypass `
  -File scripts/lab/profile_nsys.ps1 `
  -GpuIndex 0
```

Nsight Compute:

```powershell
powershell -ExecutionPolicy Bypass `
  -File scripts/lab/profile_ncu.ps1 `
  -GpuIndex 0 `
  -Stage 5 `
  -Replicas 1
```

Nsight Compute queries supported metrics first and records profiler command lines. Treat it as characterization, not native stability timing, because replay and instrumentation perturb timings. Nominal MAC utilization in ordinary reports is based on modeled Attention MACs and is not measured Tensor Core hardware utilization.

## Export

```powershell
powershell -ExecutionPolicy Bypass `
  -File scripts/lab/export_results.ps1
```

The export script creates a ZIP archive and SHA256 checksum for manual copying. It does not modify source code and does not invoke `git push`.

## Failure policy

Always treat CUDA errors, process crashes, NaN/Inf output, and output mismatches beyond tolerance as failures. Do not define universal pass/fail thresholds for latency jitter in this first version; compare capped runs to matching uncapped or higher-cap baselines with the same shape, backend, replica count, seed, and comparable thermal conditions.
