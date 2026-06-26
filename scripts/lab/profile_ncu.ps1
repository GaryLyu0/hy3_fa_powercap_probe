param(
  [string]$Config = "configs/hy3_tp4_chunk16k.yaml",
  [int]$GpuIndex = 0,
  [int]$Stage = 5,
  [int]$Replicas = 1,
  [string]$OutputDir = "results\profiles"
)
$ErrorActionPreference = "Stop"
$Root = Resolve-Path (Join-Path $PSScriptRoot "..\..")
. (Join-Path $Root "scripts\common\resolve_python.ps1")
$Python = Resolve-RepoPython
$env:PYTHONDONTWRITEBYTECODE = "1"
if (-not (Get-Command ncu -ErrorAction SilentlyContinue)) { throw "ncu not found on PATH" }
New-Item -ItemType Directory -Force -Path $OutputDir | Out-Null
$stamp = Get-Date -Format "yyyyMMddTHHmmss"
$queryPath = Join-Path $OutputDir "ncu_metrics_$stamp.txt"
ncu --query-metrics | Set-Content -Path $queryPath -Encoding UTF8
$out = Join-Path $OutputDir "ncu_stage${Stage}_$stamp"
$cmd = @("--target-processes", "all", "--launch-count", "5", "--set", "full", "--section", "SpeedOfLight", "--section", "ComputeWorkloadAnalysis", "--section", "MemoryWorkloadAnalysis", "--section", "LaunchStats", "--section", "Occupancy", "--export", $out, "--force-overwrite", $Python, "-m", "hy3_fa_powercap", "run", "--config", $Config, "--mode", "fixed", "--stage", "$Stage", "--replicas", "$Replicas", "--warmup-sec", "1", "--steady-sec", "5", "--gpu", "$GpuIndex")
("ncu " + ($cmd -join " ")) | Set-Content -Path "$out.command.txt" -Encoding UTF8
& ncu @cmd
