param(
  [string]$Config = "configs/hy3_tp4_chunk16k.yaml",
  [int]$GpuIndex = 0,
  [string]$OutputDir = "results\profiles"
)
$ErrorActionPreference = "Stop"
$Root = Resolve-Path (Join-Path $PSScriptRoot "..\..")
. (Join-Path $Root "scripts\common\resolve_python.ps1")
$Python = Resolve-RepoPython
$env:PYTHONDONTWRITEBYTECODE = "1"
if (-not (Get-Command nsys -ErrorAction SilentlyContinue)) { throw "nsys not found on PATH" }
New-Item -ItemType Directory -Force -Path $OutputDir | Out-Null
$stamp = Get-Date -Format "yyyyMMddTHHmmss"
$out = Join-Path $OutputDir "nsys_stage_cycle_$stamp"
$cmd = @("profile", "--trace=cuda,nvtx", "--sample=none", "--output=$out", $Python, "-m", "hy3_fa_powercap", "run", "--config", $Config, "--mode", "stage-cycle", "--stage-dwell-sec", "2", "--cycles", "1", "--warmup-sec", "2", "--steady-sec", "10", "--gpu", "$GpuIndex")
("nsys " + ($cmd -join " ")) | Set-Content -Path "$out.command.txt" -Encoding UTF8
& nsys @cmd
