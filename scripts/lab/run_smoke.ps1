param(
  [string]$Config = "configs/hy3_tp4_chunk16k.yaml",
  [int]$GpuIndex = 0,
  [ValidateSet("tiny", "representative")]
  [string]$Level = "tiny",
  [int]$QueryLength = 1024,
  [int]$KvLength = 4096,
  [switch]$AllowBackendFallback
)
$ErrorActionPreference = "Stop"
$Root = Resolve-Path (Join-Path $PSScriptRoot "..\..")
. (Join-Path $Root "scripts\common\resolve_python.ps1")
$Python = Resolve-RepoPython
$env:PYTHONDONTWRITEBYTECODE = "1"

$arguments = @(
  "-m", "hy3_fa_powercap", "smoke",
  "--config", $Config,
  "--gpu", $GpuIndex,
  "--level", $Level,
  "--query-length", $QueryLength,
  "--kv-length", $KvLength
)
if ($AllowBackendFallback) { $arguments += "--allow-backend-fallback" }

Write-Host "Running $Level backend smoke test on GPU $GpuIndex"
& $Python @arguments
if ($LASTEXITCODE -ne 0) { throw "Smoke test failed with exit code $LASTEXITCODE" }
