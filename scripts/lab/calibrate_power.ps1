param(
  [string]$Config = "configs/hy3_tp4_chunk16k.yaml",
  [int]$GpuIndex = 0,
  [int]$Stage = 5,
  [int[]]$Replicas = @(1, 2, 4),
  [double]$WarmupSec = 10,
  [double]$SteadySec = 30,
  [double]$ResidencyThreshold = 0.9,
  [switch]$AllowBackendFallback
)
$ErrorActionPreference = "Stop"
$Root = Resolve-Path (Join-Path $PSScriptRoot "..\..")
. (Join-Path $Root "scripts\common\resolve_python.ps1")
$Python = Resolve-RepoPython
$env:PYTHONDONTWRITEBYTECODE = "1"
$arguments = @(
  "-m", "hy3_fa_powercap", "calibrate",
  "--config", $Config,
  "--gpu", $GpuIndex,
  "--stage", $Stage,
  "--replicas"
) + $Replicas + @(
  "--warmup-sec", $WarmupSec,
  "--steady-sec", $SteadySec,
  "--residency-threshold", $ResidencyThreshold
)
if ($AllowBackendFallback) { $arguments += "--allow-backend-fallback" }
& $Python @arguments
if ($LASTEXITCODE -ne 0) {
  throw "Calibration did not select a power-cap-saturating replica count (exit code $LASTEXITCODE). Review calibration_report.md."
}
