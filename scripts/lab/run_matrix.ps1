param(
  [string]$Config = "configs/hy3_tp4_chunk16k.yaml",
  [int]$GpuIndex = 0,
  [double[]]$PowerLimitsWatts = @(),
  [int[]]$Stages = @(1, 3, 5),
  [int]$Repeats = 3,
  [int]$Replicas = 1,
  [double]$WarmupSec = 60,
  [double]$SteadySec = 180,
  [switch]$ManagePowerLimit
)
$ErrorActionPreference = "Stop"
$Root = Resolve-Path (Join-Path $PSScriptRoot "..\..")
. (Join-Path $Root "scripts\common\resolve_python.ps1")
$Python = Resolve-RepoPython
$env:PYTHONDONTWRITEBYTECODE = "1"
if ($ManagePowerLimit -and $PowerLimitsWatts.Count -eq 0) { throw "-ManagePowerLimit requires explicit -PowerLimitsWatts values" }
foreach ($limit in $PowerLimitsWatts) {
  if ($ManagePowerLimit) { & (Join-Path $PSScriptRoot "set_power_limit.ps1") -GpuIndex $GpuIndex -PowerLimitWatts $limit }
  foreach ($stage in $Stages) {
    for ($repeat = 1; $repeat -le $Repeats; $repeat++) {
      Write-Host "Running limit=$limit stage=$stage repeat=$repeat replicas=$Replicas"
      & $Python -m hy3_fa_powercap run --config $Config --mode fixed --stage $stage --replicas $Replicas --warmup-sec $WarmupSec --steady-sec $SteadySec --gpu $GpuIndex
    }
  }
}
if ($PowerLimitsWatts.Count -eq 0) {
  foreach ($stage in $Stages) {
    for ($repeat = 1; $repeat -le $Repeats; $repeat++) {
      & $Python -m hy3_fa_powercap run --config $Config --mode fixed --stage $stage --replicas $Replicas --warmup-sec $WarmupSec --steady-sec $SteadySec --gpu $GpuIndex
    }
  }
}
