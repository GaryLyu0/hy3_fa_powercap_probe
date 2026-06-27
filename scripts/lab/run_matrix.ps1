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

if ($ManagePowerLimit -and $PowerLimitsWatts.Count -eq 0) {
  throw "-ManagePowerLimit requires explicit -PowerLimitsWatts values"
}
if (-not $ManagePowerLimit -and $PowerLimitsWatts.Count -gt 0) {
  Write-Warning "Power limits were supplied without -ManagePowerLimit; no limit will be changed."
}

[double]$originalPowerLimit = 0.0
$restoreRequired = $false
try {
  if ($ManagePowerLimit) {
    $rawLimit = & nvidia-smi --query-gpu=power.limit --format=csv,noheader,nounits -i $GpuIndex
    if ($LASTEXITCODE -ne 0 -or -not [double]::TryParse(($rawLimit | Select-Object -First 1).Trim(), [ref]$originalPowerLimit)) {
      throw "Could not capture the original enforced power limit for GPU $GpuIndex"
    }
    $restoreRequired = $true
    Write-Host "Captured original GPU $GpuIndex power limit: $originalPowerLimit W"
  }

  $limitsToRun = if ($ManagePowerLimit) { $PowerLimitsWatts } else { @($null) }
  foreach ($limit in $limitsToRun) {
    if ($ManagePowerLimit) {
      & (Join-Path $PSScriptRoot "set_power_limit.ps1") -GpuIndex $GpuIndex -PowerLimitWatts $limit
    }
    foreach ($stage in $Stages) {
      for ($repeat = 1; $repeat -le $Repeats; $repeat++) {
        $limitLabel = if ($null -eq $limit) { "current" } else { "$limit" }
        Write-Host "Running limit=$limitLabel stage=$stage repeat=$repeat replicas=$Replicas"
        & $Python -m hy3_fa_powercap run --config $Config --mode fixed --stage $stage --replicas $Replicas --warmup-sec $WarmupSec --steady-sec $SteadySec --gpu $GpuIndex
        if ($LASTEXITCODE -ne 0) { throw "Benchmark failed with exit code $LASTEXITCODE" }
      }
    }
  }
}
finally {
  if ($restoreRequired) {
    try {
      & (Join-Path $PSScriptRoot "set_power_limit.ps1") -GpuIndex $GpuIndex -PowerLimitWatts $originalPowerLimit
      $restoredRaw = & nvidia-smi --query-gpu=power.limit --format=csv,noheader,nounits -i $GpuIndex
      $restored = 0.0
      $parsed = [double]::TryParse(($restoredRaw | Select-Object -First 1).Trim(), [ref]$restored)
      if ($LASTEXITCODE -ne 0 -or -not $parsed -or [math]::Abs($restored - $originalPowerLimit) -gt 0.5) {
        Write-Warning "POWER LIMIT RESTORATION COULD NOT BE VERIFIED. Expected $originalPowerLimit W; observed '$restoredRaw'."
      }
      else {
        Write-Host "Verified restored GPU $GpuIndex power limit: $restored W"
      }
    }
    catch {
      Write-Warning "POWER LIMIT RESTORATION FAILED for GPU $GpuIndex. Restore $originalPowerLimit W manually. $($_.Exception.Message)"
    }
  }
}
