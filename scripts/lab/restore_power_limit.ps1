param(
  [Parameter(Mandatory=$true)][int]$GpuIndex,
  [double]$PowerLimitWatts
)
$ErrorActionPreference = "Stop"
if (-not (Get-Command nvidia-smi -ErrorAction SilentlyContinue)) { throw "nvidia-smi not found on PATH" }
if (-not $PSBoundParameters.ContainsKey("PowerLimitWatts")) {
  $PowerLimitWatts = [double]((nvidia-smi -i $GpuIndex --query-gpu=power.default_limit --format=csv,noheader,nounits).Trim())
}
Write-Host "Restoring GPU $GpuIndex power limit to $PowerLimitWatts W"
nvidia-smi -i $GpuIndex -pl $PowerLimitWatts | Write-Host
$new = [double]((nvidia-smi -i $GpuIndex --query-gpu=power.limit --format=csv,noheader,nounits).Trim())
if ([math]::Abs($new - $PowerLimitWatts) -gt 1.0) {
  Write-Warning "Power-limit restoration failed. Current value: $new W"
  exit 1
}
Write-Host "Restored power limit: $new W"
