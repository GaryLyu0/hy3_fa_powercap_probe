param(
  [Parameter(Mandatory=$true)][int]$GpuIndex,
  [Parameter(Mandatory=$true)][double]$PowerLimitWatts
)
$ErrorActionPreference = "Stop"
if (-not (Get-Command nvidia-smi -ErrorAction SilentlyContinue)) { throw "nvidia-smi not found on PATH" }
$fields = (nvidia-smi -i $GpuIndex --query-gpu=power.min_limit,power.max_limit,power.limit --format=csv,noheader,nounits) -split ',' | ForEach-Object { [double]($_.Trim()) }
$min = $fields[0]; $max = $fields[1]; $old = $fields[2]
Write-Host "Old power limit: $old W"
Write-Host "Requested power limit: $PowerLimitWatts W"
if ($PowerLimitWatts -lt $min -or $PowerLimitWatts -gt $max) { throw "Requested limit is outside supported range $min W to $max W" }
nvidia-smi -i $GpuIndex -pl $PowerLimitWatts | Write-Host
$new = [double]((nvidia-smi -i $GpuIndex --query-gpu=power.limit --format=csv,noheader,nounits).Trim())
Write-Host "Enforced power limit: $new W"
if ([math]::Abs($new - $PowerLimitWatts) -gt 1.0) { throw "Power-limit verification failed" }
