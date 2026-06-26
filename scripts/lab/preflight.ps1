param(
  [int]$GpuIndex = 0,
  [string]$Output = "environment.json"
)
$ErrorActionPreference = "Stop"
$Root = Resolve-Path (Join-Path $PSScriptRoot "..\..")
. (Join-Path $Root "scripts\common\resolve_python.ps1")
$Python = Resolve-RepoPython
$env:PYTHONDONTWRITEBYTECODE = "1"
& $Python -m hy3_fa_powercap preflight --gpu $GpuIndex --output $Output
