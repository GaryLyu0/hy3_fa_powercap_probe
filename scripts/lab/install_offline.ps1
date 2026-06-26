param(
  [string]$Wheelhouse = "wheelhouse",
  [string]$Requirements = "requirements/gpu.txt",
  [string]$Venv = ".venv"
)
$ErrorActionPreference = "Stop"
$Root = Resolve-Path (Join-Path $PSScriptRoot "..\..")
. (Join-Path $Root "scripts\common\resolve_python.ps1")
$BasePython = Resolve-RepoPython
if (-not (Test-Path $Wheelhouse)) { throw "Wheelhouse not found: $Wheelhouse" }
if (-not (Test-Path $Venv)) { & $BasePython -m venv $Venv }
$Python = Join-Path $Venv "Scripts\python.exe"
& $Python -m pip install --no-index --find-links $Wheelhouse --requirement $Requirements
$required = @("torch", "pynvml", "flash-attn")
$missing = @()
foreach ($package in $required) {
  & $Python -m pip show $package
  if ($LASTEXITCODE -ne 0) { $missing += $package }
}
if ($missing.Count -gt 0) {
  throw "Missing GPU packages from offline wheelhouse: $($missing -join ', '). Prepare target-compatible wheels before benchmark execution."
}
