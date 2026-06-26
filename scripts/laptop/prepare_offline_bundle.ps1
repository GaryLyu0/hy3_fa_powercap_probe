param(
  [string]$PythonVersion = "3.10",
  [string]$Platform = "win_amd64",
  [string]$Requirements = "requirements/base.txt",
  [string]$Wheelhouse = "wheelhouse"
)
$ErrorActionPreference = "Stop"
$Root = Resolve-Path (Join-Path $PSScriptRoot "..\..")
. (Join-Path $Root "scripts\common\resolve_python.ps1")
$Python = Resolve-RepoPython
Push-Location $Root
try {
  New-Item -ItemType Directory -Force -Path $Wheelhouse | Out-Null
  Write-Warning "GPU-specific packages such as CUDA PyTorch and FlashAttention may need to be prepared on a compatible target-like machine. FlashAttention SM120 wheel availability is not guaranteed."
  & $Python -m pip download --requirement $Requirements --dest $Wheelhouse --python-version $PythonVersion --platform $Platform --only-binary=:all:
  $files = Get-ChildItem -Path $Wheelhouse -File | Sort-Object Name
  $entries = foreach ($file in $files) {
    [ordered]@{
      file = $file.Name
      sha256 = (Get-FileHash -Algorithm SHA256 -LiteralPath $file.FullName).Hash.ToLowerInvariant()
      bytes = $file.Length
    }
  }
  $manifest = [ordered]@{
    generated_utc = (Get-Date).ToUniversalTime().ToString("o")
    python_version = $PythonVersion
    platform = $Platform
    requirements = $Requirements
    files = $entries
    warning = "GPU wheels must match the lab driver, CUDA, PyTorch and FlashAttention environment."
  }
  $manifest | ConvertTo-Json -Depth 6 | Set-Content -Path (Join-Path $Wheelhouse "offline_manifest.json") -Encoding UTF8
  Write-Host "Offline bundle manifest written to $Wheelhouse\offline_manifest.json"
} finally {
  Pop-Location
}
