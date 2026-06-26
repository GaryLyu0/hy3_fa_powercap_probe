param(
  [string[]]$ResultDirs = @(),
  [string]$OutputDir = "exports"
)
$ErrorActionPreference = "Stop"
if ($ResultDirs.Count -eq 0) {
  $ResultDirs = Get-ChildItem -Path "results" -Directory | Sort-Object LastWriteTime -Descending | Select-Object -First 1 -ExpandProperty FullName
}
if ($ResultDirs.Count -eq 0) { throw "No result directories selected" }
New-Item -ItemType Directory -Force -Path $OutputDir | Out-Null
$stamp = Get-Date -Format "yyyyMMddTHHmmss"
$zip = Join-Path $OutputDir "hy3_fa_powercap_results_$stamp.zip"
$manifestPath = Join-Path $env:TEMP "hy3_fa_export_manifest_$stamp.json"
$manifest = [ordered]@{
  generated_utc = (Get-Date).ToUniversalTime().ToString("o")
  result_dirs = $ResultDirs
}
$manifest | ConvertTo-Json -Depth 4 | Set-Content -Path $manifestPath -Encoding UTF8
Compress-Archive -Path ($ResultDirs + $manifestPath) -DestinationPath $zip -Force
$hash = (Get-FileHash -Algorithm SHA256 -LiteralPath $zip).Hash.ToLowerInvariant()
"$hash  $(Split-Path -Leaf $zip)" | Set-Content -Path "$zip.sha256" -Encoding ASCII
Write-Host "Archive: $zip"
Write-Host "SHA256: $zip.sha256"
