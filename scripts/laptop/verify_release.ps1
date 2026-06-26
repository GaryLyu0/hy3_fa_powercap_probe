param(
  [string]$Config = "configs/hy3_tp4_chunk16k.yaml",
  [string]$ManifestPath = "release_manifest.json"
)
$ErrorActionPreference = "Stop"
$Root = Resolve-Path (Join-Path $PSScriptRoot "..\..")
. (Join-Path $Root "scripts\common\resolve_python.ps1")
$Python = Resolve-RepoPython
$env:PYTHONDONTWRITEBYTECODE = "1"
Push-Location $Root
try {
  $required = @(
    "pyproject.toml", "README.md", "README_LAB.md", $Config,
    "src/hy3_fa_powercap/cli.py", "src/hy3_fa_powercap/config.py",
    "scripts/lab/preflight.ps1", "scripts/lab/set_power_limit.ps1"
  )
  foreach ($item in $required) {
    if (-not (Test-Path $item)) { throw "Required file is missing: $item" }
  }

  & $Python -m hy3_fa_powercap validate-config --config $Config
  & $Python -m pytest

  $insideGit = $false
  if (Get-Command git -ErrorAction SilentlyContinue) {
    $oldPreference = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    git rev-parse --is-inside-work-tree *> $null
    $insideGit = ($LASTEXITCODE -eq 0)
    $ErrorActionPreference = $oldPreference
  }

  $trackedGenerated = @()
  if ($insideGit) {
    $trackedGenerated = git ls-files results wheelhouse | Where-Object { $_ -notmatch '\.gitkeep$' }
    if ($trackedGenerated) { throw "Generated result or wheelhouse files are tracked: $($trackedGenerated -join ', ')" }
  }

  $commit = $null
  $dirty = $null
  if ($insideGit) {
    $commit = (git rev-parse HEAD 2>$null)
    $dirty = [bool](git status --short 2>$null)
  }

  $manifest = [ordered]@{
    generated_utc = (Get-Date).ToUniversalTime().ToString("o")
    git_commit = $commit
    git_dirty = $dirty
    config = $Config
    python = (& $Python --version)
    required_files = $required
  }
  $manifest | ConvertTo-Json -Depth 5 | Set-Content -Path $ManifestPath -Encoding UTF8
  Write-Host "Release verification passed. Manifest: $ManifestPath"
} finally {
  Pop-Location
}
