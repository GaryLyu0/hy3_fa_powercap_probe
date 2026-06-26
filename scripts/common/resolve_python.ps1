function Resolve-RepoPython {
  if ($env:PYTHON -and (Test-Path $env:PYTHON)) {
    return (Resolve-Path $env:PYTHON).Path
  }
  $candidates = @()
  $cmd = Get-Command python -ErrorAction SilentlyContinue
  if ($cmd) { $candidates += $cmd.Source }
  $where = where.exe python 2>$null
  if ($LASTEXITCODE -eq 0) { $candidates += $where }
  $candidates += @(
    "$env:USERPROFILE\anaconda3\python.exe",
    "$env:USERPROFILE\miniconda3\python.exe"
  )
  foreach ($candidate in ($candidates | Where-Object { $_ } | Select-Object -Unique)) {
    if ((Test-Path $candidate) -and ($candidate -notmatch '\\WindowsApps\\python\.exe$')) {
      return (Resolve-Path $candidate).Path
    }
  }
  throw "Could not find a usable Python executable. Set `$env:PYTHON to the full python.exe path."
}
