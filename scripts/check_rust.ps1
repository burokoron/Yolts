$ErrorActionPreference = "Stop"

$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$env:UV_CACHE_DIR = Join-Path $repoRoot ".uv-cache"
$env:UV_LINK_MODE = "copy"
$pythonPath = & uv python find 3.11 --directory $repoRoot
if ($LASTEXITCODE -ne 0) {
  throw "uv python find 3.11 failed with exit code $LASTEXITCODE"
}
$env:PYO3_PYTHON = ($pythonPath | Select-Object -First 1).Trim()
if (-not $env:PYO3_PYTHON) {
  throw "uv python find 3.11 returned an empty path"
}

. "$PSScriptRoot\_lib.ps1"

Invoke-Checked { cargo fmt --all --check }
Invoke-Checked { cargo clippy --workspace --all-targets -- -D warnings }
Invoke-Checked { cargo test --workspace }
