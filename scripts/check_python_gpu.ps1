$ErrorActionPreference = "Stop"

$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$env:UV_CACHE_DIR = Join-Path $repoRoot ".uv-cache"
$tmpRoot = Join-Path $repoRoot ".tmp"
$pytestBaseTemp = Join-Path $tmpRoot ("pytest-gpu-" + [guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Force -Path $tmpRoot | Out-Null
$env:TMP = $tmpRoot
$env:TEMP = $tmpRoot
# Windows sandbox で hardlink/symlink の権限問題を避けるため copy にする。
$env:UV_LINK_MODE = "copy"

. "$PSScriptRoot\_lib.ps1"

Invoke-Checked { uv run --extra cuda python "$PSScriptRoot\_probe_cuda.py" }
Invoke-Checked { uv run --extra cuda pytest -m cuda --basetemp $pytestBaseTemp }
