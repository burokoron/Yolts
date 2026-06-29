param(
  [switch]$CpuOnly
)

$ErrorActionPreference = "Stop"

$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$env:UV_CACHE_DIR = Join-Path $repoRoot ".uv-cache"
$tmpRoot = Join-Path $repoRoot ".tmp"
$pytestBaseTemp = Join-Path $tmpRoot ("pytest-cpu-" + [guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Force -Path $tmpRoot | Out-Null
$env:TMP = $tmpRoot
$env:TEMP = $tmpRoot
# Windows sandbox で hardlink/symlink の権限問題を避けるため copy にする。
$env:UV_LINK_MODE = "copy"

. "$PSScriptRoot\_lib.ps1"

if ($CpuOnly) {
  $pythonExtra = "cpu"
} else {
  $pythonExtra = "cuda"
}

Invoke-Checked { uv run --extra $pythonExtra ruff format --check python tests/python }
Invoke-Checked { uv run --extra $pythonExtra ruff check python tests/python }
Invoke-Checked { uv run --extra $pythonExtra ty check python tests/python }
$previousCondaPrefix = $env:CONDA_PREFIX
try {
  Remove-Item Env:\CONDA_PREFIX -ErrorAction SilentlyContinue
  Invoke-Checked { uv run --extra $pythonExtra maturin develop }
} finally {
  if ($null -ne $previousCondaPrefix) {
    $env:CONDA_PREFIX = $previousCondaPrefix
  }
}
Invoke-Checked { uv run --extra $pythonExtra pytest -m "not cuda" --basetemp $pytestBaseTemp }

if (-not $CpuOnly) {
  Invoke-Checked { & "$PSScriptRoot\check_python_gpu.ps1" }
}
