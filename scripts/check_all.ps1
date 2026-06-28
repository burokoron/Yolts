$ErrorActionPreference = "Stop"

. "$PSScriptRoot\_lib.ps1"

Invoke-Checked { & "$PSScriptRoot\check_rust.ps1" }
Invoke-Checked { & "$PSScriptRoot\check_python.ps1" }
