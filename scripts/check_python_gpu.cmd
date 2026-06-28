@echo off
setlocal
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0check_python_gpu.ps1"

