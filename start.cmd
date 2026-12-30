@echo off
setlocal
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" -m wotatrace studio %*
) else (
    py -3.11 -m wotatrace studio %*
)
if errorlevel 1 (
    echo See README.md for installation instructions.
    pause
)
