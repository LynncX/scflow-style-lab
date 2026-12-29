@echo off
setlocal
cd /d "%~dp0"
where python.exe >nul 2>nul
if errorlevel 1 (
  echo Python 3.10+ is required. Install Python and enable Add to PATH.
  pause
  exit /b 1
)
python -I -B -X utf8 serve.py --open
if errorlevel 1 pause
