@echo off
setlocal
cd /d "%~dp0"

set "PY_EXE=python"
if exist ".venv\Scripts\python.exe" set "PY_EXE=.venv\Scripts\python.exe"

echo Running full FTSE 100 ESG-CFP pipeline...
"%PY_EXE%" -m src.run_all
if errorlevel 1 (
    echo Pipeline failed!
    pause
    exit /b 1
)
echo Done! Opening outputs\dashboard.html...
start "" "%~dp0outputs\dashboard.html"
pause
