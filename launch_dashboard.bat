@echo off
setlocal
cd /d "%~dp0"

set "PY_EXE=python"
if exist ".venv\Scripts\python.exe" set "PY_EXE=.venv\Scripts\python.exe"

echo Starting BUSI1783 FTSE 100 ESG-CFP Research Workbench...
start "" http://127.0.0.1:8501
"%PY_EXE%" -m src.dashboard
pause
