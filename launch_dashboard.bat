@echo off
cd /d "%~dp0"
echo Starting BUSI1783 FTSE 100 ESG-CFP Research Workbench...
start "" http://127.0.0.1:8501
python -m src.dashboard
pause
