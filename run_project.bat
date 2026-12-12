@echo off
cd /d "%~dp0"
echo Running full FTSE 100 ESG-CFP pipeline...
python -m src.run_all
if errorlevel 1 (
    echo Pipeline failed!
    pause
    exit /b 1
)
echo Done! Opening outputs\dashboard.html...
start "" "%~dp0outputs\dashboard.html"
pause
