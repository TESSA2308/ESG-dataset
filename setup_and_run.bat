@echo off
setlocal
cd /d "%~dp0"

echo ============================================================
echo   BUSI1783 - FTSE 100 ESG & CFP Research Workbench Setup
echo ============================================================
echo.

REM 1. Locate Python
set "PY_CMD="
where python >nul 2>nul
if %errorlevel%==0 (
    set "PY_CMD=python"
) else (
    where py >nul 2>nul
    if %errorlevel%==0 (
        set "PY_CMD=py -3"
    )
)

if "%PY_CMD%"=="" (
    echo [ERROR] Python 3 was not found on this computer.
    echo Please install Python 3.11 or newer from https://www.python.org/downloads/
    echo IMPORTANT: Check the box "Add Python to PATH" during installation.
    pause
    exit /b 1
)

echo [1/4] Using Python: %PY_CMD%

REM 2. Create virtual environment if missing
if not exist ".venv\Scripts\python.exe" (
    echo [2/4] Creating virtual environment in .venv ...
    %PY_CMD% -m venv .venv
    if errorlevel 1 (
        echo [ERROR] Failed to create .venv virtual environment.
        pause
        exit /b 1
    )
) else (
    echo [2/4] Virtual environment .venv already exists.
)

set "VENV_PY=.venv\Scripts\python.exe"

REM 3. Install dependencies
echo [3/4] Installing / verifying required Python packages...
"%VENV_PY%" -m pip install --upgrade pip --quiet
"%VENV_PY%" -m pip install -r requirements.txt
if errorlevel 1 (
    echo [ERROR] Package installation failed. Check your internet connection and retry.
    pause
    exit /b 1
)

REM 4. Run full econometric pipeline + build dashboard
echo [4/4] Running full ESG-CFP pipeline on data\raw\FTSE100 DATA CLEANING.xlsx ...
"%VENV_PY%" -m src.run_all
if errorlevel 1 (
    echo [ERROR] Pipeline execution failed. See message above.
    pause
    exit /b 1
)

echo.
echo ============================================================
echo   All done! Opening your results dashboard in the browser...
echo   Keep this window open while browsing http://127.0.0.1:8501
echo   Press Ctrl+C in this window whenever you want to stop it.
echo ============================================================
echo.
start "" http://127.0.0.1:8501
"%VENV_PY%" -m src.dashboard
pause
