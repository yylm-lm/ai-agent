@echo off
REM Agent Desk - double-click launcher for Windows.
REM Creates the venv on first run, installs deps, then starts the local server.

setlocal
cd /d "%~dp0"

set "PY=%CD%\venv\Scripts\python.exe"

if not exist "%PY%" (
  echo [setup] creating virtual environment...
  where py >nul 2>nul
  if errorlevel 1 (
    python -m venv venv
  ) else (
    py -3 -m venv venv
  )
  if not exist "%PY%" (
    echo [error] could not create venv. Install Python 3.11+ first.
    pause
    exit /b 1
  )
)

"%PY%" -c "import fastapi, uvicorn" >nul 2>nul
if errorlevel 1 (
  echo [setup] installing dependencies from requirements.txt...
  "%PY%" -m pip install --disable-pip-version-check -r requirements.txt
  if errorlevel 1 (
    echo [error] dependency install failed.
    pause
    exit /b 1
  )
)

echo [start] Agent Desk  http://127.0.0.1:8765
"%PY%" src\server.py %*

REM Keep the window open when the server stops, so errors stay readable.
pause
