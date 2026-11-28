@echo off
setlocal EnableExtensions
chcp 65001 >nul
title Music Transcriber - One Click Launcher

set "PROJECT_DIR=D:\SOF\TranscribMmusic"
cd /d "%PROJECT_DIR%" 2>nul
if errorlevel 1 (
  echo [ERROR] Project folder not found: %PROJECT_DIR%
  echo Please check that the project is located at the exact path above.
  pause
  exit /b 1
)

set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
if not defined HF_ENDPOINT set "HF_ENDPOINT=https://hf-mirror.com"
if exist "%LOCALAPPDATA%\Microsoft\WinGet\Links" (
  set "PATH=%LOCALAPPDATA%\Microsoft\WinGet\Links;%PATH%"
)

set "VENV_PY=%PROJECT_DIR%\.venv\Scripts\python.exe"

if not exist "%VENV_PY%" (
  echo [INFO] Existing virtual environment not found. Creating it once...
  where python >nul 2>nul
  if errorlevel 1 (
    echo [ERROR] Python was not found. Install Python 3.11 or 3.12 first.
    pause
    exit /b 1
  )
  python -m venv "%PROJECT_DIR%\.venv"
  if errorlevel 1 goto :failed
)

"%VENV_PY%" -c "import streamlit" >nul 2>nul
if errorlevel 1 (
  echo [INFO] Streamlit is missing in the existing environment. Installing UI requirements...
  "%VENV_PY%" -m pip install -r "%PROJECT_DIR%\requirements.txt"
  if errorlevel 1 goto :failed
)

where uvx >nul 2>nul
if errorlevel 1 (
  if exist "%LOCALAPPDATA%\Microsoft\WinGet\Links\uvx.exe" (
    set "PATH=%LOCALAPPDATA%\Microsoft\WinGet\Links;%PATH%"
  ) else (
    echo [ERROR] uvx was not found. Install uv with:
    echo winget install --id=astral-sh.uv -e
    pause
    exit /b 1
  )
)

echo.
echo [OK] Reusing existing Python environment:
echo %VENV_PY%
echo [OK] Starting Streamlit...
echo.
"%VENV_PY%" -m streamlit run "%PROJECT_DIR%\app.py"
if errorlevel 1 goto :failed
exit /b 0

:failed
echo.
echo [ERROR] Startup failed. See the message above.
pause
exit /b 1
