@echo off
setlocal EnableExtensions
chcp 65001 >nul
title Music Transcriber v2.0-alpha - One Click Launcher

set "PROJECT_DIR=D:\SOF\TranscribMmusic"
cd /d "%PROJECT_DIR%" 2>nul
if errorlevel 1 (
  echo [ERROR] Project folder not found: %PROJECT_DIR%
  pause
  exit /b 1
)

set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
if not defined HF_ENDPOINT set "HF_ENDPOINT=https://hf-mirror.com"
if exist "%LOCALAPPDATA%\Microsoft\WinGet\Links" set "PATH=%LOCALAPPDATA%\Microsoft\WinGet\Links;%PATH%"

rem Reuse the user's configured interpreter first, then known existing environments.
set "VENV_PY="
if defined TRANSCRIBER_PYTHON if exist "%TRANSCRIBER_PY%" set "VENV_PY=%TRANSCRIBER_PY%"
if not defined VENV_PY if exist "%PROJECT_DIR%\.venv\Scripts\python.exe" set "VENV_PY=%PROJECT_DIR%\.venv\Scripts\python.exe"
rem The previous run log showed this existing PyCharm environment path; reuse it when present.
if not defined VENV_PY if exist "C:\SOF\Program\Environment\Scripts\python.exe" set "VENV_PY=C:\SOF\Program\Environment\Scripts\python.exe"
if not defined VENV_PY if exist "C:\SOF\Program\Environment\python.exe" set "VENV_PY=C:\SOF\Program\Environment\python.exe"
if not defined VENV_PY (
  echo [INFO] No existing configured environment found. Creating .venv once under the project folder...
  where python >nul 2>nul
  if errorlevel 1 (
    echo [ERROR] Python was not found. Install Python 3.11 or 3.12 first.
    pause
    exit /b 1
  )
  python -m venv "%PROJECT_DIR%\.venv"
  if errorlevel 1 goto :failed
  set "VENV_PY=%PROJECT_DIR%\.venv\Scripts\python.exe"
)

"%VENV_PY%" -c "import streamlit" >nul 2>nul
if errorlevel 1 (
  echo [INFO] Installing Streamlit into the existing .venv...
  "%VENV_PY%" -m pip install "streamlit>=1.39,<2"
  if errorlevel 1 goto :failed
)

"%VENV_PY%" -c "import pretty_midi, numpy, librosa" >nul 2>nul
if errorlevel 1 (
  if exist "%PROJECT_DIR%\requirements_v1_2_additions.txt" (
    echo [INFO] Installing v1.2 analysis dependencies into the existing .venv...
    "%VENV_PY%" -m pip install -r "%PROJECT_DIR%\requirements_v1_2_additions.txt"
  ) else (
    "%VENV_PY%" -m pip install "pretty_midi>=0.2.10" "numpy>=1.26" "librosa>=0.10.2"
  )
  if errorlevel 1 goto :failed
)

"%VENV_PY%" -c "import scipy, soundfile, onnxruntime, mido, psutil, pandas" >nul 2>nul
if errorlevel 1 (
  echo [INFO] Installing independent transcription engine dependencies...
  "%VENV_PY%" -m pip install -r "%PROJECT_DIR%\requirements_transcription.txt"
  if errorlevel 1 goto :failed
)

where uvx >nul 2>nul
if errorlevel 1 (
  if exist "%LOCALAPPDATA%\Microsoft\WinGet\Links\uvx.exe" (
    set "PATH=%LOCALAPPDATA%\Microsoft\WinGet\Links;%PATH%"
  ) else (
    echo [WARN] uvx was not found. The new independent engine still works;
    echo [WARN] the legacy MuScriptor tab needs uv installed:
    echo winget install --id=astral-sh.uv -e
  )
)

echo.
echo [OK] Reusing Python environment: %VENV_PY%
echo [OK] Project folder: %PROJECT_DIR%
echo [OK] Starting Music Transcriber with the independent multi-voice engine...
echo.
"%VENV_PY%" -m streamlit run "%PROJECT_DIR%\app.py"
if errorlevel 1 goto :failed
exit /b 0

:failed
echo.
echo [ERROR] Startup or dependency installation failed. See the message above.
pause
exit /b 1
