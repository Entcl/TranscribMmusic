@echo off
setlocal
cd /d "%~dp0"

REM Help Windows find uv/uvx installed by winget.
if exist "%LOCALAPPDATA%\Microsoft\WinGet\Links" (
  set "PATH=%LOCALAPPDATA%\Microsoft\WinGet\Links;%PATH%"
)

REM Default to the Hugging Face mirror for networks where huggingface.co is unreachable.
REM Existing user-defined HF_ENDPOINT is preserved.
if not defined HF_ENDPOINT set "HF_ENDPOINT=https://hf-mirror.com"

if not exist ".venv\Scripts\python.exe" (
  echo Missing project virtual environment. Run install.ps1 first.
  pause
  exit /b 1
)

".venv\Scripts\python.exe" -m streamlit run app.py
pause
endlocal
