@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Project .venv not found. Run install.ps1 first.
  pause
  exit /b 1
)
".venv\Scripts\python.exe" -m pip install -r requirements.txt
".venv\Scripts\python.exe" -m streamlit run app.py
pause
