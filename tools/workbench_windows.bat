@echo off
REM Draw-to-Understand workbench on Windows: double-click from the repo root (or from tools\).
REM First run creates .venv and installs CPU packages (a few minutes); later runs start in seconds.
cd /d "%~dp0"
if exist "..\d2u" cd ..
where py >nul 2>nul && (set PY=py -3) || (set PY=python)
if not exist ".venv\Scripts\python.exe" (
  echo Creating .venv ...
  %PY% -m venv .venv || (echo Python 3.10+ is needed: https://www.python.org/downloads/ & pause & exit /b 1)
  ".venv\Scripts\python.exe" -m pip install --upgrade pip
  ".venv\Scripts\python.exe" -m pip install gradio pandas matplotlib pillow numpy shapely ifcopenshell pymupdf
)
".venv\Scripts\python.exe" -m d2u.workbench %*
pause
