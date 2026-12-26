@echo off
setlocal
cd /d "%~dp0"
set PYTHONUTF8=1
set PYTHONNOUSERSITE=1
if not exist ".venv\Scripts\python.exe" (
 echo Please run install.bat once with Python 3.11.
 pause
 exit /b 1
)
".venv\Scripts\python.exe" launch.py
if errorlevel 1 pause
