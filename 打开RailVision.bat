@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\pythonw.exe" goto missing
if not exist "desktop_launch.py" goto missing
start "" ".venv\Scripts\pythonw.exe" -E -s -B -X utf8 "desktop_launch.py"
exit /b 0
:missing
echo RailVision launcher or Python environment is missing in "%~dp0".
pause
exit /b 1
