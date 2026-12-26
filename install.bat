@echo off
setlocal
cd /d "%~dp0"
set PYTHONUTF8=1
if exist ".venv\Scripts\python.exe" goto packages
py -3.11 -m venv .venv
if not exist ".venv\Scripts\python.exe" goto failed
:packages
set "PY=.venv\Scripts\python.exe"
"%PY%" -m pip install --no-compile torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
if errorlevel 1 goto failed
"%PY%" -m pip install --no-compile -r requirements.txt
if errorlevel 1 goto failed
"%PY%" -m pip check
if errorlevel 1 goto failed
echo Ready. Double-click start.bat.
pause
exit /b 0
:failed
echo Installation failed. Check Python 3.11, network and disk space.
pause
exit /b 1
