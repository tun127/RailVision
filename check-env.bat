@echo off
cd /d "%~dp0"
.venv\Scripts\python.exe -X utf8 check_env.py
pause
