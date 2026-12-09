@echo off
chcp 65001 >nul
cd /d "%~dp0"
python trainer_app.py %*
pause
