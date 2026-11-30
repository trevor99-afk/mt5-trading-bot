@echo off
title Paper bot - sends no orders
cd /d "%~dp0"
".venv\Scripts\python.exe" "scripts\paper_bot.py"
echo.
pause
