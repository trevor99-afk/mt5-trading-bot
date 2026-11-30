@echo off
title Paper bot GOLD - sends no orders
cd /d "%~dp0"
".venv\Scripts\python.exe" "scripts\paper_bot.py" --symbol XAUUSDm
echo.
pause
