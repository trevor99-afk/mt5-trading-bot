@echo off
title Paper SPAM GOLD - sends no orders
cd /d "%~dp0"
".venv\Scripts\python.exe" "scripts\paper_bot.py" --symbol XAUUSDm --spam
echo.
pause
