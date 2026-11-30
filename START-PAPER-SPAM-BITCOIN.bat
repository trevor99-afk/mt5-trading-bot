@echo off
title Paper SPAM BITCOIN - sends no orders
cd /d "%~dp0"
".venv\Scripts\python.exe" "scripts\paper_bot.py" --symbol BTCUSDm --spam
echo.
pause
