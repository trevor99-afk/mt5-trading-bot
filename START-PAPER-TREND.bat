@echo off
title Paper bot GOLD daily trend - sends no orders
cd /d "%~dp0"
".venv\Scripts\python.exe" "scripts\paper_trend.py"
echo.
pause
