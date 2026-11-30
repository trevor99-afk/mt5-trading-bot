@echo off
rem Opens the backtest lab in the browser. It only reads recorded ticks: it cannot place orders.
cd /d "%~dp0"
".venv\Scripts\python.exe" scripts\backtest_lab.py
pause
