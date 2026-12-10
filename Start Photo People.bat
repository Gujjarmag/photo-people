@echo off
rem Starts Photo People and opens it in your browser. Close this window to stop it.
cd /d "%~dp0"
".venv\Scripts\python.exe" app.py
if errorlevel 1 pause
