@echo off
echo Starting IPL Analytics Web Application...
cd /d "%~dp0"
"D:/IPL analysis report/.venv/Scripts/streamlit.exe" run app.py
pause
