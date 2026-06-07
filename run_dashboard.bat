@echo off
echo Installing required packages...
pip install -r requirements.txt
if %errorlevel% neq 0 (
    echo Failed to install packages. Please check your internet connection or Python installation.
    pause
    exit /b %errorlevel%
)
echo Starting ERI Dashboard...
streamlit run eri_dashboard.py
pause