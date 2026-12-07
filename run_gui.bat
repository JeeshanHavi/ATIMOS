@echo off
title ATIMOS GUI
cd /d "%~dp0"
python ATIMOS_GUI.py
if errorlevel 1 (
    echo.
    echo ATIMOS GUI failed to start. Check that Python and dependencies are installed.
    echo See ATIMOS_MANUAL.txt section 1 for setup instructions.
    pause
)
