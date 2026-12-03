@echo off
setlocal
cd /d "%~dp0"
title Chair Monitor

if not exist "test.py" (
    echo ERROR: test.py was not found. Extract the complete project ZIP first.
    goto failed
)
if not exist "requirements.txt" (
    echo ERROR: requirements.txt was not found.
    goto failed
)
if not exist "yolo11s-pose.pt" (
    echo ERROR: Required model file yolo11s-pose.pt was not found.
    echo The model weights are excluded from the GitHub ZIP.
    echo Copy yolo11s-pose.pt from your old PC into this project folder.
    goto failed
)

where py >nul 2>nul
if errorlevel 1 (
    echo ERROR: Python Launcher was not found.
    echo Install Python 3.11 64-bit from python.org, including the Python Launcher.
    goto failed
)

py -3.11 --version >nul 2>nul
if errorlevel 1 (
    echo ERROR: Python 3.11 was not found.
    echo Install Python 3.11 64-bit, then run this file again.
    goto failed
)

if not exist ".venv\Scripts\python.exe" (
    echo Creating the project virtual environment...
    py -3.11 -m venv .venv
    if errorlevel 1 goto failed
)

echo Checking and installing project dependencies...
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto failed

echo Starting Chair Monitor...
".venv\Scripts\python.exe" test.py
set "APP_EXIT_CODE=%ERRORLEVEL%"

if not "%APP_EXIT_CODE%"=="0" (
    echo Chair Monitor exited with error code %APP_EXIT_CODE%.
)
goto keep_open

:failed
echo.
set "APP_EXIT_CODE=1"

:keep_open
echo.
echo This window will stay open. Type EXIT when you are finished.
cmd /k
exit /b %APP_EXIT_CODE%
