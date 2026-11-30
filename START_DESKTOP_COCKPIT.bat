@echo off
title FLOWDEV FRAME - Master Desktop Cockpit
color 0B
cd /d %~dp0

echo ======================================================================
echo FLOWDEV FRAME // MASTER DESKTOP COCKPIT
echo Connected to 24/7 Cloud VPS: http://103.82.92.177:8000
echo ======================================================================

set PYTHONPATH=%~dp0
set QTWEBENGINE_CHROMIUM_FLAGS=--no-sandbox --disable-gpu-watchdog

.venv\Scripts\python.exe FRAME.py
if %ERRORLEVEL% NEQ 0 (
    echo.
    echo ======================================================================
    echo Cockpit tertutup dengan kode error %ERRORLEVEL%.
    echo Silakan cek file logs/frame_crash.log untuk detailnya.
    echo ======================================================================
    pause
)
