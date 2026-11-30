@echo off
title FRAME Tablet Edition - Live Workstation Preview
color 0A
cd /d "%~dp0"

echo ======================================================================
echo   FLOWDEV FRAME // TABLET LIVE WORKSTATION PREVIEW
echo ======================================================================
echo   Menghubungkan ke MetaTrader 5 (Valetax XAUUSD.vx)...
echo   Menjalankan Model 4 MOMENT-1-large + Mamba Real-Time AI...
echo.
echo   Membuka preview di browser:
echo   http://localhost:8080/index.html
echo ======================================================================
echo.

start "" "http://localhost:8080/index.html"
.venv\Scripts\python.exe src\frame_tablet\live_server.py
pause
