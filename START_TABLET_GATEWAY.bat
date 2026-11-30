@echo off
title FLOWDEV FRAME - Tablet Live Gateway Server
color 0A
cd /d "%~dp0"

echo ======================================================================
echo   FLOWDEV FRAME // TABLET LIVE WORKSTATION GATEWAY
echo ======================================================================
echo   Menghubungkan ke MetaTrader 5 (Valetax XAUUSD.vx)...
echo   Menjalankan Model 4 MOMENT-1-large + Mamba Real-Time AI...
echo.
echo   Buka di Tablet Anda (Browser atau Aplikasi APK):
echo   http://10.184.126.232:8080
echo ======================================================================
echo.

start "" "http://localhost:8080"
.venv\Scripts\python.exe src\frame_tablet\live_server.py
pause

