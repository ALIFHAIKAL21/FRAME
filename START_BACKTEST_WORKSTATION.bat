@echo off
title FLOWDEV FRAME - Quantitative Backtest Workstation
color 0A
cd /d %~dp0

echo ======================================================================
echo FLOWDEV FRAME // QUANTITATIVE BACKTEST WORKSTATION
echo Model: MOMENT-1 + Mamba Dual-Brain Anchor + LightGBM SMC Scalper
echo ======================================================================

set PYTHONPATH=%~dp0
.venv\Scripts\python.exe -m src.frame.gui.app
pause
