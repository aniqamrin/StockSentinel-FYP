@echo off
chcp 65001 >nul
title StockSentinel v2 - AAPL Bloomberg Terminal
cd /d "%~dp0"
set "PYTHONUNBUFFERED=1"
set "MPLCONFIGDIR=%~dp0.mpl_cache"
set "KERAS_HOME=%~dp0.mpl_cache\keras"
if not exist "%~dp0.mpl_cache\keras" mkdir "%~dp0.mpl_cache\keras"
echo ====================================================================
echo  STOCKSENTINEL v2 // AAPL US EQUITY BLOOMBERG TERMINAL
echo  Loading TensorFlow LSTM + ProsusAI/FinBERT (~60 seconds on CPU)...
echo  Browser will open http://127.0.0.1:7860 automatically when ready.
echo ====================================================================
"%~dp0.venv\Scripts\python.exe" -u "%~dp0run_pipeline.py" --serve-only --open-edge
pause
