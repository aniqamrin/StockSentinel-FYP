@echo off
title StockSentinel v2 — AAPL LSTM + FinBERT Dashboard
cd /d "%~dp0"
set PYTHONUNBUFFERED=1
set MPLCONFIGDIR=%~dp0.mpl_cache
echo Starting StockSentinel v2 (loading trained LSTM models + ProsusAI/FinBERT)...
echo Microsoft Edge will open automatically at http://127.0.0.1:7860 once ready!
"%~dp0.venv\Scripts\python.exe" "%~dp0run_pipeline.py" --serve-only --open-edge
pause
