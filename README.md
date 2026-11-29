# StockSentinel v2 — AAPL Stock Price Prediction (Dual-Head LSTM + ProsusAI FinBERT)

**Final Year Project Prototype — Universiti Teknologi MARA (UiTM)**
**Author:** Aniq Amrin Bin Azri (BSc Computer Science, June 2026)

StockSentinel v2 audits and upgrades the previous two-notebook (GLM 5.3) codebase into a single, leakage-free, thesis-aligned deep learning pipeline and interactive FinTech dashboard.

---

## Audit & Upgrades Made Over the Previous (GLM 5.3) Codebase

| # | Issue Found in Previous (GLM 5.3) Code | Fixed in StockSentinel v2 |
|---|---|---|
| 1 | **25.0% of scored news silently dropped (382 / 1,530 headlines, 205 days!)** due to calendar-date left join on trading days only | Cutoff-aware **weekend & holiday roll-forward** to next 16:00 ET trading session (`align_headlines_cutoff_aware`) |
| 2 | **After-hours leakage** (`dt.normalize()` stripped time before checking 16:00 ET close) | Strict 16:00 `America/New_York` cutoff alignment before aggregating |
| 3 | **OOD price scaling failure (`RMSE $9.83` vs No-Change `$2.02`, MAPE 11.8%)** from feeding 10 raw USD price columns into train-only `MinMaxScaler` | **12 scale-invariant stationary ratios** (`log_return_1d/5d`, `hl_range`, `oc_return`, `rsi_14_norm`, `macd_pct`, `bb_pos`, `bb_width`, `close_vs_sma20/50`, `log_vol_z20`) + train-only `RobustScaler` |
| 4 | **Hardcoded `0.50` sigmoid threshold threw away Hybrid's higher ROC-AUC (`0.555` vs `0.535`)** and Baseline collapsed to 97–100% always-up | **Class-balanced dual-head LSTM** (`ret_out` Huber USD return + `dir_out` calibrated `P(Up)`) + **validation-only Balanced Accuracy threshold calibration** |
| 5 | **Single-day flat sentiment & broken `has_news=1.0` fill artifact** | **8 causal temporal sentiment features** (`sent_score`, `sent_ema3`, `sent_ema5`, `sent_delta`, `pos_ratio`, `neg_ratio`, `log_news_count`, `has_news`) fused via Keras 3-safe `Cropping1D` + snapshot gate |
| 6 | **2 disconnected notebooks, hardcoded `/home/z/...` paths, missing SVR/ARIMA baselines & no USD forecasting in Notebook 02** | **Single unified self-contained Colab notebook** with all 4 thesis models (**Hybrid LSTM+FinBERT**, **LSTM-Only**, **SVR**, **ARIMA**) + No-Change + 5-seed robustness |
| 7 | **No user-facing dashboard** | **Executive dark-mode Gradio + Plotly terminal** (`share=True` public link) predicting tomorrow's AAPL close & direction from today's price + pasted/live FinBERT news |

---

## Project Layout

```text
StockSentinel_FYP/
├── data/                                       # Verified pre-scored FinBERT datasets preserved from v1
│   ├── aapl_headlines_scored.csv               # 1,530 FinBERT-scored AAPL headlines (all 382 weekend rows now recovered!)
│   ├── aapl_price_sentiment_merged.csv
│   └── daily_sentiment.csv
├── notebooks/
│   └── StockSentinel_AAPL_LSTM_FinBERT.ipynb   # Main 1-click Google Colab notebook (self-contained)
├── src/
│   ├── data_collection.py                      # AAPL OHLCV ingestion, news cascade & FinBERTScorer
│   ├── features.py                             # 12 stationary ratios + 8 temporal FinBERT features + RobustScaler
│   ├── train.py                                # Dual-head stacked LSTM, val-threshold calibration, SVR & ARIMA
│   ├── evaluate.py                             # RMSE/MAE/MAPE/R²/DirAcc/BalAcc/AUC + Wilcoxon + 300-DPI charts
│   └── dashboard.py                            # Executive dark-mode Gradio + Plotly live forecasting terminal
├── dashboard_preview.html                      # Instant local browser preview of the dashboard UI
├── requirements.txt
└── README.md
```

---

## How to Run on Google Colab (4–6 Minutes on Free T4 GPU)

1. Open [Google Colab](https://colab.research.google.com/) and upload **`notebooks/StockSentinel_AAPL_LSTM_FinBERT.ipynb`**.
2. *(Optional — for instant 1-second reuse of your 1,530 pre-scored AAPL headlines with all 382 weekend rows recovered)*: Upload **`data/aapl_headlines_scored.csv`** into the Colab file sidebar (`/content/`). If you skip this, the notebook automatically pulls fresh 2018–2024 AAPL news from Hugging Face and scores it with `ProsusAI/finbert`.
3. Select **Runtime → Change runtime type → T4 GPU**.
4. Click **Runtime → Run all**.
5. Scroll to **Section 8** to open your live public **`https://xxxx.gradio.live`** dashboard!
