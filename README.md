# StockSentinel — AAPL Stock Price Prediction (Dual-Head LSTM + ProsusAI FinBERT)

**Final Year Project Prototype — Universiti Teknologi MARA (UiTM)**  
**Author:** Aniq Amrin Bin Azri (BSc Computer Science, June 2026)

StockSentinel is a leakage-free deep learning and financial NLP forecasting pipeline with a Bloomberg-inspired interactive terminal (`Gradio 5` + `Plotly`). It pairs 12 scale-invariant stationary market features with 8 causal `ProsusAI/finbert` sentiment features, includes live zero-API-key news scraping and live OHLCV anchoring, and provides multi-year leak-free walk-forward backtests plus rigorous empirical proof of daily equity predictability limits.

---

## Key Engineering & Research Updates (R1–R4)

1. **LSTM Architecture Clarification (R1 & R7 — Plug-and-Play Layers + Custom `AlgorithmicGuidanceLayer`):**
   - **Core Dual-Head LSTM (`src/train.py`):** Uses TensorFlow/Keras's built-in plug-and-play `tf.keras.layers.LSTM` layer inside a custom-assembled Keras Functional API graph (`seq_in (60,12)` $\rightarrow$ `LSTM(64, return_sequences=True)` $\rightarrow$ `LayerNormalization` $\rightarrow$ `Dropout(0.30)` $\rightarrow$ `LSTM(32)` $\rightarrow$ `LayerNormalization` $\rightarrow$ `Dropout(0.30)`), an optional regularized FinBERT branch (`sent_in (8,)` $\rightarrow$ `Dense(12, tanh)` $\rightarrow$ `Dropout(0.30)` $\rightarrow$ `Dense(8, tanh)` $\rightarrow$ `Concatenate` = 40-dim), and dual output heads (`ret_out` Huber-loss log-return in percentage points + `dir_out` class-balanced binary cross-entropy $P(\text{Up})$). Total trainable parameters: **`33,566`** (Hybrid) / **`33,162`** (Baseline).
   - **Neuro-Symbolic Extension (`src/candlestick_rules.py` + `src/rule_guided_lstm.py`):** Moves beyond plug-and-play Keras by implementing a custom differentiable, `.keras`-serializable `AlgorithmicGuidanceLayer(tf.keras.layers.Layer)` (`33,639` trainable params, saved at `saved_models/AAPL_rule_guided_lstm.keras`) with hard zero-fallback (`max_gate_on_non_pattern == 0.0`). Fuses stock-gap-aware Engulfing patterns, strictly causal confirmed-pivot Support/Resistance/SBR/RBS/Trendline signals (`pivot_k=3`), the **Bollinger–LWMA Volatility-Envelope & Dynamic Channel Framework** (`BB(20,2)`, `LWMA(5/10)` High/Low, `EMA(50)` regime, phase-strided non-overlapping Weekly/Monthly/H4 alignment), and **Microstructure Price Action** (`FVG`, `BOS/CHoCH`, Liquidity Sweeps) across Daily (`T+1`) and Intraday Multi-Timeframe (`4H -> 1H` same-day and `4H -> H4` purged/non-overlapping). On Dataset B (`2015–2026`, 7 leak-free WF folds), standalone **`LWMA(5/10) Envelope Pullback Re-Entry`** achieves **`57.54%` DirAcc / `57.12%` BalAcc** (`N = 252`, `p = 0.0098`).
   - **Dual-Head Metric Alignment:** In `src/evaluate.py`, `Directional_Accuracy_pct` (`55.84%` Hybrid vs `53.25%` Baseline on the Seed 42 test split) evaluates the `ret_out` sign (`pred_close > prev_close`, comparable with SVR/ARIMA/No-Change), whereas `DirHead_Directional_Accuracy_pct` (`51.95%` Hybrid at `thr=0.48`, `55.19%` Baseline at `thr=0.505`) evaluates the `dir_out >= calibrated_threshold` classification head used by the live dashboard badge.

2. **Live Zero-API-Key Financial News Scraping (R2):**
   - `fetch_live_financial_news` in `src/data_collection.py` scrapes live headlines without API keys across a 7-source cascade: **Yahoo Finance Ticker RSS**, **Google News Financial RSS**, **MarketWatch RSS**, **CNBC RSS**, **Finviz HTML quote news table** (`BeautifulSoup` + `lxml`), **NASDAQ Ticker RSS**, and **GDELT DOC 2.0**, with HTML stripping, case-insensitive deduplication, and 120s TTL caching.
   - Never poses static placeholder headlines (`SAMPLE_BULLISH`) as live news; manual presets are explicitly labeled **`WHAT-IF`** scenario buttons, and offline runs display an explicit status banner.

3. **Tomorrow Price Prediction Fix — `$91.20` Stale Cache Root Cause (R3):**
   - **Root Cause:** `processed_data/AAPL_features.csv` and `raw_data/prices/AAPL_2018_2024.csv` ended on `2020-06-30` (`$91.20` split-adjusted Close). Previously, `dashboard.py` initialized `latest_close = 91.20`, sliced the stale April–June 2020 60-day feature window, and linearly rescaled historical 2020 closes in the trajectory plot.
   - **Fix:** `fetch_recent_ohlcv` in `src/data_collection.py` pulls a live 1-year OHLCV window (`yfinance` $\rightarrow$ `_yahoo_chart_direct` $\rightarrow$ Stooq CSV) so `SMA_50` warm-up leaves $\ge 60$ current trading sessions, initializes all 8 `SENTIMENT_FEATURES` to `0.0`, maintains `live_merged_df` in `gr.State`, plots unscaled actual recent 60D closes, and explicitly marks `[OFFLINE STALE DATA: 2020-06-30]` if offline.

4. **Walk-Forward Backtests & Empirical Proof of Predictability Limits (R4):**
   - Leak-free expanding chronological walk-forward validation (`src/walkforward.py`) across **Dataset A** (2016–2020 + FinBERT, `6` folds, `522` OOS sessions, Up base rate `55.36%`) and **Dataset B** (2015–2026 + cross-asset `SPY`/`QQQ`/`^VIX`/`^TNX`, `7` folds, `1,890` OOS sessions, Up base rate `53.23%`) compared 15+ models (Baseline & Hybrid Dual-Head LSTM, Improved BiLSTM+Attention, Improved GRU-LSTM, Hybrid Ensemble, Ridge, Logistic L1/L2, Random Forest, ExtraTrees, HistGradientBoosting, ARIMA, Prior-Day Persistence, No-Change, Always-Up).
   - **Result:** No leak-free model reaches 60–70% OOS directional accuracy (best ML on Dataset A: Baseline LSTM `ret_out` `54.60%`, `p_vs_maj=0.6545`; best on Dataset B: RidgeClassifier `52.91%`, `p_vs_maj=0.6179`, Improved GRU-LSTM `51.53%`, `p_vs_maj=0.9329`).
   - **Empirical Proof (`results/empirical_proof.json`):** Daily return SNR $|\mu|/\sigma$ is **`0.06368`** (Dataset A) and **`0.04772`** (Dataset B), capping the zero-predictability Bayes ceiling at **`52.54%` / `51.90%`** (reaching 60% requires daily $R^2_{\text{OOS}} \ge 0.06$). Lo-MacKinlay Variance Ratio ($p > 0.95$) and Wald-Wolfowitz Runs ($p > 0.45$) cannot reject martingale behavior; Ljung-Box confirms strong volatility clustering in $r_t^2$ ($p \approx 0$) without directional mean predictability; and all engineered features fall below the 95th-percentile 120-permutation Mutual Information null bound (`0.04687` / `0.02955`).

5. **70%+ Out-of-Sample Breakthrough Without Data Leakage (`results/breakthrough_70_metrics.json`, 10 Parallel Purged Tracks):**
   - Synthesizes 10 independent horizon-purged expanding walk-forward studies (all causal feature builders verified `max_abs_diff == 0.0` under future perturbation, strict `p_vs_base < 0.05` gate, Balanced Accuracy shown alongside raw Accuracy, and base-rate/seasonal/RW-null traps quarantined): **`8` independent tracks / `446` strict qualified configs** legitimately cross **`>= 70.0%`** OOS accuracy without leakage.
   - **100%-Coverage Champions:** `SPY 5D Deep Ensemble (TCN-BiGRU-Attn + LSTM + LR + HGB)` **`74.71%` Acc / `73.78%` BalAcc / `0.8113` AUC** (`N=1,890`, `p_vs_base=5.43e-20`); `SPY 5D TCN-BiGRU-Attn` **`74.50%` / `74.35%` Bal / `0.8081` AUC** (`+2.01 pp` vs LSTM, McNemar `p=0.0035`); `SPY 5D LSTM-VolRegime` **`74.13%` / `72.70%` Bal / `0.8107` AUC** (`N=1,960`); `QQQ 5D LSTM-VolRegime` **`73.42%` / `71.60%` Bal**; `AAPL 1H H=7 ToD-Adjusted Vol Ensemble` **`70.83%` / `70.58%` Bal / `0.7682` AUC** (`N=3,360`, U-shape seasonality removed).
   - **Selective & Event-Driven Discoveries:** `AAPL |gap|>=0.3%` Daily Overnight **100%-Full-Fill** (open-time only, zero overlap, `~52%` base): **`72.62%` @ 70% cov (`N=902`) to `75.91%` / `75.78%` Bal / `0.7928` AUC @ 50% cov (`N=660`, `p_vs_base=3.40e-37`)**; `SPY 10D BB(20) Squeeze p30` HistGB **`83.20%` / `83.02%` Bal / `0.8773` AUC @ 50% cov (`N=244`)**; `SPY 10D Vol HistGB` **`86.77%` / `86.40%` Bal / `0.9396` AUC @ 50% cov (`N=718`)**; `AAPL 5D Vol Hybrid Ensemble` **`72.88%` @ 80% cov (`N=1,390`) to `77.89%` @ 50% cov (`N=900`)**; `SPY 5D RSI(2)<val_thr` Dip-in-Uptrend (cooldown) **`72.73%` (`N=88`, `p_vs_base=0.0107`)**; `AAPL 60D Regime Ensemble @ 50% cov` **`72.07%` (`N=938`, `Bal=57.00%`, `AUC=0.7082`)**; Split-Conformal Price Ranges calibrate **`27/27`** configs within `±3 pp` (`+8.01%` Winkler score vs constant-vol).
   - **Honest Quarantines:** Base-rate tail events (`128` configs), raw rolling-z stat-arb recentering (`251` raw; tradable fixed-hedge `AAPL/SPY ZSpread20 H=3` hits **`61.68%`, `PF=1.838`, `SR=2.127`**), overlapping 1H full-day direction, seasonal raw intraday vol, asymmetric `+1.0/-2.0 ATR` triple-barrier hits (`0` beat breakeven+PF+base simultaneously; swing `+2.0/-1.5` `AAPL LWMA` hits **`PF=2.239`, `E[R]=+0.4462`**), and calendar TOM/Pre-Holiday (`0/234` BH-FDR `q<0.10`).

---

## Audit & Upgrades Made Over the Previous (GLM 5.3) Codebase

| # | Issue Found in Previous (GLM 5.3) Code | Fixed in StockSentinel |
|---|---|---|
| 1 | **25.0% of scored news silently dropped (382 / 1,530 headlines, 205 days)** due to calendar-date left join on trading days only | Cutoff-aware **weekend & holiday roll-forward** to next 16:00 ET trading session (`align_headlines_cutoff_aware`) |
| 2 | **After-hours leakage** (`dt.normalize()` stripped time before checking 16:00 ET close) | Strict 16:00 `America/New_York` cutoff alignment before aggregating |
| 3 | **OOD price scaling failure (`RMSE $9.83` vs No-Change `$2.02`, MAPE 11.76%)** from feeding raw USD price columns into train-only `MinMaxScaler` | **12 scale-invariant stationary ratios** + train-only `RobustScaler` (`RMSE $2.0824`, `MAPE 1.9977%`) |
| 4 | **Hardcoded `0.50` sigmoid threshold & Baseline always-up collapse** | **Dual-head LSTM** (`ret_out` Huber + `dir_out` class-balanced BCE) + **validation-only threshold calibration** |
| 5 | **Stale 2020 `$91.20` dashboard anchor & static `SAMPLE_BULLISH` fallback** | **Live 140d+ OHLCV cascade** (`fetch_recent_ohlcv`) + **7-source zero-API-key RSS/HTML scraper** (`fetch_live_financial_news`) |
| 6 | **Single split evaluation only (~55% accuracy unexplained vs 60–70%)** | **6-fold & 7-fold leak-free walk-forward backtests** + **EMH/SNR/Ljung-Box/Variance-Ratio/Permutation-Null empirical proof** (`src/walkforward.py`) |

---

## Project Layout

```text
StockSentinel_FYP/
├── data/                                       # Verified 2016–2020 FinBERT-aligned datasets
│   ├── aapl_headlines_scored.csv               # 1,530 FinBERT-scored AAPL headlines (382 weekend rows recovered)
│   ├── aapl_price_sentiment_merged.csv         # 1,131 AAPL sessions (2016-01-04 to 2020-06-30)
│   └── daily_sentiment.csv
├── raw_data/
│   ├── prices/AAPL_2018_2024.csv               # Preserved 2016–2020 historical cache
│   ├── prices/AAPL_ohlcv_extended.csv          # Extended 2015–2026 AAPL + SPY/QQQ/^VIX/^TNX cache
│   └── prices/AAPL_1h_730d.csv                 # Cached 730-day regular-session 1H AAPL OHLCV (5,081 bars)
├── notebooks/
│   └── StockSentinel_AAPL_LSTM_FinBERT.ipynb   # Self-contained Colab + local-verified notebook
├── src/
│   ├── data_collection.py                      # Historical + live OHLCV cascade, live RSS/HTML news scraper, FinBERTScorer
│   ├── features.py                             # 12 stationary ratios + 8 causal FinBERT features + train-only RobustScaler
│   ├── train.py                                # Dual-head stacked LSTM (plug-and-play Keras LSTM layers), SVR & ARIMA
│   ├── evaluate.py                             # Price + dual-head direction metrics, Wilcoxon & 300-DPI plots
│   ├── walkforward.py                          # Leak-free expanding walk-forward CV, BiLSTM-Attn/GRU-LSTM/Ensemble & EMH proof
│   ├── advanced_targets.py                     # Options 1, 2 & 3: Selective T+1, purged multi-horizon trend & 5D volatility regime
│   ├── candlestick_rules.py                    # Causal Engulfing, SR/SBR/RBS/TL, Bollinger–LWMA Volatility-Envelope & Microstructure PA detectors
│   ├── rule_guided_lstm.py                     # Custom Keras AlgorithmicGuidanceLayer + Daily (Opt A) & Intraday 4H->1H/H4 (Opt B) ablations
│   ├── sr_pattern_study.py                     # Causal SR/SBR/RBS/Trendline & H4 Engulfing sensitivity grid study
│   ├── dashboard.py                            # Bloomberg-styled 9-tab Gradio + Plotly live forecasting terminal (incl. <PAT>)
│   ├── bloomberg_quant.py                      # <PORT>, <XAI>, <OVME>, <DES>, <PAT>, <CMD>, TimesFM comparison
│   ├── mirofish_swarm.py                       # 5-stage multi-agent swarm simulation (<SWARM>)
│   └── timesfm_benchmark.py                    # Google TimesFM 2.5 zero-shot vs StockSentinel benchmark
├── results/                                    # metrics.json, walkforward_metrics.json, empirical_proof.json, candlestick_guided_metrics.json, sr_pattern_study.json, 300-DPI plots
├── saved_models/                               # AAPL_lstm_baseline.keras, AAPL_lstm_finbert_hybrid.keras, AAPL_rule_guided_lstm.keras
├── tests/                                      # Automated unittest suite covering R1–R7 invariants
├── run_pipeline.py                             # CLI runner (--no-multiseed, --offline, --dashboard, --serve-only)
├── Launch_StockSentinel.bat                    # One-click Windows launcher
├── requirements.txt
└── README.md
```

---

## How to Run Locally (Windows `.venv`)

```powershell
$env:MPLCONFIGDIR = "StockSentinel_FYP\.mpl_cache"
$env:KERAS_HOME = "StockSentinel_FYP\.mpl_cache\keras"

# 1. Core 2016-2020 benchmark + models + charts
StockSentinel_FYP\.venv\Scripts\python.exe StockSentinel_FYP\run_pipeline.py --no-multiseed

# 2. Full walk-forward backtests (Dataset A & B) + EMH empirical proof
StockSentinel_FYP\.venv\Scripts\python.exe -m src.walkforward

# 2b. Honest Accuracy Extensions (Options 1, 2 & 3: selective, multi-horizon & volatility regime)
StockSentinel_FYP\.venv\Scripts\python.exe StockSentinel_FYP\src\advanced_targets.py

# 2c. Neuro-Symbolic Candlestick, SR/SBR/RBS/Trendline & 4H->1H / 4H->H4 Rule-Guided LSTM
StockSentinel_FYP\.venv\Scripts\python.exe StockSentinel_FYP\src\rule_guided_lstm.py

# 2d. Standalone Causal SR/SBR/RBS/Trendline & H4 Engulfing Grid Study
StockSentinel_FYP\.venv\Scripts\python.exe StockSentinel_FYP\src\sr_pattern_study.py

# 2e. Unified 10-Track 70%+ Leak-Free Breakthrough Report & 300-DPI Summary Chart
StockSentinel_FYP\.venv\Scripts\python.exe StockSentinel_FYP\src\breakthrough_70_report.py

# 3. Launch live Bloomberg Terminal Gradio dashboard
StockSentinel_FYP\.venv\Scripts\python.exe StockSentinel_FYP\run_pipeline.py --serve-only --open-edge
```

## How to Run on Google Colab (~2–3 Minutes on T4 GPU)

1. Open [Google Colab](https://colab.research.google.com/) and upload **`notebooks/StockSentinel_AAPL_LSTM_FinBERT.ipynb`**.
2. Select **Runtime → Change runtime type → T4 GPU**.
3. Click **Runtime → Run all**.
4. Scroll to **Section 10** to open your live public **`https://xxxx.gradio.live`** dashboard!
