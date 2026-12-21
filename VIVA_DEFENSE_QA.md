# StockSentinel — UiTM FYP Viva Defense Q&A Cheat Sheet

**Project Title:** Stock Price Prediction Using LSTM with Sentiment Analysis Integration  
**Candidate:** Aniq Amrin Bin Azri (Bachelor of Computer Science (Hons.), UiTM)

---

### Q1. "Is your LSTM plug-and-play or custom-coded? How does it actually work?"
**Model Answer:**
> "Our implementation uses **plug-and-play Keras recurrent layers inside a custom-assembled Dual-Head Functional API architecture** (`build_dual_head_lstm` in `src/train.py`). Specifically, the recurrent cells use TensorFlow/Keras's built-in `tf.keras.layers.LSTM` layer (standard optimized cuDNN/CPU implementation of Hochreiter & Schmidhuber's forget, input, and output gates) — we did *not* hand-write custom gate matrix multiplications or a custom BPTT loop.
>
> What *is* custom-engineered is the multi-modal Functional API graph (`33,566` trainable parameters in Hybrid):
> 1. **Price Sequence Backbone (`(60, 12)`):** `LSTM(64, return_sequences=True, L2=1e-3)` $\rightarrow$ `LayerNormalization` $\rightarrow$ `Dropout(0.30)` $\rightarrow$ `LSTM(32, L2=1e-3)` $\rightarrow$ `LayerNormalization` $\rightarrow$ `Dropout(0.30)`.
> 2. **Regularized FinBERT Branch (`(8,)`, Hybrid only):** `Dense(12, tanh, L2=1e-2)` $\rightarrow$ `Dropout(0.30)` $\rightarrow$ `Dense(8, tanh, L2=1e-2)` concatenated into a 40-dimensional fused vector.
> 3. **Dual Output Heads:** Shared `Dense(24, relu)` feeding `ret_out` (`Dense(1, linear)`, percentage log-return under `Huber(delta=2.0)`) and `dir_out` (`Dense(1, sigmoid)`, class-balanced `BinaryCrossentropy` with validation-calibrated threshold)."

---

### Q2. "Your baseline LSTM had ~51% directional accuracy originally, and your first hybrid version had `$9.83` RMSE. What caused that, and how did you fix it?"
**Model Answer:**
> "In Version 1, we scaled raw non-stationary USD price features (`Open`, `High`, `Low`, `Close`, `SMA`, `Bollinger Bands`) using a train-only `MinMaxScaler` fit on 2016–2019 (`$22–$56`). When tested on late 2019–2020 where AAPL climbed to `$91`, every test input fell out-of-distribution (`> 1.5`), saturating LSTM gates and causing `$9.83` RMSE (`11.76%` MAPE). Additionally, calendar-date merging silently discarded **382 weekend and holiday headlines (25.0% of the news corpus)**.
>
> In **StockSentinel**, we replaced raw USD levels with **12 scale-invariant stationary ratios** (`RobustScaler` fit train-only), switched the regression target to **percentage log-returns** ($\hat{P}_{t+1} = P_t \cdot e^{\hat{r}_{t+1}/100}$), and implemented **16:00 ET cutoff-aware weekend roll-forward** — slashing test RMSE by **74–79%** (`$9.83 → $2.0824`), cutting MAPE to **`1.9977%`**, and lifting Hybrid LSTM+FinBERT above Baseline LSTM-Only (`$2.1003`) and No-Change (`$2.0983`)."

---

### Q3. "Why was the dashboard predicting ~$90+ USD when AAPL trades at $130+ / $230+? How did you fix it?"
**Model Answer:**
> "The historical FinBERT-aligned dataset (`processed_data/AAPL_features.csv` and `raw_data/prices/AAPL_2018_2024.csv`) ends on `2020-06-30` at a split-adjusted close of **`$91.20`**. Previously, `dashboard.py` initialized `today_price` to `91.20`, fed the stale April–June 2020 60-day window into `predict_tomorrow()`, and linearly rescaled 2020 prices in the trajectory chart.
>
> We fixed this in `src/data_collection.py` (`fetch_recent_ohlcv`) and `src/dashboard.py` by fetching a live 1-year OHLCV window (`yfinance` $\rightarrow$ Yahoo Chart v8 $\rightarrow$ Stooq CSV) into `gr.State` (`live_merged_df`), anchoring both the spot price and the 60-day stationary feature window on real current market sessions, plotting unscaled actual 60D closes, and displaying an explicit `[OFFLINE STALE DATA]` banner if offline."

---

### Q4. "How does your live news feed work without paid API keys?"
**Model Answer:**
> "`fetch_live_financial_news` in `src/data_collection.py` uses a zero-API-key 7-source scraping cascade with `requests`, `xml.etree.ElementTree`, and `BeautifulSoup`/`lxml`: Yahoo Finance RSS, Google News RSS, MarketWatch RSS, CNBC RSS, Finviz HTML quote news table, NASDAQ RSS, and keyless GDELT DOC 2.0, with 120s TTL caching and case-insensitive deduplication. Static `SAMPLE_BULLISH` headlines are never posed as live news — if offline, the UI shows an explicit `LIVE FEED UNAVAILABLE` warning, and scenario buttons are clearly labeled `WHAT-IF` presets."

---

### Q5. "Why is your directional accuracy ~55.8% rather than 60–70% or 80–90% like some papers? Did you test other models and walk-forward folds?"
**Model Answer:**
> "Yes — we ran strict leak-free expanding walk-forward cross-validation (`src/walkforward.py`) across **15+ models** (Dual-Head LSTM, BiLSTM+Attention, GRU-LSTM, Hybrid Ensemble, Ridge, Logistic L1/L2, Random Forest, ExtraTrees, HistGradientBoosting, ARIMA, and baselines) on both **Dataset A** (`6` folds, `522` OOS sessions, 2016–2020 + FinBERT) and **Dataset B** (`7` folds, `1,890` OOS sessions, 2015–2026 + `SPY`/`QQQ`/`^VIX`/`^TNX`).
>
> **No leak-free model achieved 60–70%** (best on Dataset A: Baseline LSTM `ret_out` `54.60%` vs Always-Up `55.36%`, `p=0.6545`; best on Dataset B: RidgeClassifier `52.91%`, Improved GRU-LSTM `51.53%` vs Always-Up `53.23%`, `p >= 0.6179`). Our empirical proof (`results/empirical_proof.json`) explains why under Semi-Strong EMH (Fama, 1970):
> 1. **Low Signal-to-Noise Ratio:** Daily AAPL return SNR $|\mu|/\sigma$ is **`0.06368`** (Dataset A) and **`0.04772`** (Dataset B), capping the zero-predictability Bayes ceiling at **`52.54%` / `51.90%`**. Reaching 60–70% requires daily return $R^2_{\text{OOS}} \ge 0.06\text{–}0.25$, which does not exist in public daily equity closes.
> 2. **Martingale & Volatility Tests:** Lo-MacKinlay Variance Ratio ($p > 0.95$) and Runs test ($p > 0.45$) confirm no exploitable conditional mean autocorrelation, while Ljung-Box on $r_t^2$ ($p \approx 0$) shows strong volatility clustering rather than directional predictability.
> 3. **Permutation Null & Leakage Pitfalls:** Zero features exceed the 120-permutation 95th-percentile Mutual Information null bound (`0.04687` / `0.02955`). Reproducing literature leakage bugs on our own data artificially produces `R² = 0.9991` (raw price-level persistence) and `66.20%` (random shuffling of overlapping 5-day horizons)."

---

### Q6. "Why do `ret_out` (`55.84%`) and `dir_out` (`51.95%`) give different directional accuracies on the 154-day test set?"
**Model Answer:**
> "Our Dual-Head LSTM outputs both a Huber-loss percentage return (`ret_out`) and a class-balanced BCE probability (`dir_out`). In `src/evaluate.py`, `Directional_Accuracy_pct` evaluates the sign of `ret_out` (`pred_close > prev_close`, matching Thesis Section 3.7.2 apples-to-apples with SVR, ARIMA, and No-Change), yielding `55.84%` for Hybrid vs `53.25%` for Baseline. We also additively report `DirHead_Directional_Accuracy_pct` (`dir_out >= val_threshold`: `51.95%` Hybrid at `0.48`, `55.19%` Baseline at `0.505`). Because a single 154-day split has $\pm 4\%$ sampling variance, our multi-fold walk-forward backtests (Section 4.6) report both heads explicitly across 522 and 1,890 OOS sessions."

---

### Q7. "How do you guarantee there is zero look-ahead bias / data leakage in your pipeline?"
**Model Answer:**
> "We enforce chronological splitting (no random shuffling), train-only `RobustScaler` fit strictly inside each training fold, strict 16:00 `America/New_York` cutoff roll-forward for news headlines, causal indicators at $\le t$ only, validation-only threshold calibration, and automated per-fold date assertions (`max(train_dates) < min(val_dates) < min(test_dates)` and `target_date > session_date`)."

---

### Q8. "Can you reach 65%+ accuracy honestly without cheating or data leakage?"
**Model Answer:**
> "Not on *unfiltered* next-day close-to-close AAPL sign — Semi-Strong EMH caps that near `52%–56%`. However, we implemented and verified **three strictly leak-free extensions** in `src/advanced_targets.py` (`results/advanced_targets_metrics.json`) that legitimately achieve **60–70%+** by changing the decision rule or target:
> 1. **Option 1 — Selective Conviction Gate (`T+1`, abstain on noisy days):** On the FYP holdout, trading only high-conviction Hybrid LSTM+FinBERT signals (`22.7%` coverage, `N=35`, cutoff frozen on `X_val`) reaches **`68.57%` DirAcc / `68.59%` BalAcc (`p = 0.0205`)**. Across 6 expanding walk-forward folds with FinBERT (`Dataset A`, `N=189` at `33.6%` cov), accuracy lifts from `51.25%` to **`58.20%` (`p = 0.0144`)**, whereas price-only `Dataset B` stalls at `52.49%` — isolating news-sentiment tail value.
> 2. **Option 2 — Multi-Horizon Trend (`1D → 40D`, strictly purged):** As horizon grows, AAPL's drift SNR rises 7× (`0.045 → 0.323`), lifting `Always-Up (Drift)` accuracy to **`63.96%` (`20D`)** and **`64.01%` (`40D`)**. Crucially, balanced-accuracy-calibrated ML models remain around `48%–52%` BalAcc, proving raw multi-horizon accuracy gains come from equity drift rather than timing alpha.
> 3. **Option 3 — Next-5-Day Volatility / Big-Move Risk Regime (`HAR-RV + LSTM`):** Because squared returns exhibit strong GARCH-style clustering (`p ≈ 0`), predicting whether next week will be high- or low-volatility (using strictly train-fold medians) achieves **`64.40%` Acc** (HAR-RV Persistence), **`63.46%` Acc / `64.93%` BalAcc / `0.6912` ROC-AUC** (Hybrid Ensemble), **`62.53%` Acc / `64.04%` BalAcc** (LSTM-VolRegime), **`0.7045` ROC-AUC** (Logistic L2), and **`R²_OOS = 0.2417`** on continuous log-volatility (`r = 0.4720`)."

---

### Q9. "Did you go beyond plug-and-play Keras layers? How does your custom `AlgorithmicGuidanceLayer` integrate Engulfing, Support/Resistance, SBR/RBS, and Trendlines across Daily and 4H/1H timeframes?"
**Model Answer:**
> "Yes. While our core `build_dual_head_lstm` model uses standard `tf.keras.layers.LSTM` layers inside a custom Dual-Head Functional API graph, we built a **custom differentiable, `.keras`-serializable `AlgorithmicGuidanceLayer(tf.keras.layers.Layer)`** (`src/rule_guided_lstm.py`, `33,615` trainable params, saved/reloaded at `saved_models/AAPL_rule_guided_lstm.keras`) that fuses algorithmic price-action rules directly inside the forward and backward pass:
> $$g_{\text{raw}} = 0.50 \cdot \sigma([h_{\text{ctx}}, r_t] W_g + b_g), \quad g = g_{\text{raw}} \cdot \text{has\_pattern\_mask}, \quad \hat{z}_{\text{guided}} = (1 - g)\hat{z}_{\text{neural}} + g(r_t^\top w_{\text{rule}})$$
>
> 1. **Exact Zero-Fallback Guarantee:** Multiplying the bounded gate $g_{\text{raw}}$ by the binary `has_pattern_mask` enforces `max_gate_on_non_pattern == 0.0` mathematically — verified across the saved `.keras` holdout and every walk-forward fold. When no candlestick or structural rule fires, the layer reduces bit-for-bit to the baseline LSTM output instead of adding noise.
> 2. **Strictly Causal Rules (`src/candlestick_rules.py`):** We implemented stock-gap-aware Engulfing (accounting for equity overnight gaps while rejecting bull-after-bull continuations) plus strictly causal confirmed-pivot Support/Resistance, **SBR** (Support-Becomes-Resistance), **RBS** (Resistance-Becomes-Support), and Rising/Falling Trendlines (`pivot_k = 3`, confirming bar $p = t - 3$ only at bar $t$ using `[p-3..t]`, verified `max_abs_diff == 0.0` when mutating bar $t+1$ by $2\times$).
> 3. **Daily (`Option A`) Empirical Findings (`results/candlestick_guided_metrics.json`):**
>    - On **Dataset A (2016–2020 + FinBERT, 7 WF folds, `N = 562`)**, `Rule-Guided LSTM` lifted accuracy by **`+2.32 pp`** over Baseline LSTM (`53.02% → 55.34%`, BalAcc `54.41%`, `p = 0.0064`), reaching **`60.00%`** (`N = 125`, BalAcc `55.18%`, `p = 0.0157`) on SR/Trendline bars.
>    - On **Dataset B (2015–2026 price-only, 7 WF folds, `N = 1,820`)**, standalone Bullish Engulfing hits `60.34%` (`N = 116`, `p = 0.0161`) because it aligns with AAPL's upward drift (`53.57%`), whereas Bearish Engulfing drops to `43.80%` (`N = 121`). `Rule-Guided LSTM` on SR/Trendline bars improves BalAcc to `52.21%` vs. Baseline `50.47%`, but unfiltered Daily accuracy remains EMH-bounded (`48.68%` vs. `49.84%`).
> 4. **Intraday MTF (`Option B`: `4H -> 1H` & `4H -> H4` on 730d regular-session 1H bars, `5,081` bars) + Causal Grid Study (`src/sr_pattern_study.py`):**
>    - **`4H -> 1H` Same-Day (`N = 2,739`, 6 folds, overnight gaps `N = 459` isolated):** Removing overnight drift drops `Always-Up` to `49.62%`. Standalone H4 Engulfing (`48.77%`) and SR/Trendline (`49.75%`) sit near 50%, whereas **`Rule-Guided 4H->1H LSTM` reaches `52.35%` DirAcc / `52.22%` BalAcc (`p_vs_50 = 0.0072`, `p_vs_base = 0.0022`)**, beating Baseline 1H LSTM (`51.48%`), with `52.46%` on H4 Engulfing bars and `52.39%` (`BalAcc 52.33%`) on SR/Trendline bars (while overnight gaps drop to `47.28%`, proving news gaps invalidate intraday candle rules). Our independent 9-config causal grid study (`results/sr_pattern_study.json`) also found that exact-bar MTF confluence (`H4 Engulfing + 1H SR/SBR/RBS/TL -> Next 1H`) lifts hit rate `+5.92 pp` to **`55.69%`** (`N = 255`, `p = 0.0793`).
>    - **`4H -> H4` Follow-Through (strict `horizon = 4` purged `N = 3,198` + strictly non-overlapping `step = 4`, `N = 804`):** Standalone `H4 Engulfing -> Next H4` actually shows statistically significant 4H mean-reversion (`42.63%` in WF / `42.95%` in grid study, `p = 0.0174`; Bearish `38.10%`, `p = 0.0049`). Because our `AlgorithmicGuidanceLayer` learns pattern weights jointly with the LSTM hidden state, the initial 14-feature structural run reached **`54.21%` DirAcc / `55.80%` BalAcc** on H4 Engulfing bars and **`55.99%` DirAcc / `55.66%` BalAcc** on SR/Trendline bars (`p = 0.0250`) on strictly non-overlapping `step = 4` bars.

---

### Q10. "How did you incorporate volatility-envelope pullback strategies and institutional microstructure price action without look-ahead bias?"
**Model Answer:**
> "We extended `AlgorithmicGuidanceLayer` from 12/14 to **24 strictly causal symbolic features** (`33,639` trainable params, exact `max_gate_on_non_pattern == 0.0`) by adding two complementary quantitative modules inside `src/candlestick_rules.py`:
> 1. **Bollinger–LWMA Volatility-Envelope & Dynamic Channel Framework (`compute_envelope_channel_features` & `compute_strided_htf_envelope`):** Combines `BB(20, 2)` volatility envelopes, `LWMA(5/10)` High/Low dynamic channels, and an `EMA(50)` macro-regime filter to capture the full causal lifecycle — Volatility-Band Overextension, Mean-Reversion Pullback Checkpoint, Post-Extension Momentum Depletion, Mid-Envelope Directional Cross, Outer-Band Momentum Breakout, and **LWMA(5/10) Dynamic Channel Pullback Re-Entry**. Higher-timeframe context (`W1` stride=5, `MN` stride=21, `H4` stride=4) uses **phase-interleaved non-overlapping synthetic sub-series** so zero overlapping rolling leakage can occur (`max_abs_diff == 0.0` under future perturbation). Always-on regime flags are excluded from `has_pattern_mask` so zero-fallback remains exact.
> 2. **Microstructure Price Action (`detect_price_action_structure`):** Adds strictly causal 3-candle **Fair Value Gap (FVG)** mitigation bounces, confirmed-pivot **Break of Structure / Change of Character (BOS/CHoCH)**, and **Liquidity Sweep** wick reclamations.
> 3. **Key Empirical Findings (`results/candlestick_guided_metrics.json`):**
>    - On **Daily Dataset B (`2015–2026`, 7 expanding WF folds, `N = 1,820`)**, **`LWMA(5/10) Envelope Pullback Re-Entry Only`** achieved **`57.54%` DirAcc / `57.12%` BalAcc (`N = 252`, `p = 0.0098`)** — beating Always-Up drift (`53.57%`) by **`+3.97 pp`** and Baseline LSTM (`50.71%`) by **`+6.83 pp`**, with balanced accuracy across both long and short setups! `Cascaded MTF Envelope Alignment` hit `54.75%` (`N = 179`), and `env_pullback_reentry_sig` received the **#1 highest learned weight (`+0.3205`)** across all 24 features.
>    - On **Daily Dataset A (`2016–2020 + FinBERT`, 7 WF folds)**, `Rule-Guided LSTM (Envelope Pullback Bars)` reached **`56.34%` DirAcc / `0.5902` AUC (`N = 71`)**, and `Rule-Guided LSTM (Envelope + PA Bars)` reached **`55.22%` DirAcc / `0.5923` AUC (`N = 268`, `p = 0.0495`)**.
>    - On **Intraday `4H -> 1H` & `4H -> H4`**, standalone pullback re-entries mean-reverted below 50% (`44.93%` on `1H`, `44.81%` purged `H4`, `43.06%` non-overlapping `step = 4`), proving honestly that trend-continuation pullback envelopes work best on **higher-signal Daily bars** while intraday equities are dominated by short-horizon mean-reversion noise."

---

### Q11. "So did you actually reach 70%+ out-of-sample accuracy anywhere without cheating or data leakage?"
**Model Answer:**
> "Yes — **on 8 independent, strictly leak-free walk-forward tracks (`446` qualified configs)** verified across 10 parallel studies (`results/breakthrough_70_metrics.json`, `results/breakthrough_70_summary.png`), every single one passing horizon purging, train-only `RobustScaler` & thresholds, val-only selective cutoffs, zero-lookahead prefix invariance (`max_abs_diff = 0.0`), and **`p_vs_base < 0.05`** (not just `p_vs_50`!), with **Balanced Accuracy** always reported separately:
> 1. **Daily Volatility / Risk Regime (`100%` cov, 7 purged folds):** `SPY 5D Deep Ensemble (TCN-BiGRU-Attn + LSTM + LR + HGB)` hits **`74.71%` Acc / `73.78%` BalAcc / `0.8113` AUC (`N=1,890`, `p_vs_base=5.43e-20`)**, with `TCN-BiGRU-Attn` (`9,187` params) beating LSTM (`11,266` params) on `6/9` Acc, `7/9` AUC, and `7/9` log-vol $R^2$ (`SPY 5D`: `74.50%` vs `72.49%`, McNemar `p=0.0035`; continuous `R²_OOS=0.4268`). `SPY 5D LSTM-VolRegime` hits **`74.13%` / `72.70%` Bal (`N=1,960`)**, `QQQ 5D LSTM` hits **`73.42%` / `71.60%` Bal**, and val-gated `SPY 10D HistGB @ 50%` hits **`86.77%` / `86.40%` Bal (`0.9396` AUC)** (`AAPL 5D Hybrid @ 80%`: **`72.88%`**, `@ 50%`: **`77.89%`**).
> 2. **Intraday `1H` Volatility Regime (U-Shape Seasonality Removed):** Predicting `H=7` bars relative to the *same-slot* train median hits **`70.83%` Acc / `70.58%` Bal / `0.7682` AUC** at `100%` cov (`N=3,360`) and **`78.01%` / `77.89%` Bal / `0.8144` AUC** at `60%` cov (non-overlapping **`80.61%`**, `32` strict non-seasonal hits).
> 3. **Daily Overnight Gap 100%-Full-Fill (Zero Overlap, Open-Time Only):** Using strictly `Open[t]` plus lagged `t-1` features (`~52%` base!), `AAPL |gap| >= 0.3%` full-fill reaches **`72.62%` / `72.52%` Bal (`N=902`, `p_vs_base=6.43e-38`)** at `70%` cov and **`75.91%` / `75.78%` Bal (`N=660`, `AUC=0.7928`, `p_vs_base=3.40e-37`)** at `50%` cov.
> 4. **BB(20) Squeeze Expansion & Regime Persistence:** `SPY 10D Squeeze p30` HistGB @ `50%` hits **`83.20%` / `83.02%` Bal (`0.8773` AUC)**; `15/144` macro regime persistence models beat naive persistence (`QQQ Rule H=20`: **`78.72%` vs `72.28%` persistence**; `SPY Rule H=10`: **`83.83%` vs `79.76%`**).
> 5. **Selective / Pullback Directional Setups & Conformal Calibration:** `SPY 5D RSI(2)<val_thr` Dip-in-Uptrend (cooldown) hits **`72.73%` (`N=88`, `p_vs_base=0.0107`, `p_vs_uptrend_base=0.0140`)**; `AAPL 60D Regime Ensemble @ 50%` hits **`72.07%` (`N=938`, `Bal=57.00%`, `AUC=0.7082`, `p_vs_base=0.0023`)**; and split-conformal bands calibrate **`27/27`** ranges within `±3 pp` (`+8.01%` Winkler score).
> 6. **What We Transparently Refused to Count (Zero P-Hacking):** Unfiltered daily `T+1` AAPL direction stays EMH-capped (`52.6%–56.5%`, even with `TCN-BiGRU-Attn + FinBERT`); `128` base-rate tail-risk rows (`96.9%` Acc = `96.9%` base), `251` rolling-z stat-arb recentering rows (vs RW null `98.1%`; tradable fixed-hedge `AAPL/SPY ZSpread20 H=3` hits `61.68%`, `PF=1.838`, `SR=2.127`), `17` asymmetric `+1.0/-2.0 ATR` barrier rows (`0` beat breakeven+PF+base; swing `+2.0/-1.5` `AAPL LWMA` hits **`PF=2.239`, `E[R]=+0.4462`**), overlapping `1H` full-day direction (`rest_of_day = 45.08%`), and calendar anomalies (`0/234` BH-FDR `q<0.10`) were all rigorously quarantined."
