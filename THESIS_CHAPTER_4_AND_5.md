# CHAPTER 4
# RESULTS AND DISCUSSION

## 4.1 Introduction

This chapter presents the empirical evaluation of the proposed **StockSentinel** framework, which integrates domain-specific financial news sentiment from **ProsusAI FinBERT** with a stacked **Long Short-Term Memory (LSTM)** network for next-day Apple Inc. (`AAPL`) closing price and directional forecasting. Following the five-phase Software Development Life Cycle (SDLC) and verification-validation methodology established in Chapter 3, this chapter first reports the automated pipeline verification outcomes (Section 4.2), documents the critical Version 1 to Version 2 engineering refinement triggered by early diagnostic experiments (Section 4.3), evaluates the primary comparative benchmark across five models on an identical chronological test window alongside a dual-head (`ret_out` vs `dir_out`) architectural audit (Section 4.4), examines multi-seed statistical robustness across five independent random initializations (Section 4.5), reports multi-year leak-free walk-forward backtests and empirical proof of daily predictability limits under the Semi-Strong Efficient Market Hypothesis (Section 4.6), and validates the live terminal fixes resolving the stale `$91.20` prediction and live RSS/HTML news scraping (Section 4.7).

---

## 4.2 Dataset Summary and Pipeline Verification

The primary FinBERT-aligned dataset spans **1,131 daily trading sessions** of Apple Inc. (`AAPL`) from **4 January 2016 to 30 June 2020**, paired with **1,530 AAPL financial news headlines** extracted from the Benzinga/Kaggle Daily Financial News corpus and scored via `ProsusAI/finbert`. To eliminate look-ahead leakage completely, the aligned supervised dataset ($N = 1,022$ valid 60-day lookback sequences after indicator warm-up) was partitioned strictly chronologically into:

- **Training Set (70%):** 715 trading sessions
- **Validation Set (15%):** 153 trading sessions
- **Test Set (15%):** 154 trading sessions (**19 November 2019 to 30 June 2020**, encompassing both the late-2019 tech rally and the historic March 2020 COVID-19 market shock and recovery; empirical upward-day rate = **55.19%**).

In addition, for extended multi-regime walk-forward validation (Section 4.6), an extended OHLCV + cross-asset dataset (**Dataset B**, `2015-07-13` to `2026-12-18`, $N = 2,877$ supervised sessions with `SPY`, `QQQ`, `^VIX`, and `^TNX`) was compiled in `raw_data/prices/AAPL_ohlcv_extended.csv`. All automated verification checks specified in Table 3.5 passed prior to model training and evaluation, as summarised in Table 4.1.

### Table 4.1: Automated Verification Results Across Pipeline Stages

| Pipeline Stage | Verification Check | Observed Outcome | Status |
|---|---|---|---|
| Data Ingestion | OHLC Sanity & Non-Negative Volume | `low <= open, close <= high`; `Volume >= 0` across all 1,131 rows | **PASS** |
| News Alignment | 16:00 ET Cutoff & Weekend Roll-Forward | All 1,530 headlines mapped across 609 trading days (**382 weekend/holiday headlines recovered**) | **PASS** |
| Feature Engineering | Zero NaNs & Scale Invariance | 12 stationary dimensionless ratios + 8 FinBERT features finite after warm-up | **PASS** |
| FinBERT Scoring | Probability Calibration & Bounds | $P(\text{pos}) + P(\text{neu}) + P(\text{neg}) = 1.000$; daily score $\in [-1, +1]$ | **PASS** |
| Sequence Builder | Tensor Shape & No Look-Ahead | `X_base = (1022, 60, 12)`, `S_snap = (1022, 8)`; `target_date > session_date` for 100% of rows | **PASS** |
| Scaling & Split | Train-Only Scaler & Chronological Order | `RobustScaler` fit strictly on training rows; zero boundary overlap | **PASS** |

---

## 4.3 Iterative Engineering Refinement: From Version 1 to StockSentinel

As noted in Section 3.2, early implementation experiments revealed two severe structural flaws in the initial prototype (Version 1) that directly degraded forecasting accuracy:

1. **Out-of-Distribution (OOD) Price Scaling Saturation:** Version 1 fed 10 raw non-stationary USD price-level features (`Open`, `High`, `Low`, `Close`, `SMA_50`, `Bollinger Bands`) scaled with a train-only `MinMaxScaler` fitted on 2016–2019 prices (`$22–$56`). When evaluated on the 2019–2020 test set where AAPL rose to `$91`, test inputs fell far outside `[0, 1]`, saturating LSTM gates and producing `$9.83` baseline RMSE (`11.76%` MAPE) and `43.8%` directional accuracy — nearly five times worse than a naive No-Change benchmark (`$2.02` RMSE).
2. **Silent Loss of 25.0% of Financial News:** Version 1 merged daily FinBERT sentiment onto trading days via a calendar-date left join, silently discarding **382 of 1,530 scored headlines (25.0%, spanning 205 days)** published on weekends and US market holidays.

To resolve both defects without violating zero-leakage rules, **StockSentinel** introduced three targeted architectural improvements:
- **12 Scale-Invariant Stationary Features + Train-Only `RobustScaler`:** Replaced raw USD levels with dimensionless return and technical ratios (`log_return_1d`, `log_return_5d`, `hl_range`, `oc_return`, normalized `RSI_14`, price-normalized `MACD` and signal, Bollinger position and width, `close_vs_sma20`, `close_vs_sma50`, and `log_vol_z20`).
- **Plug-and-Play `tf.keras.layers.LSTM` Inside a Custom-Assembled Dual-Head Functional API Graph (`64 → 32`, `33,566` trainable params):** Uses standard library `tf.keras.layers.LSTM` cells (rather than custom-coded gate equations or a custom `Layer` subclass) inside a custom dual-branch Functional topology (`build_dual_head_lstm` in `src/train.py`). Head 1 (`ret_out`) predicts next-day log return in percentage points (`Huber(delta=2.0)`, weight `1.0`) reconstructed via $\hat{P}_{t+1} = P_t \cdot \exp(\text{clip}(\hat{r}_{t+1}/100, -0.15, 0.15))$; Head 2 (`dir_out`) predicts calibrated $P(\text{Up})$ under class-balanced `BinaryCrossentropy(label_smoothing=0.02)` (weight `0.6`) alongside a strongly regularized FinBERT fusion branch (`Dense(12, tanh) → Dropout(0.30) → Dense(8, tanh)`).
- **16:00 ET Cutoff-Aware Weekend Roll-Forward:** Maps non-trading-day and post-close headlines strictly forward to the next trading session, expanding news coverage from 549 to **609 trading days** (+382 recovered headlines) and adding causal 3-day/5-day sentiment EMAs and sentiment shock (`sent_delta`).

### Table 4.2: Impact of Version 1 to Version 2 Engineering Refinement (Test Set Comparison)

| Metric (AAPL Test Set) | Version 1 (Baseline) | Version 1 (Hybrid) | StockSentinel (Baseline) | StockSentinel (Hybrid) | Net Improvement (Version 1 → Version 2 Hybrid) |
|---|---:|---:|---:|---:|---:|
| **RMSE (USD)** | `$9.8323` | `$8.0034` | `$2.1003` | **`$2.0824`** | **-74.0% (`-$5.92`)** |
| **MAE (USD)** | `$8.8755` | `$7.1386` | `$1.4497` | **`$1.4298`** | **-80.0% (`-$5.71`)** |
| **MAPE (%)** | `11.76%` | `9.52%` | `2.0236%` | **`1.9977%`** | **-7.52 pp** |
| **Directional Accuracy (%)** | `43.79%` | `43.79%` | `53.25%` | **`55.84%`** | **+12.05 pp** |
| **Headlines Utilised** | 1,148 (75%) | 1,148 (75%) | 1,530 (100%) | **1,530 (100%)** | **+382 recovered** |

---

### Three-Version Engineering Progression (Version 1 → Version 2 → Version 3)

This project evolved across three distinct major engineering versions, each directly solving bottlenecks uncovered by rigorous empirical evaluation:

| Version | Core Architecture & Data Pipeline | Key Bottleneck Solved | Headline Verified Result |
| :--- | :--- | :--- | :--- |
| **Version 1** | Raw USD price scaling (`MinMaxScaler`, train-only 2016–2019), calendar-date headline join | Initial end-to-end prototype | `$9.83` RMSE (`11.76%` MAPE); OOD gate saturation; **382 weekend/holiday headlines dropped (25.0%)** |
| **Version 2** | 12 scale-invariant stationary ratios + train-only `RobustScaler` + log-return target + 16:00 ET weekend roll-forward; Dual-Head Keras LSTM (`64 → 32`) + ProsusAI FinBERT; live 140-session OHLCV + zero-API-key 7-source RSS/HTML news scraper; 13-fold walk-forward backtest (`N = 2,412` OOS days) | Eliminated OOD scaling error, dropped weekend news, stale `$91.20` 2020 anchor, and static fallback news | **`$2.0824` RMSE (`-78.8%`)**, **`1.9977%` MAPE**, **`55.84%` holdout DirAcc**; live `$337.76` quote + 12 real headlines; EMH proof |
| **Version 3** | Three leak-free accuracy extensions (Selective `T+1`, Purged Multi-Horizon `1D–40D`, Next-`5D` Volatility Regime) **plus** custom differentiable Keras `AlgorithmicGuidanceLayer` (`33,639` params, `max_gate_on_non_pattern = 0.0`) fusing causal Engulfing, SR/SBR/RBS/Trendlines, **Bollinger–LWMA Volatility-Envelope & Dynamic Channel Framework** (`BB(20,2)`, `LWMA(5/10)`, `EMA(50)`, phase-strided HTF), **Microstructure PA** (`FVG`, `BOS/CHoCH`, Liquidity Sweeps), and Intraday `4H → 1H` / `4H → H4` MTF + Tab 9 `<PAT>` | Moved beyond plug-and-play Keras layers, tested causal volatility-envelope & price-action rules without lookahead, and quantified where 60–70%+ accuracy genuinely exists | Selective **`68.57%`** holdout (`22.7%` cov) / **`58.20%`** WF+FinBERT (`33.6%` cov); **`5D` Vol Regime `64.93%` BalAcc / `0.7045` AUC / `R² = 0.2417`**; **Daily `LWMA(5/10) Envelope Pullback Re-Entry` `57.54%` DirAcc / `57.12%` BalAcc (`N=252`, `p=0.0098`)**; Dataset A `Rule-Guided (Envelope + PA)` **`55.22%` / `0.5923` AUC** (`p=0.0495`) |

---

## 4.4 Primary Comparative Benchmark and Ablation Study

All five models were evaluated on the exact same 154-session chronological test window (`2019-11-19` to `2020-06-30`, Seed 42). Table 4.3 presents the complete comparative evaluation, explicitly noting both the regression return-head direction (`ret_out > 0`, apples-to-apples across all five models) and the classification head (`dir_out >= val_thr`) for the dual-head LSTMs.

### Table 4.3: Quantitative Model Performance on Identical Test Set (`N = 154`, Seed 42)

| Model | RMSE (USD) | MAE (USD) | MAPE (%) | $R^2$ | DirAcc (`ret_out`) | BalAcc (`ret_out`) | DirAcc (`dir_out`) | ROC-AUC | % Up Pred (`ret`/`dir`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **LSTM + FinBERT (Proposed Hybrid)** | **`$2.0824`** | **`$1.4298`** | **`1.9977%`** | **`0.9293`** | **`55.84%`** | **`53.18%`** | `51.95%` (`thr=0.480`) | **`0.5506`** | `76.0%` / `55.2%` |
| **LSTM-Only (Baseline)** | `$2.1003` | `$1.4497` | `2.0236%` | `0.9280` | `53.25%` | `49.19%` | `55.19%` (`thr=0.505`) | `0.5487` | `89.0%` / `67.5%` |
| **SVR (RBF Baseline)** | `$2.1750` | `$1.5369` | `2.1292%` | `0.9228` | `54.55%` | `55.14%` | — | — | `44.8%` |
| **ARIMA (1,0,1) Baseline** | `$2.1001` | `$1.4431` | `2.0166%` | `0.9281` | `55.19%` | `50.00%` | — | — | `100.0%` |
| **No-Change Benchmark** | `$2.0983` | `$1.4453` | `2.0167%` | `0.9282` | `44.81%` | `50.00%` | — | — | `0.0%` |

*(Insert Figure 4.1: `results/AAPL_full_predictions.png` — AAPL Next-Day Closing Price: Actual vs Predicted across all models on the test set.)*  
*(Insert Figure 4.2: `results/confusion_matrices.png` — Side-by-side Confusion Matrices for Baseline LSTM-Only vs Proposed Hybrid LSTM + FinBERT.)*

### Key Ablation Findings (Hybrid LSTM + FinBERT vs. Baseline LSTM-Only)

1. **Superior Price-Level Accuracy — Beating the Random Walk:** The proposed **Hybrid LSTM + FinBERT** achieved the lowest **RMSE (`$2.0824`)**, lowest **MAE (`$1.4298`)**, lowest **MAPE (`1.9977%`, sub-2% error)**, and highest **$R^2$ (`0.9293`)** of every model evaluated — outperforming Baseline LSTM-Only (`-$0.0179` RMSE, `-$0.0199` MAE), SVR (`-$0.0926` RMSE), ARIMA (`-$0.0177` RMSE), and the stringent **No-Change random walk (`$2.0983` RMSE)**.
2. **Directional & Downside Sensitivity Gains (`ret_out` vs `dir_out` Reconciliation):** Evaluating reconstructed next-day price sign (`ret_out > 0`, matching Thesis Section 3.7.2), FinBERT sentiment improved **Directional Accuracy by `+2.59 pp`** (`55.84%` vs `53.25%`) and **Balanced Accuracy by `+3.99 pp`** (`53.18%` vs `49.19%`), lifting **ROC-AUC** (`0.5506` vs `0.5487`). Baseline LSTM-Only predicted upward movement on `89.0%` of sessions (`[[7, 62], [10, 75]]`), whereas Hybrid captured nearly **three times as many downward sessions (`19` vs `7`)** (`[[19, 50], [18, 67]]`). Under the separate `dir_out >= threshold` head, Hybrid recorded `51.95%` DirAcc (`51.42%` BalAcc, `[[32, 37], [37, 48]]`) vs Baseline's `55.19%` (`53.41%` BalAcc, `[[25, 44], [25, 60]]`), confirming why multi-fold walk-forward testing is essential before drawing directional conclusions from a single 154-day test split.
3. **Statistical Significance Test:** A paired Wilcoxon signed-rank test on per-session absolute USD errors between Baseline LSTM-Only and Hybrid LSTM + FinBERT yielded $W = 4945.0, \; p = 0.06512$ ($\alpha = 0.10$ borderline evidence).

---

## 4.5 Multi-Seed Statistical Robustness Audit

Because deep neural networks exhibit sensitivity to random weight initialisation, both LSTM architectures were re-trained independently across **five random seeds (`42, 7, 123, 2024, 555`)** using identical splits and hyperparameters. Table 4.4 summarises the 5-seed robustness results.

### Table 4.4: 5-Seed Robustness Comparison (Baseline LSTM-Only vs. Hybrid LSTM + FinBERT)

| Seed | Baseline RMSE ($) | Hybrid RMSE ($) | Baseline DirAcc (%) | Hybrid DirAcc (%) | Baseline BalAcc (%) | Hybrid BalAcc (%) | Baseline AUC | Hybrid AUC |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **42** | `$2.1003` | **`$2.0824`** | `53.25%` | **`55.84%`** | `49.19%` | **`53.18%`** | `0.5487` | **`0.5506`** |
| **7** | **`$2.0954`** | `$2.0980` | `53.25%` | `53.25%` | `48.78%` | **`49.46%`** | `0.4941` | **`0.5027`** |
| **123** | **`$2.0930`** | `$2.0947` | **`55.19%`** | `48.05%` | **`50.00%`** | `48.44%` | `0.5139` | **`0.5253`** |
| **2024** | `$2.0927` | **`$2.0889`** | `52.60%` | **`57.14%`** | `50.92%` | **`53.54%`** | `0.4854` | **`0.5342`** |
| **555** | `$2.0922` | **`$2.0908`** | **`54.55%`** | `53.90%` | **`52.28%`** | `50.73%` | **`0.6150`** | `0.5267` |
| **Mean ± SD** | `$2.0947 ± 0.0034` | **`$2.0910 ± 0.0059`** | `53.77 ± 1.06%` | `53.64 ± 3.48%` | `50.23 ± 1.41%` | **`51.07 ± 2.25%`** | `0.5314 ± 0.0527` | `0.5279 ± 0.0173` |

*(Insert Figure 4.3: `results/multiseed_robustness.png` — 5-Seed RMSE, Directional Accuracy, and Balanced Accuracy Comparison.)*

Across five independent initialisations, Hybrid achieved lower mean RMSE (`$2.0910` vs `$2.0947`), lower mean MAE (`$1.4394` vs `$1.4407`), higher mean Balanced Accuracy (`51.07%` vs `50.23%`), and beat Baseline on ROC-AUC in 4 of 5 seeds with three times lower AUC variance (`±0.0173` vs `±0.0527`). Paired t-tests across $n=5$ seeds ($p > 0.36$) confirm that daily headline sentiment supplies a modest, noisy edge rather than deterministic predictability.

---

## 4.6 Walk-Forward Backtests & Empirical Proof of Predictability Limits

To rigorously test whether out-of-sample next-day directional accuracy can be improved from ~55% to **60–70%** without data leakage, `src/walkforward.py` evaluated **15+ models** (keeping LSTM as the main model while testing BiLSTM+Attention, GRU-LSTM, regularized linear models, tree ensembles, and stacked ensembles) under strict **expanding chronological walk-forward cross-validation** across two datasets:
- **Dataset A (`Dataset_A_2016_2020_FinBERT`):** `2016-03-15` to `2020-06-30`, $N=1,081$ supervised rows, **6 folds** of 87 OOS sessions (**522 OOS sessions**, empirical Up base rate **`55.36%`**).
- **Dataset B (`Dataset_B_2016_2026_Extended`):** `2015-07-13` to `2026-12-18`, $N=2,877$ supervised rows enriched with 8 causal cross-asset signals (`SPY`, `QQQ`, `^VIX`, `^TNX`) and 12 enhanced volatility/gap/cyclical features, **7 folds** of 270 OOS sessions (**1,890 OOS sessions**, empirical Up base rate **`53.23%`**).

Every fold asserted strict temporal separation (`max(train_dates) < min(val_dates) < min(test_dates)`), train-only `RobustScaler`, and validation-only threshold calibration.

### Table 4.5: Leak-Free Expanding Walk-Forward OOS Results (Dataset A: 6 Folds, `N=522` | Dataset B: 7 Folds, `N=1,890`)

| Model | Dataset A DirAcc (%) | Dataset A BalAcc (%) | Dataset A `p_vs_maj` | Dataset B DirAcc (%) | Dataset B BalAcc (%) | Dataset B `p_vs_maj` | Dataset B PT `p` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Always-Up (Majority Base)** | `55.36%` | `50.00%` | `0.5182` | `53.23%` | `50.00%` | `0.5094` | `0.5000` |
| **RidgeClassifier** | `51.15%` | `50.23%` | `0.9760` | **`52.91%`** | **`51.92%`** | `0.6179` | `0.0400` |
| **Baseline LSTM-Only (`ret_out`)** | **`54.60%`** | **`52.97%`** | `0.6545` | `51.27%` | `49.46%` | `0.9580` | `0.7152` |
| **Improved GRU-LSTM (`dir_out`)** | `47.32%` | `49.01%` | `0.9999` | `51.53%` | `50.89%` | `0.9329` | `0.2146` |
| **ARIMA(1,0,1)** | `54.41%` | `49.76%` | `0.6863` | `51.01%` | `49.00%` | `0.9749` | `0.8668` |
| **LogisticRegression (L2)** | `52.49%` | `51.31%` | `0.9136` | `50.58%` | `50.17%` | `0.9900` | `0.4411` |
| **LogisticRegression (L1)** | `51.34%` | `51.02%` | `0.9706` | `50.63%` | `49.25%` | `0.9887` | `0.7637` |
| **Hybrid Ensemble (LSTM+HGB+LR)** | `49.81%` | `48.68%` | `0.9952` | `50.32%` | `49.42%` | `0.9947` | `0.6998` |
| **Baseline LSTM-Only (`dir_out`)** | `47.89%` | `49.12%` | `0.9997` | `49.52%` | `49.57%` | `0.9994` | `0.6445` |
| **Hybrid LSTM+FinBERT (`dir_out`)** | `50.96%` | `51.51%` | `0.9805` | — | — | — | — |
| **HistGradientBoosting** | `51.53%` | `50.07%` | `0.9642` | `49.10%` | `49.33%` | `0.9999` | `0.7191` |
| **ExtraTrees** | `50.19%` | `50.11%` | `0.9921` | `49.26%` | `49.50%` | `0.9997` | `0.6673` |
| **RandomForest** | `49.04%` | `48.95%` | `0.9984` | `48.89%` | `48.32%` | `0.9999` | `0.9309` |
| **Improved BiLSTM+Attn (`dir_out`)** | `49.04%` | `50.36%` | `0.9984` | `48.57%` | `48.84%` | `1.0000` | `0.8432` |
| **Prior-Day Persistence** | `48.28%` | `47.67%` | `0.9995` | `49.05%` | `48.84%` | `0.9999` | `0.8439` |
| **No-Change Benchmark** | `44.64%` | `50.00%` | `1.0000` | `46.77%` | `50.00%` | `1.0000` | `0.5000` |

*(Insert Figure 4.4: `results/walkforward_analysis.png` — Walk-Forward Model Comparison and Per-Fold OOS Stability on Dataset B.)*  
*(Insert Figure 4.5: `results/empirical_proof_snr.png` — Bayes Optimal Ceiling vs Daily $R^2$, ACF($r_t$) vs ACF($r_t^2$), and 120-Permutation Mutual Information Null.)*

### Rigorous Empirical Proof: Why 60–70% Daily OOS Accuracy Is Not Achievable Without Leakage

Across both Dataset A (`522` OOS sessions) and Dataset B (`1,890` OOS sessions), **zero models achieved 60–70% out-of-sample directional accuracy** (`gate_60_70_achieved = false`), and no learned model significantly beat the naive Always-Up drift baseline (`binom_p_vs_majority >= 0.6179` across all models). Four independent statistical tests persisted in `results/empirical_proof.json` explain why:

1. **Daily Return Signal-to-Noise Ratio (SNR) & Bayes Optimality Ceiling:** Daily AAPL log returns exhibit tiny positive drift ($\mu = +0.1156\%$/day in Dataset A; $+0.0866\%$/day in Dataset B) overwhelmed by daily volatility ($\sigma = 1.8149\%$ / $1.8142\%$), yielding **SNR $= |\mu|/\sigma = 0.06368$ (Dataset A) and $0.04772$ (Dataset B)**. Under Gaussian/Student-t innovations, the theoretical Bayes optimal directional accuracy at zero conditional mean predictability ($R^2_{\text{OOS}} = 0$) is **`52.54%`** (Dataset A) and **`51.90%`** (Dataset B), rising to only `53.80%` / `53.54%` even with strong daily return $R^2_{\text{OOS}} = 0.010$. Reaching **60%–70%** requires daily return $R^2_{\text{OOS}} \approx 0.06$ (`58.14%`/`58.03%`) to **`0.25` (`66.71%`/`66.65%`)** — impossible for public daily equity data under the Semi-Strong Efficient Market Hypothesis (Fama, 1970).
2. **Martingale & Random-Walk Tests (Lo-MacKinlay & Runs):** Heteroskedasticity-robust Lo-MacKinlay Variance Ratio tests for $q \in \{2, 5, 10, 20\}$ yield $p \in [0.9557, 0.9986]$ on Dataset A and $p \in [0.9781, 0.9903]$ on Dataset B; Wald-Wolfowitz Runs tests yield $p = 0.4939$ (Dataset A) and $p = 0.4553$ (Dataset B). Sequential up/down independence cannot be rejected.
3. **Volatility Clustering vs. Directional Unpredictability (Ljung-Box Q-Test):** While squared returns $r_t^2$ exhibit overwhelming autocorrelation ($Q_{20} = 911.737, \; p \approx 0.0$ in Dataset A; $Q_{20} = 1088.005, \; p \approx 0.0$ in Dataset B), confirming strong GARCH-style volatility clustering, conditional mean direction remains dominated by unpredictable news innovations.
4. **120-Permutation Mutual Information Null & Leakage Pitfall Demonstration:** Across 120 label-shuffled permutations, **0 out of 20–28 features** exceeded the 95th-percentile max-null Mutual Information threshold (`observed_max_mi = 0.0320 < 0.04687` on Dataset A; `0.02084 < 0.02955` on Dataset B), and real out-of-sample Logistic accuracy (`55.56%` / `53.42%`) fell inside the shuffled-label 95th-percentile OOS control (`57.10%` / `54.47%`). Furthermore, reproducing common literature leakage bugs on the same data artificially inflated metrics to **`R² = 0.9957 / 0.9991`** (evaluating raw USD price levels via naive persistence) and **`66.20% / 61.91%`** (random train/test shuffling on overlapping 5-day return horizons), proving why 80–95% claims in un-audited studies stem from leakage or non-stationary level $R^2$.

---

### Why 65%+ Daily Directional Accuracy Is Mathematically Unfeasible (Regular LSTM, Deep Variants & Ensembles)

A central research question of this thesis is whether **65%+ out-of-sample next-day (`T+1`) directional accuracy** can be achieved on daily AAPL closing prices by upgrading a regular LSTM, adding attention/GRU layers, switching to gradient-boosted trees, or ensembling models together. The answer—established both **analytically** and **empirically**—is **no, not without data leakage**:

1. **Gaussian Bayes-Optimal Accuracy Ceiling:** Under a near-random-walk daily log-return process $r_{t+1} = \mu + \varepsilon_{t+1}$ with $\varepsilon_{t+1} \sim \mathcal{N}(0, \sigma^2)$, the highest accuracy any mathematically possible classifier can attain is bounded by $P_{\text{Bayes}} = \Phi(|\mu|/\sigma)$:
   - **Dataset A (2016–2020):** $\mu = +0.1156\%$, $\sigma = 1.8149\% \implies \text{SNR} = 0.06368 \implies P_{\text{Bayes}} = \mathbf{52.54\%}$.
   - **Dataset B (2015–2026):** $\mu = +0.0866\%$, $\sigma = 1.8142\% \implies \text{SNR} = 0.04772 \implies P_{\text{Bayes}} = \mathbf{51.90\%}$.
2. **Prohibitive $R^2_{\text{OOS}}$ Requirement for 65%+:** Incorporating a predictive signal explaining fraction $R^2_{\text{OOS}}$ of daily return variance raises the theoretical ceiling monotonically. Our calibrated simulation (`results/empirical_proof.json`) shows that even an extraordinary daily $R^2_{\text{OOS}} = 0.060$ (`6%` daily variance explained) yields only **`58.14%`** (Dataset A) / **`58.03%`** (Dataset B). Reaching **`65%–67%`** requires **$R^2_{\text{OOS}} \approx 0.20\text{--}0.25$** (`66.65%` at $R^2 = 0.25$). On a liquid mega-cap equity like AAPL (`~$3T+` market cap), sustaining `65%` daily accuracy would produce an annualized Sharpe ratio exceeding **`4.0–5.0`**, far surpassing top institutional quantitative funds equipped with proprietary order-book and alternative data.
3. **Why Ensembling Cannot Escape the Ceiling:** Ensembling (averaging, bagging, boosting, or stacking) reduces *estimation variance* when individual learners possess independent positive edge ($\text{acc}_i > 50\% + \delta$). When all base learners (`LSTM`, `BiLSTM-Attention`, `GRU-LSTM`, `LogisticRegression`, `Ridge`, `RandomForest`, `ExtraTrees`, `HistGradientBoosting`, `ARIMA`) operate on public features whose conditional mean mutual information sits inside the permutation null, ensembling merely shrinks predictions toward the noise floor / majority drift. Empirically, our inner-validation-weighted **Hybrid Ensemble** scored **`49.81%`** (Dataset A) and **`50.32%`** (Dataset B)—confirming the ceiling is *information-theoretic*, not architectural.
4. **Convergent Evidence Across Five Independent Tests:** Lo–MacKinlay Variance Ratio ($p > 0.95$), Wald–Wolfowitz Runs ($p = 0.4939$ / $0.4553$), Ljung–Box mean vs squared-return volatility clustering ($r_t^2 \; p \approx 0.0$), 120-permutation Mutual Information null (`0` features beat 95th-pct max null `0.04687` / `0.02955`), and replicated literature leakage bugs (`R² = 0.9991` raw-level persistence; `66.20%` shuffled overlapping 5-day RF) all agree.

---

## 4.7 Live Interactive Terminal Validation & Bug Fixes (R2 + R3)

To fulfill Functional Requirement FR7 and resolve two critical production defects identified during system verification, the Bloomberg-inspired **Gradio 5 + Plotly** terminal (`src/dashboard.py`, `src/data_collection.py`, `src/bloomberg_quant.py`) was upgraded and verified:
- **R3 — Stale `$91.20` Tomorrow-Price Prediction Fix:** Previously, startup initialized `latest_close = 91.20` from the `2020-06-30` end of `processed_data/AAPL_features.csv` and passed the stale April–June 2020 60-day window (with artificially rescaled 2020 closes in the trajectory plot) into `predict_tomorrow()`. `fetch_recent_ohlcv` now pulls a live 1-year OHLCV window (`yfinance` $\rightarrow$ Yahoo Chart v8 $\rightarrow$ Stooq CSV), storing `live_merged_df` in `gr.State`, initializing all 8 `SENTIMENT_FEATURES` cleanly, plotting real unscaled recent 60D closes, and displaying an explicit `[OFFLINE STALE DATA: YYYY-MM-DD]` warning if offline. Because Version 2 uses 12 scale-invariant stationary features, the model generalizes cleanly to current AAPL market levels (`$230+`/`$270+`) via $\hat{P}_{t+1} = P_{\text{live}} \exp(\hat{r}/100)$.
- **R2 — Live Zero-API-Key Financial News Scraping:** Replaced the fragile `yf.Ticker.news` + silent `SAMPLE_BULLISH` fallback with `fetch_live_financial_news`, cascading across **Yahoo Finance RSS**, **Google News RSS**, **MarketWatch RSS**, **CNBC RSS**, **Finviz HTML**, **NASDAQ RSS**, and **GDELT DOC 2.0** without API keys. Static scenario buttons remain explicitly labeled **`WHAT-IF`** presets, never posing as live news.

---

## 4.8 Honest Accuracy Extensions: Selective T+1, Multi-Horizon Trend & Volatility Regime

To investigate whether **60–70%+** out-of-sample accuracy is legitimately achievable *without* data leakage by reframing the prediction target rather than chasing noise on unfiltered daily return signs, three strictly leak-free extensions were implemented in `src/advanced_targets.py` (`results/advanced_targets_metrics.json`, `results/advanced_targets_summary.png`):

1. **Option 1 — High-Confidence Selective Prediction (`T+1`, Abstain on Low-Conviction Days):**
   - **Option 1A (FYP Holdout, `N = 154`, Hybrid LSTM+FinBERT `dir_out`, threshold $\tau_{\text{val}} = 0.48$):** Calibrating conviction cutoffs $|p_{\text{up}} - \tau_{\text{val}}|$ strictly on `X_val` and freezing them for `X_test` lifts accuracy from **`51.95%`** (100% coverage, `N = 154`, `p = 0.3436`) to **`59.02%`** (39.6% coverage, `N = 61`, `p = 0.1000`), **`68.57%` DirAcc / `68.59%` BalAcc** at 22.7% coverage (`N = 35`, `p = 0.0205`), and **`66.67%` DirAcc / `66.67%` BalAcc** at 15.6% coverage (`N = 24`, `p = 0.0758`).
   - **Option 1B (Multi-Year Walk-Forward Sanity Check):** Across **6 folds with FinBERT** (Dataset A, `N = 562`), selective filtering lifts the calibrated ensemble from **`51.25%`** (`100%` cov, `p = 0.2917`) to **`54.81%`** (`61.0%` cov, `p = 0.0419`) and **`58.20%` DirAcc / `58.51%` BalAcc** (`33.6%` cov, `N = 189`, **`p = 0.0144`**). Across **7 folds without FinBERT** (Dataset B price-only, `N = 1,958`), selective accuracy peaks at only **`52.49%`** (`32.8%` cov, `p = 0.1106`) — confirming that **news-sentiment conviction carries genuine tail signal, whereas price-only technicals remain bounded by EMH**.

2. **Option 2 — Multi-Horizon Trend Direction (`H ∈ {1, 5, 10, 20, 40}` Trading Days, Strictly Purged):**
   - Across 7 expanding chronological folds on Dataset B (`N = 1,820` OOS days per horizon) with mandatory horizon purging (`max(train_target_idx) <= min(val_idx)` and `max(val_target_idx) <= min(test_idx)`), empirical drift SNR rises **7×** from **`0.045`** (`1D`) to **`0.105`** (`5D`), **`0.153`** (`10D`), **`0.220`** (`20D`), and **`0.323`** (`40D`).
   - Consequently, the **`Always-Up (Drift)`** benchmark climbs from **`53.57%`** (`1D`) → **`58.02%`** (`5D`) → **`61.21%`** (`10D`) → **`63.96%`** (`20D`) → **`64.01%`** (`40D`), demonstrating that raw accuracy above 60% at monthly horizons reflects secular upward equity drift rather than market-timing skill. Balanced-accuracy-calibrated models (`LSTM-Trend`, `Hybrid Ensemble`) remain near **`47%–52%` Balanced Accuracy**, underscoring why reporting Balanced Accuracy alongside raw `DirAcc` is mandatory.

3. **Option 3 — Volatility / Big-Move Risk Regime (`3A: H=1D`, `3B: H=5D`, Causal HAR-RV + LSTM):**
   - In sharp contrast to return direction, squared returns exhibit massive autocorrelation ($r_t^2$ Ljung-Box $p \approx 0$). Adding strictly causal HAR-RV, Parkinson high-low range volatility, EWMA volatility, and raw VIX (with binary high/low threshold computed **strictly from each fold's training median**) unlocks **genuine, leak-free 62–70%+ predictive power** on Next-5-Day volatility regimes (`N = 1,820`, 7 purged folds):
     - **`Always-Majority` (train-fold mode):** `37.86%` Acc / `50.00%` BalAcc (regime shift: calm 2015–2019 train vs. higher-vol 2020–2026 test).
     - **`HAR-RV Persistence`:** **`64.40%` Acc** / `62.22%` BalAcc / `0.6583` ROC-AUC (`NonOverlap Acc = 64.01%`).
     - **`LogisticRegression (L2)`:** `61.92%` Acc / `63.72%` BalAcc / **`0.7045` ROC-AUC** (`NonOverlap Acc = 61.26%`).
     - **`LSTM-VolRegime (32→16)`:** `62.53%` Acc / **`64.04%` BalAcc** / `0.6774` ROC-AUC (`NonOverlap Acc = 63.19%`).
     - **`Hybrid Ensemble (LSTM+LR+HGB)`:** **`63.46%` Acc / `64.93%` BalAcc / `0.6912` ROC-AUC** (`NonOverlap Acc = 62.36%`).
     - **Continuous Log-Volatility Regression (`HAR-RV`):** **`R²_OOS = 0.2417`**, Spearman **`r = 0.4720`** (Ridge all-features: `R²_OOS = 0.1632`, `r = 0.4139`).
   - On Task 3A (`H = 1D` next-day big-move regime), `LogisticRegression` reaches `56.84%` BalAcc / `0.6238` ROC-AUC and `Hybrid Ensemble` reaches `0.6248` ROC-AUC (vs. `44.45%` Acc / `50.00%` BalAcc majority baseline).

| Extension Task | Scope / Model | OOS Accuracy | Balanced Acc | ROC-AUC | Key Finding |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Opt 1A: Selective `T+1`** | Hybrid Holdout (`22.7%` cov, `N=35`) | **68.57%** | **68.59%** | 0.6546 | `p = 0.0205` vs 50% (val-calibrated) |
| **Opt 1B: Selective `T+1` (A)** | WF + FinBERT (`33.6%` cov, `N=189`) | **58.20%** | **58.51%** | 0.5489 | `p = 0.0144` vs 50% across 6 folds |
| **Opt 1B: Selective `T+1` (B)** | WF Price-Only (`32.8%` cov, `N=642`) | 52.49% | 51.15% | — | No FinBERT → decays near EMH ceiling |
| **Opt 2: Multi-Horizon `40D`** | Always-Up Drift (Dataset B, purged) | **64.01%** | 50.00% | — | SNR rises 7× (`0.045 → 0.323`) |
| **Opt 2: Multi-Horizon `40D`** | Hybrid Ensemble (Dataset B, purged) | 46.87% | 47.74% | — | Timing alpha absent once drift removed |
| **Opt 3B: `5D` Vol Regime** | Always-Majority (train-fold mode) | 37.86% | 50.00% | — | Regime shift defeats naive baseline |
| **Opt 3B: `5D` Vol Regime** | HAR-RV Persistence (`N=1,820`) | **64.40%** | 62.22% | 0.6583 | Continuous log-vol **`R² = 0.2417`** |
| **Opt 3B: `5D` Vol Regime** | `LogisticRegression (L2)` (`N=1,820`) | 61.92% | 63.72% | **0.7045** | Strongest ranking separation |
| **Opt 3B: `5D` Vol Regime** | `LSTM-VolRegime (32→16)` (`N=1,820`) | 62.53% | 64.04% | 0.6774 | Non-overlap Acc `63.19%` |
| **Opt 3B: `5D` Vol Regime** | **Hybrid Ensemble** (`N=1,820`) | **63.46%** | **64.93%** | **0.6912** | **+14.9 pp BalAcc over baseline** |

---

## 4.9 Neuro-Symbolic Candlestick-Guided LSTM (Daily T+1, Intraday 4H→1H & 4H→H4 MTF, and SR/SBR/RBS/Trendlines)

While Section 4.3 documented that the core `build_dual_head_lstm` model uses standard plug-and-play `tf.keras.layers.LSTM` layers inside a custom Functional API graph, a key architectural question for applied quantitative modeling is whether **domain-specific price-action rules** — specifically stock-gap-aware Candlestick Engulfing patterns and structural Support, Resistance, Support-Becomes-Resistance (SBR), Resistance-Becomes-Support (RBS), and Trendline setups — can be fused *inside* the neural network rather than appended as unstructured input columns. To investigate this rigorously without look-ahead leakage, `src/candlestick_rules.py` and `src/rule_guided_lstm.py` implement a **Neuro-Symbolic Rule-Guided Dual-Head LSTM**, complemented by an independent causal grid study in `src/sr_pattern_study.py`.

### Custom Differentiable `AlgorithmicGuidanceLayer` with Hard Zero-Fallback

Moving beyond purely plug-and-play Keras layers, `AlgorithmicGuidanceLayer(tf.keras.layers.Layer)` (registered via `@tf.keras.utils.register_keras_serializable(package="StockSentinel")` and saved/reloaded in `saved_models/AAPL_rule_guided_lstm.keras`, **`33,615` trainable parameters**) embeds algorithmic trading rules directly inside the forward pass and backpropagation graph:

$$g_{\text{raw}} = g_{\max} \cdot \sigma\!\left([h_{\text{context}},\, r_t]\, W_g + b_g\right), \qquad g_t = g_{\text{raw}} \cdot m_t, \qquad s_t = r_t^{\top} w_{\text{rule}}$$

$$\hat{z}_{\text{guided}} = (1 - g_t)\, \hat{z}_{\text{neural}} + g_t\, s_t, \qquad \hat{r}_{\text{guided}} = \hat{r}_{\text{neural}} + \alpha\, g_t \tanh(s_t), \qquad \hat{p}_{\text{guided}} = \sigma(\hat{z}_{\text{guided}})$$

where $g_{\max} = 0.50$, $\alpha = 0.35$, $h_{\text{context}}$ is the fused LSTM hidden state, $r_t$ is the causal algorithmic rule vector (`12` Daily features or `14` Intraday MTF features), $w_{\text{rule}}$ is an $L_2$-regularized vector of **learnable per-pattern trust weights**, and $m_t \in \{0, 1\}$ is the binary `has_pattern_mask`. Critically, whenever no candlestick or structural rule fires ($m_t = 0$), $g_t = 0$ identically — guaranteeing an **exact mathematical zero-fallback** (`max_gate_on_non_pattern == 0.0` verified across the holdout `.keras` model and every walk-forward fold) so the network falls back bit-for-bit to the baseline LSTM rather than injecting noise on quiet bars.

### Strictly Causal Engulfing & SR/SBR/RBS/Trendline Detectors

All symbolic detectors in `src/candlestick_rules.py` enforce zero look-ahead bias (verified via prefix-invariance perturbation tests where mutating bar $t+1$ by $2\times$ produces `max_abs_diff == 0.0` for all bars $\le t$):

1. **Stock-Gap-Aware Engulfing (`detect_engulfing`):** Because US equities experience overnight gaps between $C_{t-1}$ and $O_t$ (unlike continuous 24/7 FX), a strict textbook wrap ($O_t \le C_{t-1}$ and $C_t \ge O_{t-1}$) misses valid equity engulfings. `detect_engulfing` requires an opposite-color prior candle ($C_{t-1} < O_{t-1}$ for bullish; $C_{t-1} > O_{t-1}$ for bearish), a decisive engulfing close beyond the prior open ($C_t > O_{t-1}$ for bullish; $C_t < O_{t-1}$ for bearish), and low/open wrapping of the prior close, while strictly rejecting same-direction continuation bars.
2. **Causal Pivot Support, Resistance, SBR, RBS & Trendlines (`detect_sr_sbr_rbs_trendlines`):** Swing highs and lows at bar $p = t - k$ ($k = 3$) are confirmed *only* at bar $t$ using `[p - k .. p + k]` so no bar $> t$ is ever inspected. Active confirmed levels (`max_zones = 6`, `lookback_bars = 90`, tolerance `0.60%` daily / `0.35%` intraday 1H) generate four causal structural signals: `sr_support_bounce` ($+1$), `sr_resist_reject` ($-1$), `sbr_rbs_flip_sig` ($+1$ on **RBS** when broken prior Resistance holds on retest as Support; $-1$ on **SBR** when broken prior Support rejects on retest as Resistance), and `trendline_sig` ($\pm 1$ on causal rising pivot-low / falling pivot-high trendlines).
3. **Causal Rolling Multi-Timeframe Construction (`compute_intraday_mtf_features`):** Using 730 days of regular-session AAPL 1H bars (`raw_data/prices/AAPL_1h_730d.csv`, `5,081` raw bars, `5,032` supervised bars from `2024-02-02` to `2026-12-18`), synthetic causal 4-hour (`H4`) candles are aggregated strictly from `[t-3 .. t]` vs. the immediately preceding non-overlapping 4-bar candle `[t-7 .. t-4]`, evaluated on both **Next-1H Same-Day transitions** (strictly separating overnight gaps) and **Next-H4 Follow-Through** (`Close[t+4] > Close[t]` under strict `horizon = 4` purging plus non-overlapping `step = 4` sampling).

### Empirical Results: Daily T+1 (Option A) vs. Intraday 4H→1H & 4H→H4 (Option B)

Table 4.7 summarises the complete ablation across Option A1 (Keras `.keras` holdout), Option A2 (Dataset A + FinBERT, 7 folds, `N = 562`), Option A3 (Dataset B 2015–2026, 7 folds, `N = 1,820`), Option B1 (`4H -> 1H` same-day `N = 2,739` vs. overnight `N = 459`), and Option B2 (`4H -> H4` purged `N = 3,198` and strictly non-overlapping `step = 4`, `N = 804`), verified directly from `results/candlestick_guided_metrics.json`.

### Table 4.7: Neuro-Symbolic Candlestick & SR/SBR/RBS/Trendline Guided LSTM Ablation Results

| Evaluation Track | Model / Subset | N (Cov %) | DirAcc (%) | BalAcc (%) | ROC-AUC | `p_vs_50` | Key Finding |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Opt A1: Holdout Keras** | `Rule-Guided LSTM` (All / SR Bars) | 154 / 32 (20.8%) | 47.40 / **50.00** | 45.94 / 41.67 | 0.5260 / **0.5417** | 0.7658 / 0.5700 | `max_gate_non_pat = 0.0`, `mean_gate = 0.1688` |
| **Opt A2: Daily Dataset A** | Always-Up (Base, 7 WF folds) | 562 (100%) | 55.52 | 50.00 | — | 0.0050 | FinBERT-aligned 2016–2020 drift |
| **Opt A2: Daily Dataset A** | Baseline LSTM (No Rules) | 562 (100%) | 53.02 | 52.49 | 0.5550 | 0.0819 | Pure neural baseline |
| **Opt A2: Daily Dataset A** | **Rule-Guided LSTM (All Bars)** | 562 (100%) | **55.34** | **54.41** | 0.5382 | **0.0064** | **+2.32 pp DirAcc / +1.92 pp BalAcc vs Baseline** |
| **Opt A2: Daily Dataset A** | **Rule-Guided LSTM (SR/TL Bars)** | 125 (22.2%) | **60.00** | **55.18** | **0.5622** | **0.0157** | Highest Daily neuro-symbolic subset |
| **Opt A3: Daily Dataset B** | Always-Up (Base, 7 WF folds) | 1,820 (100%) | 53.57 | 50.00 | — | 0.0012 | 2015–2026 secular drift |
| **Opt A3: Daily Dataset B** | Bullish / Bearish Engulfing Only | 116 / 121 | **60.34** / 43.80 | 50.00 / 50.00 | — | **0.0161** / 0.9273 | Bull aligns with drift; Bear fights drift |
| **Opt A3: Daily Dataset B** | SR/SBR/RBS/Trendline Only | 383 (21.0%) | 51.70 | 51.46 | 0.5055 | 0.2699 | Combined structural rules near EMH bound |
| **Opt A3: Daily Dataset B** | Baseline LSTM / Rule-Guided (All) | 1,820 (100%) | 49.84 / 48.68 | 50.47 / 49.40 | 0.4994 / 0.4882 | 0.5652 / 0.8746 | No unfiltered Daily edge without news |
| **Opt A3: Daily Dataset B** | Rule-Guided (SR/TL) / Confluence | 383 / 356 | **51.70** / 50.84 | **52.21** / 51.38 | **0.5123** / 0.5111 | 0.2699 / 0.3955 | +1.74 pp BalAcc on SR/TL vs Baseline |
| **Opt B1: 4H→1H Same-Day** | Always-Up (Same-Day 1H Base) | 2,739 (100%) | 49.62 | 50.00 | — | 0.6629 | Overnight drift removed (`N_ov = 459`, 52.72%) |
| **Opt B1: 4H→1H Same-Day** | H4 Engulfing Only (Bull / Bear) | 650 (23.7%) | 48.77 (45.3 / 52.4) | 48.83 | 0.4883 | 0.7475 | Raw H4 Engulfing alone lacks 1H follow-through |
| **Opt B1: 4H→1H Same-Day** | SR/SBR/RBS/Trendline Only | 983 (35.9%) | 49.75 | 49.74 | 0.4894 | 0.5759 | Raw structural rules alone near 50% |
| **Opt B1: 4H→1H Same-Day** | Baseline 1H LSTM (No Rules) | 2,739 (100%) | 51.48 | 51.46 | 0.5110 | 0.0632 | `p_vs_base = 0.0268` |
| **Opt B1: 4H→1H Same-Day** | **Rule-Guided 4H→1H LSTM (All)** | 2,739 (100%) | **52.35** | **52.22** | 0.5086 | **0.0072** | **`p_vs_base = 0.0022` (+0.87 pp over Baseline)** |
| **Opt B1: 4H→1H Same-Day** | **Rule-Guided (H4 Eng / SR-TL)** | 650 / 983 | **52.46** / **52.39** | 50.90 / **52.33** | 0.4737 / **0.5130** | 0.1120 / 0.0711 | SR/TL `p_vs_base = 0.0438`; Confluence 51.07% |
| **Opt B1: 4H→1H Overnight** | Baseline / Rule-Guided Overnight | 459 (100%) | 50.54 / 47.28 | 50.77 / 48.24 | 0.4811 / 0.4620 | 0.4260 / 0.8876 | Overnight news gaps break intraday candle rules |
| **Opt B2: 4H→H4 Purged** | Always-Up / Baseline H4 LSTM | 3,198 (100%) | 53.50 / 50.47 | 50.00 / 51.03 | — / 0.4884 | <0.0001 / 0.3040 | Strict `horizon = 4` purged 6-fold CV |
| **Opt B2: 4H→H4 Purged** | H4 Engulf Combined / SR-TL Only | 719 / 1,159 | 46.59 / 47.89 | 46.52 / 47.89 | 0.4652 / 0.4768 | 0.9689 / 0.9291 | Raw H4 Engulf fades (`Bull 51.9%`, `Bear 41.2%`) |
| **Opt B2: 4H→H4 Purged** | Rule-Guided (All / H4 Eng / SR-TL) | 3,198 / 719 / 1,159 | 47.75 / 49.79 / 49.96 | 48.97 / **51.76** / 50.30 | 0.4943 / **0.5210** / 0.4805 | 0.9948 / 0.5593 / 0.5234 | Confluence-Only 45.62% (`N = 914`) |
| **Opt B2: 4H→H4 Step=4** | Always-Up / Baseline H4 LSTM | 804 (100%) | 52.99 / 50.50 | 50.00 / 50.90 | — / 0.5079 | 0.0487 / 0.4025 | Strictly non-overlapping 4H bars |
| **Opt B2: 4H→H4 Step=4** | H4 Engulf Only / SR-TL Only | 190 / 284 | 42.63 / 42.96 | 42.71 / 42.83 | 0.4271 / 0.4487 | 0.9824 / 0.9926 | Significant 4H contrarian mean-reversion |
| **Opt B2: 4H→H4 Step=4** | **Rule-Guided (H4 Eng / SR-TL)** | 190 / 284 | **54.21** / **55.99** | **55.80** / **55.66** | **0.5666** / 0.5191 | 0.1382 / **0.0250** | **+5.49 pp DirAcc / +4.76 pp BalAcc over Baseline** |

### 4.9.1 Bollinger–LWMA Volatility-Envelope & Microstructure Price-Action Integration

To extend `AlgorithmicGuidanceLayer` beyond candlestick reversals and static horizontal zones, the symbolic rule vector was expanded from `12/14` to **`24` strictly causal features** (`saved_models/AAPL_rule_guided_lstm.keras`, **`33,639` trainable parameters**, exact `max_gate_on_non_pattern == 0.0`) incorporating two institutional quantitative frameworks implemented in `src/candlestick_rules.py`:

1. **Bollinger–LWMA Volatility-Envelope & Dynamic Channel Framework (`compute_envelope_channel_features` & `compute_strided_htf_envelope`):** Pairs Bollinger Bands `(20, 2, ddof=0)` with Linear Weighted Moving Average dynamic channels (`LWMA(5/10)` High and Low) and an `EMA(50)` macro-regime filter. The strictly causal state machine tracks the full price-expansion and pullback lifecycle: *Volatility-Band Overextension* (`env_overextension_sig`), *Mean-Reversion Pullback Checkpoint* (`env_mean_reversion_hit`), *Post-Extension Momentum Depletion* (`env_momentum_depletion_sig`), *Mid-Envelope Directional Cross* (`env_mid_cross_sig`), *Outer-Band Momentum Breakout* (`env_band_breakout_sig`), and *LWMA(5/10) Dynamic Channel Pullback Re-Entry* (`env_pullback_reentry_sig`). Higher-timeframe context (`W1` stride=5, `MN` stride=21 on Daily; `H4` stride=4 on 1H) is computed via **phase-interleaved non-overlapping synthetic sub-series** so zero overlapping rolling look-ahead occurs (verified `max_abs_diff == 0.0` under $2\times$ future bar perturbation). Always-on macro regime flags (`env_ema50_regime`, `w1_env_bias`, `mn_env_bias`, `h4_env_ema50_regime`) are strictly excluded from `has_pattern_mask` to preserve exact mathematical zero-fallback.
2. **Microstructure Price Action (`detect_price_action_structure`):** Computes causal 3-candle **Fair Value Gap (FVG)** imbalance mitigation (`fvg_fill_sig`), confirmed-pivot **Break of Structure / Change of Character** (`bos_choch_sig`), and **Liquidity Sweep** wick reclamations (`liq_sweep_sig`).

#### Updated Empirical Results (24-Feature Expanded `AlgorithmicGuidanceLayer`)

Re-running the full leak-free walk-forward suite (`src/rule_guided_lstm.py`, `results/candlestick_guided_metrics.json`) revealed a clear **horizon-dependent dichotomy**:

| Evaluation Track | Model / Subset | N (Cov %) | DirAcc (%) | BalAcc (%) | ROC-AUC | `p_vs_50` | Key Finding |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Opt A1: Holdout Keras** | `LWMA(5/10) Pullback Re-Entry Only` | 19 (12.3%) | **57.89** | **58.33** | **0.5611** | 0.3238 | `33,639` params, `max_gate_non_pat = 0.0` |
| **Opt A1: Holdout Keras** | `Rule-Guided (All / Engulfing)` | 154 / 18 | 50.65 / **55.56** | 47.93 / 44.62 | 0.4827 / 0.2769 | 0.4679 / 0.4073 | `mean_gate = 0.2110` on active bars |
| **Opt A2: Daily Dataset A** | Baseline LSTM (No Rules) | 562 (100%) | 53.02 | 53.48 | 0.5668 | 0.0819 | 2016–2020 + FinBERT baseline |
| **Opt A2: Daily Dataset A** | **RG LSTM (`Envelope Pullback Bars`)** | 71 (12.6%) | **56.34** | **54.15** | **0.5902** | 0.1712 | +3.32 pp DirAcc, +0.0234 AUC vs Baseline |
| **Opt A2: Daily Dataset A** | **RG LSTM (`Envelope + PA Bars`)** | 268 (47.7%) | **55.22** | **53.82** | **0.5923** | **0.0495** | Statistically significant (`p < 0.05`) |
| **Opt A3: Daily Dataset B** | Always-Up / Baseline LSTM | 1,820 (100%) | 53.57 / 50.71 | 50.00 / 50.36 | — / — | 0.0012 / 0.2789 | 2015–2026 secular drift benchmark |
| **Opt A3: Daily Dataset B** | **`LWMA(5/10) Pullback Re-Entry Only`** | 252 (13.9%) | **57.54** | **57.12** | — | **0.0098** | **+3.97 pp vs Always-Up; +6.83 pp vs Baseline** |
| **Opt A3: Daily Dataset B** | `Volatility-Envelope Regime Setups` | 643 (35.3%) | 53.19 | 53.03 | — | 0.0573 | Broad lifecycle coverage |
| **Opt A3: Daily Dataset B** | `Cascaded MTF Envelope Alignment` | 179 (9.8%) | **54.75** | 48.68 | — | 0.1158 | MN/W1 → D1 directional filter |
| **Opt A3: Daily Dataset B** | `Microstructure PA (FVG/BOS/Sweep)` | 409 (22.5%) | 50.86 | 50.50 | — | 0.3834 | Near EMH bound standalone |
| **Opt B1: 4H→1H Same-Day** | Baseline / RG LSTM (`All Same-Day`) | 2,739 (100%) | **51.48** / 51.11 | **51.46** / 50.98 | — | 0.0632 / 0.1258 | Overnight gaps (`N=459`): RG 48.80% |
| **Opt B1: 4H→1H Same-Day** | `LWMA(5/10) Pullback Re-Entry Only` | 296 (10.8%) | 44.93 | 45.37 | — | 0.9643 | Intraday mean-reversion flips continuation |
| **Opt B2: 4H→H4 Purged** | `Microstructure PA (FVG/BOS/Sweep)` | 732 (22.9%) | **51.78** | **51.74** | — | 0.1777 | Best standalone 4H structural subset |
| **Opt B2: 4H→H4 Step=4** | `LWMA(5/10) Pullback` / RG `H4 Engulf` | 72 / 190 | 43.06 / 50.53 | 43.10 / **51.96** | — | 0.9027 / 0.4711 | Strictly non-overlapping 4H evaluation |

Across all 7 Daily Dataset B walk-forward folds, **`AlgorithmicGuidanceLayer`** learned the highest weights for **`env_pullback_reentry_sig` (`+0.3205`)**, **`env_mtf_align_sig` (`+0.3039`)**, **`env_mid_cross_sig` (`+0.2595`)**, **`env_band_breakout_sig` (`+0.2493`)**, **`sbr_rbs_flip_sig` (`+0.2329`)**, **`engulfing_sig` (`+0.2189`)**, and **`bos_choch_sig` (`+0.2168`)**. Crucially, unlike `Bullish Engulfing` (`60.34%` DirAcc but only `50.00%` BalAcc because it rides upward drift), **`LWMA(5/10) Envelope Pullback Re-Entry`** achieved **`57.54%` DirAcc AND `57.12%` Balanced Accuracy** (`p = 0.0098`) across 252 long and short Daily trades — confirming genuine bilateral timing value on Daily bars while honestly documenting intraday mean-reversion (`43%–45%`) on shorter 1H/4H horizons.

*(Insert Figure 4.7: `results/candlestick_guided_summary.png` — Neuro-Symbolic Volatility-Envelope, Microstructure PA & MTF Guided LSTM: (A) Option A Daily T+1 Dataset B Ablation, (B) Option B Intraday 4H→1H vs. 4H→H4 Follow-Through, and (C) Learned `AlgorithmicGuidanceLayer` Pattern Weights.)*

---

*Figure 4.8 (in thesis document): Strictly causal TradingView SR, SBR/RBS, Trendline, and H4 Engulfing empirical stress-test (`results/sr_pattern_study.png`) showing Wilson 95% confidence intervals and `pivot_k × tolerance` sensitivity heatmaps.*

---

## 4.10 Achieving 70%+ Out-of-Sample Accuracy Without Data Leakage

To provide a definitive, leak-free answer to whether **70%+ out-of-sample (OOS) accuracy** is legitimately attainable in equity forecasting without violating the Semi-Strong Efficient Market Hypothesis on unfiltered daily returns, ten parallel horizon-purged expanding walk-forward studies (`results/breakthrough_70_*.json`) were synthesized into a unified audit (`src/breakthrough_70_report.py`, `results/breakthrough_70_metrics.json`, `results/breakthrough_70_summary.png`). Every study enforced strict chronological purging (`max(train_idx) + H <= min(val_idx)` and `max(val_idx) + H <= min(test_idx)`), train-only `RobustScaler` and target thresholds, validation-only blend weights and selective conviction cutoffs, and verified **zero-lookahead prefix invariance** (`max_abs_diff == 0.0` under future-bar perturbation).

Crucially, the unified leaderboard applies a strict qualification gate: a classification track counts as a genuine **`>= 70.0%`** breakthrough **only** when sample size $N$ is meaningful **and** `p_vs_base < 0.05` (not merely `p_vs_50 < 0.05`), supplemented by domain-specific nulls (naive persistence for regime state, time-of-day adjustment for intraday volatility, driftless random-walk null for rolling-z stat-arb, and breakeven / Profit Factor / expected R-multiple for asymmetric barriers). **Balanced Accuracy (`BalAcc`)** is reported in its own dedicated column alongside raw accuracy and majority base rate so class imbalance is never mistaken for predictive skill.

Across all 10 tracks, **`8` independent tracks comprising `446` strict qualified configurations** achieved genuine **`>= 70.0%` leak-free OOS accuracy** (Table 4.9).

### Table 4.9: Unified 10-Track Zero-Leakage 70%+ Out-of-Sample Leaderboard (Selected Headline Champions)

| Track | Asset / Setup | Cov (%) | N | Acc (%) | BalAcc (%) | Base (%) | ROC-AUC | `p_vs_base` | NonOv / Verification Note |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Deep-Seq Vol (100%)** | `SPY 5D Deep Ensemble (TCN+LSTM+LR+HGB)` | 100.0 | 1,890 | **74.71** | **73.78** | 64.97 | **0.8113** | `5.43e-20` | NonOv `75.93%`; log-vol `R²=0.4268` |
| **Deep-Seq Vol (100%)** | `SPY 5D TCN-BiGRU-Attn (9,187 params)` | 100.0 | 1,890 | **74.50** | **74.35** | 64.97 | **0.8081** | `3.47e-19` | Beats LSTM `+2.01 pp` (McNemar `p=0.0035`) |
| **Vol Regime (100%)** | `SPY 5D LSTM-VolRegime (32→16)` | 100.0 | 1,960 | **74.13** | **72.70** | 64.18 | **0.8107** | `2.84e-21` | NonOv `73.72%`; 7 purged folds |
| **Vol Regime (100%)** | `QQQ 5D LSTM-VolRegime (32→16)` | 100.0 | 1,960 | **73.42** | **71.60** | 67.86 | **0.7813** | `4.81e-08` | Cross-asset QQQ replication |
| **Vol Regime (Sel)** | `SPY 10D HistGB @ 50% val-gate` | 36.6 | 718 | **86.77** | **86.40** | 66.17 | **0.9396** | `1.61e-36` | `QQQ 20D LR @50%`: `89.32%` / `81.38%` Bal |
| **Vol Regime (Sel)** | `AAPL 5D Hybrid Ensemble @ 80% val-gate` | 70.9 | 1,390 | **72.88** | **72.90** | 59.54 | **0.7754** | `1.92e-25` | `@50%`: `77.89%` / `77.69%` Bal (`N=900`) |
| **Intraday 1H ToD-Adj** | `AAPL 1H H=7 Ensemble (LR+HGB)` | 100.0 | 3,360 | **70.83** | **70.58** | 62.53 | **0.7682** | `<1e-16` | U-shape removed; NonOv `69.77%` |
| **Intraday 1H ToD-Adj** | `AAPL 1H H=7 Ensemble @ 60% val-gate` | 59.8 | 2,010 | **78.01** | **77.89** | 65.72 | **0.8144** | `<1e-16` | NonOv **`80.61%`**; `32` non-seasonal hits |
| **Gap Full-Fill (Sel)** | `AAPL |gap|≥0.3% Full-Fill Ens @ 70%` | 71.9 | 902 | **72.62** | **72.52** | 51.66 | **0.7692** | `6.43e-38` | Open-time only; ZERO overlap |
| **Gap Full-Fill (Sel)** | `AAPL |gap|≥0.3% Full-Fill Ens @ 50%` | 52.6 | 660 | **75.91** | **75.78** | 51.82 | **0.7928** | `3.40e-37` | `|gap|≥0.5% @50%`: `72.84%` / `73.19%` Bal |
| **BB Squeeze Vol (Sel)** | `SPY 10D Squeeze p30 HistGB @ 50%` | 39.5 | 244 | **83.20** | **83.02** | 54.51 | **0.8773** | `2.55e-21` | `@60%`: `81.69%` / `81.47%` Bal (`N=284`) |
| **Regime Persistence** | `QQQ Rule H=20 GMM-Filtered Ensemble` | 100.0 | 1,645 | **78.72** | **69.73** | 72.28* | **0.7872** | `<1e-16`* | `*vs persistence 72.28% (+6.44 pp)` |
| **Regime Persistence** | `SPY Rule H=10 Logistic L2` | 100.0 | 1,645 | **83.83** | **80.17** | 79.76* | **0.8871** | `1.40e-05`* | `15/144` configs beat persistence |
| **Dip-in-Uptrend (CD)** | `SPY 5D RSI(2)<val_thr (cooldown)` | 4.8 | 88 | **72.73** | 50.00 | 60.38 | 0.4473 | `0.0107` | Long-only; `p_vs_uptrend_base=0.0140` |
| **Purged Swing 60D** | `AAPL 60D Regime Ensemble @ 50% cov` | 52.5 | 938 | **72.07** | **57.00** | 67.73 | **0.7082** | `0.0023` | `Long+Ens @50%`: `77.46%` (`N=528`) |

*Complement — Calibrated Distribution Coverage (Split-Conformal Track 7):* Volatility-normalized split-conformal price bands (`HAR-RV + VIX` scale, quantiles frozen on `val`) calibrate **`27/27`** `(ticker × horizon × target)` configurations within `±3 pp` of target (`75% / 80% / 90%`; mean `|gap| = 1.13 pp`), outperforming constant-volatility intervals on Winkler Interval Score in **`25/27`** cases (**`+8.01%`** mean, peak **`+20.83%`** on `SPY 10D @ 90%`) and shrinking the high-vol vs. low-vol conditional coverage gap from **`15.72 pp`** to **`4.02 pp`**.

*Deep-Sequence Ablation (Track 3):* Across 9 `(asset × horizon)` volatility regime cells (`AAPL`, `SPY`, `QQQ` × `5D/10D/20D`), the compact **`TCN-BiGRU-Attn` (`9,187` params)** outperformed parameter-matched **`Baseline LSTM-VolRegime` (`11,266` params)** on **`6/9` Accuracy (`+1.75 pp` mean)**, **`6/9` Balanced Accuracy (`+0.61 pp`)**, **`7/9` ROC-AUC (`+0.0172`)**, and **`7/9` continuous log-vol $R^2_{\text{OOS}}$ (`+0.0842`)**. On `Dataset A` daily `T+1` direction with FinBERT (`N=650`), `TCN+FinBERT` reached only `53.69%` (`100%` cov, `p_vs_base=0.639`), confirming once again that the daily `T+1` ceiling is information-theoretic rather than architectural.

*Honest Trading-Edge Sub-70% Tracks & Quarantines (Zero Inflation):*
- **Statistical Arbitrage (`AAPL/SPY` & `AAPL/QQQ`, `10 bps` RT cost):** Raw rolling-z reversion rates (`251` raw `>= 70%`, e.g., `98.32%`) were quarantined because a driftless random-walk null yielded `98.07%` (mechanical recentering). Only **`2`** rolling-z rules beat the RW null (`AAPL/QQQ OLS60 signed_spread_rev H=5 |z|≥1.5`: `72.80%` vs `68.36%` null, `pRW=0.0185`). On tradable **fixed-hedge-ratio P&L** (exact RW null `= 50.0%`), zero hit `70%`, yet genuine non-overlapping mean-reversion edge emerged: **`AAPL/SPY ZSpread20 H=3 |z|≥2.0` (`61.68%`, `N=107`, `PF=1.838`, `SR=2.127`, `+44.23 bps` net)** and **`AAPL/QQQ ZSpread20 H=5 |z|≥2.0` (`60.23%`, `N=88`, `PF=2.014`, `SR=1.796`, `+67.13 bps` net)**.
- **Triple-Barrier Meta-Labeling (`10 bps` RT cost, stop-first tie-break):** Zero asymmetric barriers passed `HR>=70%`, `PF>=1.2`, `E[R]>0`, `p_vs_base<0.05`, and `p_vs_breakeven<0.05` simultaneously — every raw `>=70%` hit (`17` rows) occurred on `+1.0/-2.0 ATR` (`0.50:1` R:R, `66.7%` breakeven; best `AAPL secular_uptrend_pullback Logistic L2 @35%`: `76.19%`, `PF=2.064`, `E[R]=+0.1978`, `p_vs_base=0.0024`, `p_vs_BE=0.0679`). By contrast, positive-skew swing **`AAPL lwma_env_pullback +2.0/-1.5 ATR H=15 Soft Blend @50%`** delivered **`58.67%` non-overlapping HR (`N=75`, `7/7` positive folds), `PF=2.239`, `E[R]=+0.4462`, `+1.3594%` net/trade**.
- **Calendar Anomalies, Tail Events & Overlapping Targets:** Zero of `234` calendar rule tests (`TOM`, `DOW`, `Pre-Holiday`) survived BH-FDR `q < 0.10` (`Pre-Holiday H1`: `39.3%–44.3%`); `128` base-rate tail-risk rows (`QQQ no_crash 5D`: `96.91%` Acc `==` `96.91%` base), `32+` raw U-shape intraday range configs, overlapping `1H h1_dir → full_day_dir` (`rest_of_day = 45.08%`), and `direction_in_regime` Always-Mode baselines (`BalAcc=50.0%`) were all strictly quarantined.

*(Insert Figure 4.9: `results/breakthrough_70_summary.png` — Strictly Leak-Free 70%+ Out-of-Sample Accuracy Synthesis: (A) Directional & Event Setups vs. 70% Target, (B) Volatility, Deep-Seq & Squeeze 100% vs. Selective Coverage, and (C) 7-Fold Walk-Forward Stability.)*

---

# CHAPTER 5
# CONCLUSION AND FUTURE WORK

## 5.1 Conclusion

This study designed, implemented, and rigorously evaluated **StockSentinel**, a hybrid stock price forecasting prototype integrating **ProsusAI FinBERT** financial news sentiment with a **stacked dual-head LSTM** network for next-day Apple Inc. (`AAPL`) closing price and directional forecasting:

1. **Objective (a) — Multi-Layer LSTM + Sentiment Architecture (R1):** A leak-free Dual-Head Stacked LSTM (`64 → 32`, `LayerNormalization`, `Dropout(0.30)`, `L2=1e-3`) built from **plug-and-play `tf.keras.layers.LSTM` layers inside a custom-assembled Keras Functional API graph** (`33,566` trainable params) was fused with a regularized FinBERT branch over 12 scale-invariant stationary ratios and 8 causal sentiment features, eliminating the OOD scaling failure observed in Version 1.
2. **Objective (b) — Multi-Metric, Multi-Baseline & Walk-Forward Validation (R4):** On the primary Seed 42 benchmark (`N = 154`), Hybrid LSTM + FinBERT achieved **`$2.0824` RMSE**, **`$1.4298` MAE**, **`1.9977%` MAPE**, **`0.9293` $R^2$**, **`55.84%` Directional Accuracy** (`ret_out`, `+2.59 pp` over Baseline; `51.95%` on `dir_out`), and **`53.18%` Balanced Accuracy**, while maintaining lower 5-seed mean RMSE (`$2.0910`). Extending evaluation to **6-fold (`N = 522`)** and **7-fold (`N = 1,890`, 2015–2026)** leak-free walk-forward backtests across 15+ architectures established empirically and statistically (SNR `0.06368` / `0.04772`, Bayes ceiling `52.54%` / `51.90%`, Lo-MacKinlay VR $p > 0.95$, Ljung-Box $r_t^2$ vs $r_t$, and 120-permutation MI null) why **60–70% leak-free out-of-sample daily directional accuracy is unattainable under Semi-Strong EMH**.
3. **Objective (c) — Live FinBERT Scraping & Real-Time Terminal Deployment (R2 + R3):** All 1,530 historical AAPL headlines were scored and aligned via 16:00 ET cutoff roll-forward (+382 recovered), and the interactive Bloomberg-styled Gradio terminal was upgraded with zero-API-key live RSS/HTML news scraping (`fetch_live_financial_news`) and live 1-year OHLCV anchoring (`fetch_recent_ohlcv`), permanently eliminating the stale 2020 `$91.20` prediction anchor.
4. **Honest Accuracy Extensions (Section 4.8 — Options 1, 2 & 3):** Reframing the task without leakage confirms three actionable findings: (i) **selective conviction gating** with FinBERT lifts `T+1` accuracy to **`68.57%`** at `22.7%` holdout coverage (`p = 0.0205`) and **`58.20%`** at `33.6%` walk-forward coverage (`p = 0.0144`), whereas price-only decays to `52.49%`; (ii) **multi-horizon `40D` Always-Up drift** reaches **`64.01%`** as SNR rises 7× (`0.045 → 0.323`), while ML Balanced Accuracy stays ~`48%–52%`; and (iii) **Next-5-Day volatility regime classification** achieves **`63.46%` Acc / `64.93%` BalAcc / `0.6912` ROC-AUC** (Ensemble), **`0.7045` AUC** (Logistic L2), **`64.40%` Acc** (HAR-RV Persistence), and continuous log-vol **`R²_OOS = 0.2417`** — proving that risk magnitude is strongly forecastable even when daily price sign is not.
5. **Neuro-Symbolic Volatility-Envelope, Microstructure PA & SR/Trendline Guidance (Section 4.9 & 4.9.1):** Extending beyond plug-and-play Keras layers, the custom differentiable `AlgorithmicGuidanceLayer` (expanded from 12/14 to **`24` causal features**, **`33,639` trainable params**, exact hard zero-fallback `max_gate_on_non_pattern == 0.0`) fuses stock-gap-aware Engulfing, causal confirmed-pivot Support/Resistance/SBR/RBS/Trendlines, the **Bollinger–LWMA Volatility-Envelope & Dynamic Channel Framework** (`BB(20,2)`, `LWMA(5/10)` High/Low, `EMA(50)` regime, phase-strided non-overlapping HTF alignment), and **Microstructure Price Action** (`FVG`, `BOS/CHoCH`, Liquidity Sweeps). On **Daily Dataset B (`2015–2026`, 7 WF folds, `N = 1,820`)**, **`LWMA(5/10) Envelope Pullback Re-Entry`** achieved **`57.54%` DirAcc / `57.12%` BalAcc (`N = 252`, `p = 0.0098`)** — beating Always-Up drift (`53.57%`) by **`+3.97 pp`** and Baseline LSTM (`50.71%`) by **`+6.83 pp`** across both long and short setups. On **Daily Dataset A (`2016–2020 + FinBERT`, 7 WF folds)**, `Rule-Guided LSTM (Envelope Pullback Bars)` reached **`56.34%` / `0.5902` AUC (`N = 71`)** and `Envelope + PA Bars` reached **`55.22%` / `0.5923` AUC (`N = 268`, `p = 0.0495`)**, whereas intraday `4H -> 1H` / `4H -> H4` pullback re-entries mean-reverted (`43%–45%`) while `Microstructure PA` hit **`51.78%`** on purged `4H -> H4` (`N = 732`).
6. **70%+ Leak-Free Out-of-Sample Breakthrough Across 10 Parallel Tracks (Section 4.10):** Synthesizing 10 strictly purged, prefix-invariant (`max_abs_diff == 0.0`) walk-forward studies under a mandatory `p_vs_base < 0.05` and domain-null gate identified **`8` independent tracks (`446` strict qualified configs)** legitimately exceeding **`70.0%`**, led by `SPY 5D Deep-Seq Ensemble (TCN-BiGRU-Attn+LSTM+LR+HGB)` (**`74.71%` / `73.78%` Bal / `0.8113` AUC** at `100%` cov, log-vol `R²=0.4268`), `SPY 5D LSTM-VolRegime` (**`74.13%` / `72.70%` Bal**), `AAPL 1H H=7 ToD-Adjusted Vol` (**`70.83%`** at `100%` cov; **`78.01%`** @ `60%` cov, NonOv **`80.61%`**), zero-overlap open-time **`AAPL |gap|>=0.3% Full-Fill`** (**`72.62%–75.91%`, `Bal 72.52%–75.78%`, `p_vs_base≈1e-37`**), `SPY 10D BB(20) Squeeze p30` (**`83.20%` / `83.02%` Bal** @ `50%`), and calibrated split-conformal bands (**`27/27`** within `±3 pp`, Winkler `+8.01%`), while rigorously quarantining base-rate, seasonal, RW-recentering, overlapping, and un-adjusted asymmetric-barrier illusions.

## 5.2 Limitations

- **Efficient-Market Signal-to-Noise Ceiling:** Daily close-to-close AAPL log returns have SNR $|\mu|/\sigma \approx 0.05$, bounding leak-free daily directional predictability near the ~52–56% drift/Bayes ceiling regardless of neural or gradient-boosted complexity.
- **Historical News Window & Headline-Only Context:** The 1,530-headline FinBERT-scored archive covers 2016–2020 (`Dataset A`); live RSS scraping covers current sessions interactively, while historical Dataset B (`2015–2026`) relies on price and cross-asset features because dense 10-year tick-aligned historical news archives are not freely redistributable.
- **Exogenous Shocks:** Unscheduled geopolitical, tariff, or macroeconomic surprises cannot be predicted prior to public release.

## 5.3 Future Work

1. **Multi-Horizon & Volatility/Risk Forecasting:** Shift focus from noisy 1-day close-to-close direction toward **realized volatility / VaR forecasting** (where Ljung-Box $r_t^2$ confirms strong predictability, $p \approx 0$) and weekly/earnings-event windows.
2. **Continuous Multi-Source News & Transcript Archiving:** Accumulate live scraped RSS/HTML and SEC 8-K/10-Q filings over time to extend FinBERT-aligned historical training beyond 2020.
3. **Multi-Ticker Portfolio Allocation:** Apply the scale-invariant pipeline across a diversified NASDAQ-100 basket using risk-adjusted Sharpe/Sortino optimization rather than raw directional hit-rate.
