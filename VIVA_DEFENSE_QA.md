# StockSentinel v2 — UiTM FYP Viva Defense Q&A Cheat Sheet

**Project Title:** Stock Price Prediction Using LSTM with Sentiment Analysis Integration
**Candidate:** Aniq Amrin Bin Azri (Bachelor of Computer Science (Hons.), UiTM)

---

### Q1. "Your baseline LSTM had ~51% directional accuracy originally, and your first hybrid version had `$9.83` RMSE. What caused that, and how did you fix it?"
**Model Answer:**
> "In our first prototype (v1), we scaled raw non-stationary USD price features (`Open`, `High`, `Low`, `Close`, `SMA`, `Bollinger Bands`) using a train-only `MinMaxScaler` fit on 2016–2019 (`$22–$56`). When tested on late 2019–2020 where AAPL surged to `$91`, every test input fell out-of-distribution (`> 1.5`), saturating the LSTM gates and causing `$9.83` RMSE (`11.76%` MAPE). Additionally, calendar-date merging silently discarded **382 weekend and holiday headlines (25.0% of the news corpus)**.
>
> In **StockSentinel v2**, we performed three principled engineering fixes without introducing any look-ahead bias:
> 1. Replaced raw USD price levels with **12 scale-invariant stationary ratios** (`log_return_1d/5d`, `hl_range`, `oc_return`, normalized `RSI_14`, price-normalized `MACD`, `Bollinger position & width`, `close_vs_sma20/50`, `log_vol_z20`) scaled via train-only `RobustScaler`.
> 2. Switched the regression target from raw price to **next-day log return** (in percentage points, Huber loss) reconstructed via $\hat{P}_{t+1} = P_t \cdot e^{\hat{r}_{t+1}}$.
> 3. Implemented **16:00 ET cutoff-aware alignment with weekend roll-forward**, recovering all 382 weekend/holiday headlines.
>
> That slashed test RMSE by **79%** (`$9.83 → $2.0824`), cut MAPE to **1.9977%**, and lifted Hybrid LSTM+FinBERT above every single baseline — including the No-Change random walk (`$2.0983`)."

---

### Q2. "Why did you use `ProsusAI/finbert` instead of VADER, TextBlob, or standard BERT?"
**Model Answer:**
> "Lexicon tools like VADER misclassify domain-specific financial language — words like *'liability'*, *'short'*, *'capital expenditure'*, or *'margin compression'* carry completely different connotations in finance than in social media. Generic BERT was pre-trained on Wikipedia and BooksCorpus. `ProsusAI/finbert` is fine-tuned specifically on Financial PhraseBank and Reuters financial corpora, producing calibrated 3-class probabilities (`positive`, `neutral`, `negative`) summing to 1.0, from which we derive a continuous daily polarity score $s_t = P(\text{pos}) - P(\text{neg}) \in [-1, +1]$ plus 3-day/5-day EMA sentiment momentum."

---

### Q3. "How do you guarantee there is zero look-ahead bias / data leakage in your pipeline?"
**Model Answer:**
> "We enforce four strict anti-leakage controls verified by automated assertions (Thesis Table 3.5):
> 1. **Chronological 70/15/15 split** (no random shuffling across train/val/test boundaries).
> 2. **Train-only `RobustScaler`:** Feature scaling statistics are fitted strictly up to the last training session and applied transform-only to validation and test splits.
> 3. **16:00 America/New_York cutoff alignment:** Any headline published after market close or on a weekend/holiday rolls strictly *forward* to the next eligible trading session — never backward.
> 4. **Causal technical indicators:** Every rolling window (`SMA`, `EMA`, `RSI`, `MACD`, `Bollinger`) uses data at $\le t$ only, and `target_date > session_date` is asserted on every sequence."

---

### Q4. "Why is your directional accuracy ~55.8% rather than 80–90% like some papers on Kaggle?"
**Model Answer:**
> "Papers reporting 85–95% accuracy on stock prediction almost always suffer from either look-ahead leakage (random train/test shuffling or fitting scalers on the full dataset) or evaluating level-correlation ($R^2$) on trending prices rather than next-day return direction. Under the semi-strong Efficient Market Hypothesis (Fama, 1970), daily large-cap US equities like AAPL are extremely noisy; even a consistent **2–4 percentage point edge** over a price-only baseline and beating the **No-Change random walk** on RMSE (`$2.0824` vs `$2.0983`) and MAPE (`1.9977%` vs `2.0167%`) during the volatile 2020 COVID-19 test window is empirically meaningful and consistent with peer-reviewed benchmarks (e.g., Xu & Cohen, 2018 StockNet at 58.2%; Nelson et al., 2017 at 55.9%)."

---

### Q5. "Your Wilcoxon test is $p = 0.0651$ (just above 0.05). Does that mean sentiment didn't help?"
**Model Answer:**
> "We report $p = 0.0651$ transparently rather than p-hacking. On a finite 154-day test window spanning the historic March 2020 COVID-19 crash, $p = 0.065$ represents **borderline/suggestive statistical evidence** at the $\alpha = 0.10$ level that aligns with improvements across every single metric simultaneously — lower RMSE (`-$0.0179`), lower MAE (`-$0.0199`), sub-2% MAPE, higher $R^2$ (`0.9293`), **+2.59 pp Directional Accuracy**, and **+3.99 pp Balanced Accuracy** (catching nearly 3× as many down-days: `19` vs `7`). We also report a **5-seed robustness audit** to demonstrate stability across random weight initializations."

---

### Q6. "Why only Apple (AAPL) instead of multiple stocks?"
**Model Answer:**
> "AAPL is one of the highest-liquidity, most actively covered NASDAQ equities, guaranteeing dense daily financial headlines for reliable FinBERT aggregation while fitting comfortably within an undergraduate FYP compute budget. Because our v2 pipeline uses **100% scale-invariant stationary features**, the exact same architecture generalizes cleanly to any ticker without code changes — extending to a multi-ticker portfolio is outlined in Chapter 5 Future Work."

---

### Q7. "Can your model actually predict tomorrow's price live at `$230+` if it trained on 2016–2020 (`$25–$91`)?"
**Model Answer:**
> "Yes — and that is one of the biggest strengths of our v2 scale-invariant design. Because the LSTM consumes **dimensionless percentage returns and normalized technical ratios** rather than raw dollar levels, a `+1.5%` move at `$230` has the exact same input distribution as a `+1.5%` move at `$60`. In our live Bloomberg Terminal dashboard, entering today's real AAPL price (`$230.00`) with bullish vs. bearish FinBERT-scored headlines shifts the hybrid forecast cleanly (`$230.68` bullish / `59.4% P(Up)` vs `$230.10` bearish / `46.0% P(Up)`), demonstrating genuine sentiment sensitivity in real time."
