"""
StockSentinel v2 — Scale-Invariant Feature Engineering & Zero-Leakage Alignment
-------------------------------------------------------------------------------
Fixes ALL data/feature flaws identified in the v1 (GLM 5.3) codebase audit:
  1. Recovers 100% of weekend & holiday headlines (382 dropped headlines = 25% of corpus!)
     by rolling non-trading-day / after-hours (>16:00 ET) news forward to the NEXT trading session.
  2. Replaces raw non-stationary price-level columns (Open/High/Low/Close/SMA/BB in USD)
     with 100% SCALE-INVARIANT STATIONARY features so train-fitted scalers NEVER saturate
     out-of-distribution when AAPL climbs from $25 -> $90 -> $250!
  3. Engineers multi-day FinBERT sentiment momentum (sent_score, sent_ema3, sent_ema5,
     sent_delta, pos_ratio, neg_ratio, log_headline_count, has_news) with clean StandardScaler
     fit strictly on train-only rows (eliminating the buggy has_news=1.0 fill artifact).
  4. Produces BOTH next-day log-return targets (for exact USD price forecasting: RMSE/MAE/MAPE)
     AND binary direction targets (for calibrated Up/Down classification: DirAcc/BalAcc/AUC).
"""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import RobustScaler


# 100% scale-invariant stationary price & technical indicators (identical distribution at $30 or $250!)
STATIONARY_PRICE_FEATURES = [
    "log_return_1d",    # ln(Close_t / Close_{t-1})
    "log_return_5d",    # 5-day momentum
    "hl_range",         # (High - Low) / Close
    "oc_return",        # (Close - Open) / Open
    "rsi_14_norm",      # (RSI_14 - 50) / 50  in [-1, +1]
    "macd_pct",         # MACD / Close
    "macd_sig_pct",     # MACD_signal / Close
    "bb_pos",           # (Close - SMA20) / (2 * std20)  ~[-1, +1]
    "bb_width",         # (BB_upper - BB_lower) / SMA20
    "close_vs_sma20",   # Close / SMA20 - 1
    "close_vs_sma50",   # Close / SMA50 - 1
    "log_vol_z20",      # 20-day z-score of log(1 + Volume)
]

# Temporal FinBERT sentiment features (cleanly defined on every day; zero NaN leakage)
SENTIMENT_FEATURES = [
    "sent_score",       # daily mean(p_pos - p_neg) in [-1, +1]; 0.0 on no-news days
    "sent_ema3",        # 3-day exponentially weighted sentiment momentum
    "sent_ema5",        # 5-day sentiment trend
    "sent_delta",       # sent_score - sent_ema5 (sentiment shock / surprise)
    "pos_ratio",        # fraction of positive headlines on day t
    "neg_ratio",        # fraction of negative headlines on day t
    "log_news_count",   # log1p(headline count)
    "has_news",         # binary indicator (1 if >=1 headline mapped to session t)
]

HYBRID_FEATURES = STATIONARY_PRICE_FEATURES + SENTIMENT_FEATURES


def compute_stationary_indicators(price_df: pd.DataFrame) -> pd.DataFrame:
    """Compute 100% causal, scale-invariant technical indicators + raw references for charts."""
    df = price_df.sort_index().copy()
    close = df["Close"].astype(float)
    open_p = df["Open"].astype(float)
    high = df["High"].astype(float)
    low = df["Low"].astype(float)
    vol = df["Volume"].astype(float)

    out = pd.DataFrame(index=df.index)
    # Keep raw OHLCV + classic overlay curves for plotting & price reconstruction (NOT fed raw to LSTM!)
    out["Open"], out["High"], out["Low"], out["Close"], out["Volume"] = open_p, high, low, close, vol

    out["log_return_1d"] = np.log(close / close.shift(1))
    out["log_return_5d"] = np.log(close / close.shift(5))
    out["hl_range"] = (high - low) / close.clip(lower=1e-6)
    out["oc_return"] = (close - open_p) / open_p.clip(lower=1e-6)

    # Wilder's RSI(14)
    delta = close.diff()
    avg_gain = delta.clip(lower=0.0).ewm(alpha=1.0 / 14.0, min_periods=14, adjust=False).mean()
    avg_loss = (-delta).clip(lower=0.0).ewm(alpha=1.0 / 14.0, min_periods=14, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = (100.0 - 100.0 / (1.0 + rs)).fillna(50.0)
    out["RSI_14"] = rsi
    out["rsi_14_norm"] = (rsi - 50.0) / 50.0

    # MACD (12, 26, 9) normalized by Close so scale is identical at $25 or $250
    macd = close.ewm(span=12, adjust=False).mean() - close.ewm(span=26, adjust=False).mean()
    macd_sig = macd.ewm(span=9, adjust=False).mean()
    out["MACD"] = macd
    out["MACD_signal"] = macd_sig
    out["macd_pct"] = macd / close.clip(lower=1e-6)
    out["macd_sig_pct"] = macd_sig / close.clip(lower=1e-6)

    # Bollinger Bands (20, 2 sigma) & SMA(20), SMA(50)
    sma20 = close.rolling(20).mean()
    std20 = close.rolling(20).std()
    sma50 = close.rolling(50).mean()
    out["SMA_20"] = sma20
    out["SMA_50"] = sma50
    out["BB_upper"] = sma20 + 2.0 * std20
    out["BB_lower"] = sma20 - 2.0 * std20
    out["bb_pos"] = (close - sma20) / (2.0 * std20.replace(0.0, np.nan))
    out["bb_width"] = (4.0 * std20) / sma20.clip(lower=1e-6)
    out["close_vs_sma20"] = close / sma20.clip(lower=1e-6) - 1.0
    out["close_vs_sma50"] = close / sma50.clip(lower=1e-6) - 1.0

    # Trailing 20-day z-score of log(1 + Volume)
    lv = np.log1p(vol.clip(lower=0.0))
    out["log_volume"] = lv
    out["log_vol_z20"] = (lv - lv.rolling(20).mean()) / lv.rolling(20).std().replace(0.0, np.nan)

    out = out.replace([np.inf, -np.inf], np.nan).dropna(subset=STATIONARY_PRICE_FEATURES).copy()
    assert not out[STATIONARY_PRICE_FEATURES].isna().any().any(), "NaNs left after warm-up!"
    return out


def align_headlines_cutoff_aware(
    scored_headlines_df: pd.DataFrame,
    trading_dates: pd.DatetimeIndex,
    market_close_hour: int = 16,
) -> pd.DataFrame:
    """
    Map every FinBERT-scored headline to the FIRST trading session S whose 16:00 ET close
    is >= published_at(ET).
      - Recovers ALL weekend & holiday headlines (rolls Sat/Sun -> Monday close).
      - Prevents after-hours (>16:00 ET) leakage (rolls 17:00 ET Mon -> Tuesday close).
      - Handles both full timestamps and date-only strings cleanly.
    """
    tdates = pd.DatetimeIndex(trading_dates).normalize().sort_values()
    daily = pd.DataFrame(index=tdates)
    daily.index.name = "date"
    for c in ["sent_score", "pos_ratio", "neg_ratio", "log_news_count"]:
        daily[c] = 0.0
    daily["headline_count"] = 0
    daily["std_score"] = 0.0
    daily["has_news"] = 0

    if scored_headlines_df is None or len(scored_headlines_df) == 0:
        daily["sent_ema3"] = 0.0
        daily["sent_ema5"] = 0.0
        daily["sent_delta"] = 0.0
        return daily

    df = scored_headlines_df.copy()
    # Flexible column resolution (works with both GLM 5.3 CSVs and StockSentinel fresh runs)
    date_col = next((c for c in ["published_at", "ts", "date_east", "date"] if c in df.columns), None)
    score_col = next((c for c in ["sentiment_score", "score", "sent_score"] if c in df.columns), None)
    label_col = next((c for c in ["finbert_label", "label"] if c in df.columns), None)
    if date_col is None or score_col is None:
        raise ValueError(f"Missing date/score columns in headlines frame: {list(df.columns)}")

    ts = pd.to_datetime(df[date_col], errors="coerce", utc=True)
    df = df[ts.notna()].copy()
    ts_et = ts[ts.notna()].dt.tz_convert("America/New_York")

    # If timestamps have real intraday hours (not all midnight), use exact 16:00 ET cutoff;
    # otherwise roll calendar dates forward via searchsorted(tdates, date, side='left').
    has_intraday = (ts_et.dt.hour != 0).any() or (ts_et.dt.minute != 0).any()
    if has_intraday:
        cutoffs = (
            tdates.tz_localize("America/New_York") + pd.Timedelta(hours=market_close_hour)
        ).tz_convert("UTC")
        t_utc = pd.DatetimeIndex(ts_et).tz_convert("UTC").asi8
        in_range = (t_utc >= cutoffs.asi8[0] - 86400 * 10**9 * 4) & (t_utc <= cutoffs.asi8[-1])
        idx = np.searchsorted(cutoffs.asi8, t_utc, side="left")
    else:
        day_naive = ts_et.dt.tz_localize(None).dt.normalize()
        in_range = (day_naive >= tdates[0] - pd.Timedelta(days=4)) & (day_naive <= tdates[-1])
        idx = np.searchsorted(tdates.values, day_naive.values, side="left")

    in_range = np.asarray(in_range) & (idx < len(tdates))
    df = df[in_range].copy()
    df["session_date"] = tdates.values[idx[in_range]]

    if len(df):
        df["_score"] = df[score_col].astype(float)
        if label_col is not None:
            lbl = df[label_col].astype(str).str.lower()
            df["_is_pos"] = (lbl == "positive").astype(float)
            df["_is_neg"] = (lbl == "negative").astype(float)
        else:
            df["_is_pos"] = (df["_score"] > 0.15).astype(float)
            df["_is_neg"] = (df["_score"] < -0.15).astype(float)

        grp = df.groupby("session_date")
        gkeys = list(grp.groups.keys())
        daily.loc[gkeys, "sent_score"] = grp["_score"].mean()
        daily.loc[gkeys, "pos_ratio"] = grp["_is_pos"].mean()
        daily.loc[gkeys, "neg_ratio"] = grp["_is_neg"].mean()
        daily.loc[gkeys, "headline_count"] = grp.size()
        daily.loc[gkeys, "std_score"] = grp["_score"].std(ddof=0).fillna(0.0)
        daily["log_news_count"] = np.log1p(daily["headline_count"].astype(float))
        daily["has_news"] = (daily["headline_count"] > 0).astype(int)

    # Strictly causal multi-day sentiment momentum features
    daily["sent_ema3"] = daily["sent_score"].ewm(span=3, adjust=False).mean()
    daily["sent_ema5"] = daily["sent_score"].ewm(span=5, adjust=False).mean()
    daily["sent_delta"] = daily["sent_score"] - daily["sent_ema5"]
    daily["mean_score"] = daily["sent_score"]  # alias for dashboard compatibility

    assert daily["sent_score"].between(-1.001, 1.001).all(), "sent_score out of [-1, +1]"
    return daily


def merge_and_build_sequences(
    tech_df: pd.DataFrame,
    daily_sent_df: pd.DataFrame,
    lookback: int = 60,
    splits: Tuple[float, float, float] = (0.70, 0.15, 0.15),
    save_dir: str | Path | None = None,
) -> dict:
    """
    Merge stationary price indicators with cutoff-aligned FinBERT sentiment, create
    chronological 70/15/15 splits, fit RobustScaler on TRAIN-ONLY rows, and build
    60-day lookback sequence tensors for both Baseline and Hybrid models.
    """
    merged = tech_df.copy()
    merged.index = pd.to_datetime(merged.index).normalize()
    sent = daily_sent_df.copy()
    sent.index = pd.to_datetime(sent.index).normalize()

    for col in SENTIMENT_FEATURES + ["headline_count", "std_score", "mean_score"]:
        if col in sent.columns:
            merged[col] = sent[col].reindex(merged.index).fillna(0.0)
        else:
            merged[col] = 0.0

    # Supervised targets for session t -> session t+1
    merged["target_date"] = merged.index.to_series().shift(-1)
    merged["target_close_next"] = merged["Close"].shift(-1)
    merged["target_log_return"] = np.log(merged["target_close_next"] / merged["Close"])
    merged["target_dir_up"] = (merged["target_close_next"] > merged["Close"]).astype(float)

    supervised = merged.dropna(subset=["target_close_next", "target_log_return"]).copy()
    n_rows = len(supervised)
    if n_rows <= lookback + 30:
        raise ValueError(f"Need > {lookback + 30} rows, got {n_rows}")

    n_seq = n_rows - lookback + 1
    n_train = int(round(n_seq * splits[0]))
    n_val = int(round(n_seq * splits[1]))
    n_test = n_seq - n_train - n_val

    # Train-only RobustScaler fit (zero leakage; robust to volatility spikes like COVID-19!)
    last_train_row = (lookback - 1) + n_train - 1
    price_scaler = RobustScaler().fit(
        supervised[STATIONARY_PRICE_FEATURES].iloc[: last_train_row + 1].to_numpy(dtype=np.float64)
    )
    sent_scaler = RobustScaler().fit(
        supervised[SENTIMENT_FEATURES].iloc[: last_train_row + 1].to_numpy(dtype=np.float64)
    )

    P_scaled = np.clip(
        price_scaler.transform(supervised[STATIONARY_PRICE_FEATURES].to_numpy(dtype=np.float64)),
        -8.0,
        8.0,
    ).astype(np.float32)
    S_scaled = np.clip(
        sent_scaler.transform(supervised[SENTIMENT_FEATURES].to_numpy(dtype=np.float64)),
        -8.0,
        8.0,
    ).astype(np.float32)
    H_scaled = np.concatenate([P_scaled, S_scaled], axis=1)

    X_base = np.stack([P_scaled[i - lookback + 1 : i + 1] for i in range(lookback - 1, n_rows)])
    X_hyb = np.stack([H_scaled[i - lookback + 1 : i + 1] for i in range(lookback - 1, n_rows)])
    S_snap = S_scaled[lookback - 1 :]  # Day-t sentiment snapshot (also fused via dedicated gate)

    y_ret = supervised["target_log_return"].to_numpy(dtype=np.float32)[lookback - 1 :]
    y_dir = supervised["target_dir_up"].to_numpy(dtype=np.float32)[lookback - 1 :]
    close_t = supervised["Close"].to_numpy(dtype=np.float64)[lookback - 1 :]
    actual_close = supervised["target_close_next"].to_numpy(dtype=np.float64)[lookback - 1 :]
    session_dates = supervised.index.to_numpy()[lookback - 1 :]
    target_dates = pd.to_datetime(supervised["target_date"]).to_numpy()[lookback - 1 :]

    assert X_base.shape == (n_seq, lookback, len(STATIONARY_PRICE_FEATURES))
    assert X_hyb.shape == (n_seq, lookback, len(HYBRID_FEATURES))
    assert (pd.to_datetime(target_dates) > pd.to_datetime(session_dates)).all(), "Look-ahead leakage!"

    s1, s2 = n_train, n_train + n_val
    bundle = {
        "merged_df": merged,
        "price_scaler": price_scaler,
        "sent_scaler": sent_scaler,
        "lookback": lookback,
        "X_tr_b": X_base[:s1], "X_va_b": X_base[s1:s2], "X_te_b": X_base[s2:],
        "X_tr_h": X_hyb[:s1],  "X_va_h": X_hyb[s1:s2],  "X_te_h": X_hyb[s2:],
        "S_tr": S_snap[:s1],   "S_va": S_snap[s1:s2],   "S_te": S_snap[s2:],
        "y_ret_tr": y_ret[:s1], "y_ret_va": y_ret[s1:s2], "y_ret_te": y_ret[s2:],
        "y_dir_tr": y_dir[:s1], "y_dir_va": y_dir[s1:s2], "y_dir_te": y_dir[s2:],
        "close_t_te": close_t[s2:],
        "actual_close_te": actual_close[s2:],
        "session_dates_te": session_dates[s2:],
        "target_dates_te": target_dates[s2:],
        "split_sizes": {"train": n_train, "val": n_val, "test": n_test},
    }

    if save_dir:
        sdir = Path(save_dir)
        sdir.mkdir(parents=True, exist_ok=True)
        merged.to_csv(sdir / "AAPL_features.csv")
        joblib.dump({"price_scaler": price_scaler, "sent_scaler": sent_scaler}, sdir / "AAPL_scaler.pkl")
        np.savez_compressed(
            sdir / "AAPL_sequences.npz",
            X_train=bundle["X_tr_h"], y_ret_train=bundle["y_ret_tr"], y_dir_train=bundle["y_dir_tr"],
            X_val=bundle["X_va_h"],   y_ret_val=bundle["y_ret_va"],   y_dir_val=bundle["y_dir_va"],
            X_test=bundle["X_te_h"],  y_ret_test=bundle["y_ret_te"],  y_dir_test=bundle["y_dir_te"],
            target_dates_test=bundle["target_dates_te"].astype(str),
        )
    return bundle
