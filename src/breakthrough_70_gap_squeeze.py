"""
StockSentinel -- Leak-Free Volatility-Compression Squeeze & Overnight Gap Study
-------------------------------------------------------------------------------
Tests strictly causal microstructure & volatility-compression hypotheses across
AAPL, SPY, and QQQ (2015-2026) and intraday AAPL 1H bars (2024-2026):

  1. Volatility-Band Squeeze -> Expansion Prediction (H in {5, 10} trading days)
     - BB(20) bandwidth below causal rolling 20th / 30th percentile (squeeze)
     - Predicts next H-day realized volatility & range expansion vs train-fold
       median (and expansion vs current rv20), plus directional breakout aligned
       with EMA(50) / SMA(200).
     - Evaluated on AAPL (full OHLC), SPY (close-only), QQQ (close-only).

  2. Daily Overnight Gap Fill vs Gap-and-Go (Open[t] - Close[t-1])
     - Strictly open-time causal features only (Open[t] + t-1 OHLCV/VIX/SPY/QQQ/TNX).
     - Zero same-day High[t], Low[t], Close[t], Volume[t], or t cross-asset closes.
     - Thresholds: |gap| >= 0.3% and |gap| >= 0.5% (plus fadeable 0.3%-2.0% slice).
     - Targets: intraday >= 50% fill, intraday 100% fill, close fade, gap-and-go.
     - Evaluated on AAPL daily (2015-2026) and independently replicated on
       AAPL 1H session gaps (2024-2026). SPY/QQQ lack Open/High/Low in
       AAPL_ohlcv_extended.csv and are transparently flagged as unavailable.

  3. Intraday Post-Open / First-Hour Continuation & Range (AAPL_1h_730d.csv)
     - Regular 7-bar sessions (09:30-15:30 ET; incomplete half-days excluded).
     - Tests both full-day targets and strictly non-overlapping post-open targets
       (10:30-16:00 and final 15:30 bar) to separate genuine edge from bar overlap.

Anti-leakage protocol:
  - Exposed `build_causal_gap_squeeze_features(df)` for prefix-invariance tests.
  - Chronological expanding walk-forward with mandatory target purging
    (`make_purged_walkforward_splits` from `src.advanced_targets`).
  - RobustScaler, binary target medians, and thresholds fitted strictly on train.
  - Ensemble weights, probability thresholds, and selective conviction cutoffs
    fitted strictly on inner val.

Output:
  results/breakthrough_70_gap_squeeze.json (finite JSON, allow_nan=False)
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".mpl_cache"))
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    balanced_accuracy_score,
    f1_score,
    matthews_corrcoef,
    roc_auc_score,
)
from sklearn.preprocessing import RobustScaler

from src.advanced_targets import make_purged_walkforward_splits


DAILY_DATA_PATH = ROOT / "raw_data" / "prices" / "AAPL_ohlcv_extended.csv"
INTRADAY_DATA_PATH = ROOT / "raw_data" / "prices" / "AAPL_1h_730d.csv"
OUT_JSON = ROOT / "results" / "breakthrough_70_gap_squeeze.json"

ANNUALIZE = math.sqrt(252.0)
EWMA_LAMBDA = 0.94
SELECTIVE_COVERAGES = [80, 70, 60, 50]
SQUEEZE_HORIZONS = [5, 10]
SQUEEZE_PERCENTILES = [0.20, 0.30]
GAP_THRESHOLDS = [0.003, 0.005]  # 0.3% and 0.5%


# ===========================================================================
# Utility & Metric Helpers
# ===========================================================================
def _safe_float(val: float | None, ndigits: int = 4) -> float | None:
    if val is None:
        return None
    fv = float(val)
    if not math.isfinite(fv):
        return None
    return round(fv, ndigits)


def _binom_p_greater(k: int, n: int, p0: float) -> float:
    if n <= 0:
        return 1.0
    p0_c = min(max(float(p0), 1e-6), 1.0 - 1e-6)
    return float(stats.binomtest(int(k), int(n), p=p0_c, alternative="greater").pvalue)


def _causal_pct_rank(series: pd.Series, window: int, min_periods: int) -> pd.Series:
    """Strictly causal rolling percentile rank of current value vs [t-window+1..t]."""
    arr = series.to_numpy(dtype=float)
    out = np.full(len(arr), np.nan, dtype=float)
    for i in range(len(arr)):
        start = max(0, i - window + 1)
        win = arr[start : i + 1]
        valid = win[np.isfinite(win)]
        if len(valid) >= min_periods and np.isfinite(arr[i]):
            out[i] = float(np.mean(valid <= arr[i]))
    return pd.Series(out, index=series.index, dtype=float)


def _causal_streak(flag: pd.Series) -> pd.Series:
    """Strictly causal consecutive count of True values ending at bar t."""
    vals = flag.fillna(False).to_numpy(dtype=bool)
    out = np.zeros(len(vals), dtype=float)
    run = 0
    for i, v in enumerate(vals):
        if v:
            run += 1
        else:
            run = 0
        out[i] = float(run)
    return pd.Series(out, index=flag.index, dtype=float)


def _causal_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    return rsi.fillna(50.0)


def _calibrate_threshold(y_val: np.ndarray, p_val: np.ndarray) -> float:
    """Select probability cutoff strictly on inner val to maximize balanced acc."""
    if len(np.unique(y_val)) < 2:
        return 0.50
    best_t = 0.50
    best_score = -1.0
    for t in np.linspace(0.30, 0.70, 41):
        pred = (p_val >= t).astype(int)
        bal = float(balanced_accuracy_score(y_val, pred))
        score = bal - 0.005 * abs(t - 0.50)
        if score > best_score:
            best_score = score
            best_t = float(t)
    return round(best_t, 4)


def _find_blend_weight(y_val: np.ndarray, p_lr_val: np.ndarray, p_hgb_val: np.ndarray) -> float:
    """Select LR weight w in [0, 1] strictly on inner val maximizing ROC-AUC."""
    has_both = len(np.unique(y_val)) == 2
    best_w = 0.5
    best_score = -1e9
    for w in (0.0, 0.2, 0.35, 0.5, 0.65, 0.8, 1.0):
        blend = w * p_lr_val + (1.0 - w) * p_hgb_val
        if has_both:
            score = float(roc_auc_score(y_val, blend))
        else:
            score = -float(np.mean((y_val - blend) ** 2))
        if score > best_score:
            best_score = score
            best_w = w
    return float(best_w)


def _eval_binary(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray | None = None,
    majority_rate: float | None = None,
) -> dict[str, Any]:
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    n = int(len(y_true))
    if n == 0:
        return {
            "N_OOS": 0,
            "Acc_pct": 0.0,
            "BalAcc_pct": 0.0,
            "ROC_AUC": None,
            "MCC": 0.0,
            "F1_Pos": 0.0,
            "Pos_Pred_Share_pct": 0.0,
            "Actual_Pos_Rate_pct": 0.0,
            "Majority_Base_Rate_pct": 0.0,
            "p_vs_50": 1.0,
            "p_vs_base": 1.0,
        }

    correct = int(np.sum(y_true == y_pred))
    acc = 100.0 * correct / n
    pos_rate = float(np.mean(y_true))
    maj_p = float(majority_rate) if majority_rate is not None else max(pos_rate, 1.0 - pos_rate)

    if len(np.unique(y_true)) == 2:
        bal = 100.0 * float(balanced_accuracy_score(y_true, y_pred))
        auc = _safe_float(float(roc_auc_score(y_true, y_prob)), 4) if y_prob is not None else None
        mcc = _safe_float(float(matthews_corrcoef(y_true, y_pred)), 4) or 0.0
    else:
        bal = 50.0
        auc = None
        mcc = 0.0

    f1 = float(f1_score(y_true, y_pred, zero_division=0))
    p50 = _binom_p_greater(correct, n, 0.5)
    pbase = _binom_p_greater(correct, n, maj_p)

    return {
        "N_OOS": n,
        "Acc_pct": round(acc, 2),
        "BalAcc_pct": round(bal, 2),
        "ROC_AUC": auc,
        "MCC": mcc,
        "F1_Pos": round(f1, 4),
        "Pos_Pred_Share_pct": round(100.0 * float(np.mean(y_pred)), 2),
        "Actual_Pos_Rate_pct": round(100.0 * pos_rate, 2),
        "Majority_Base_Rate_pct": round(100.0 * maj_p, 2),
        "p_vs_50": float(f"{p50:.3e}"),
        "p_vs_base": float(f"{pbase:.3e}"),
    }


def _non_overlap_indices(indices: np.ndarray, step: int) -> np.ndarray:
    """Select greedy strictly non-overlapping row indices separated by >= step."""
    if step <= 1 or len(indices) == 0:
        return np.ones(len(indices), dtype=bool)
    mask = np.zeros(len(indices), dtype=bool)
    last_i = -10**9
    for k, idx in enumerate(indices):
        if int(idx) - last_i >= step:
            mask[k] = True
            last_i = int(idx)
    return mask


# ===========================================================================
# Exposed Strictly Causal Feature Builder (for prefix-invariance verification)
# ===========================================================================
def build_causal_gap_squeeze_features(
    df: pd.DataFrame,
    target_col: str = "Close",
    use_ohlc: bool | None = None,
) -> tuple[pd.DataFrame, list[str]]:
    """
    Build strictly causal volatility-squeeze, trend-alignment, range, cross-asset,
    and market-open gap features. Every value at row t depends strictly on
    information observed at or before row t (no future shifting, no full-sample
    quantiles/scalers).

    Returns
    -------
    (features_df, squeeze_feature_cols)
        features_df retains `target_close`, `squeeze_p20`, `squeeze_p30`,
        `trend_align_dir`, `rv20`, and (when OHLC present) `open_only_*` columns
        for Experiment 2.
    """
    if target_col not in df.columns:
        raise KeyError(f"Column '{target_col}' not found in DataFrame.")

    raw = df.sort_index().copy()
    if use_ohlc is None:
        use_ohlc = target_col == "Close" and all(
            c in raw.columns for c in ("Open", "High", "Low")
        )

    close = raw[target_col].astype(float).clip(lower=1e-8)
    prev_close = close.shift(1).clip(lower=1e-8)
    lr1 = np.log(close / prev_close)
    sq_r = lr1 ** 2

    feat = pd.DataFrame(index=raw.index)
    feat["target_close"] = close
    feat["lr1"] = lr1
    feat["ret_1d"] = close.pct_change(1)
    feat["ret_5d"] = close.pct_change(5)
    feat["ret_10d"] = close.pct_change(10)
    feat["ret_20d"] = close.pct_change(20)

    # Trend indicators
    sma20 = close.rolling(20, min_periods=20).mean().clip(lower=1e-8)
    std20 = close.rolling(20, min_periods=20).std(ddof=0)
    ema20 = close.ewm(span=20, adjust=False, min_periods=20).mean().clip(lower=1e-8)
    ema50 = close.ewm(span=50, adjust=False, min_periods=50).mean().clip(lower=1e-8)
    sma200 = close.rolling(200, min_periods=200).mean().clip(lower=1e-8)

    feat["close_vs_sma20"] = (close - sma20) / sma20
    feat["close_vs_ema50"] = (close - ema50) / ema50
    feat["close_vs_sma200"] = (close - sma200) / sma200
    feat["ema50_vs_sma200"] = (ema50 - sma200) / sma200
    feat["rsi14"] = _causal_rsi(close, 14)

    # Strict trend alignment: +1 bullish, -1 bearish, 0 unaligned
    bull_align = (close > ema50) & (ema50 > sma200)
    bear_align = (close < ema50) & (ema50 < sma200)
    feat["trend_align_dir"] = np.where(bull_align, 1, np.where(bear_align, -1, 0)).astype(float)

    # Bollinger Band (20) bandwidth & causal rolling percentiles
    bb20_bw = (4.0 * std20) / sma20
    bb20_bw_pct_126 = _causal_pct_rank(bb20_bw, window=126, min_periods=60)
    bb20_bw_pct_252 = _causal_pct_rank(bb20_bw, window=252, min_periods=100)
    bb20_bw_med_126 = bb20_bw.rolling(126, min_periods=60).median().clip(lower=1e-6)

    feat["bb20_bw"] = bb20_bw
    feat["bb20_bw_pct_126"] = bb20_bw_pct_126
    feat["bb20_bw_pct_252"] = bb20_bw_pct_252
    feat["bb20_bw_ratio_med"] = bb20_bw / bb20_bw_med_126
    feat["bb20_bw_chg_5d"] = bb20_bw - bb20_bw.shift(5)
    feat["bb20_pos"] = (close - (sma20 - 2.0 * std20)) / (4.0 * std20).clip(lower=1e-8)

    # Causal squeeze flags & streaks
    feat["squeeze_p20"] = (bb20_bw_pct_126 <= 0.20).astype(float)
    feat["squeeze_p30"] = (bb20_bw_pct_126 <= 0.30).astype(float)
    feat["squeeze_streak_p20"] = _causal_streak(bb20_bw_pct_126 <= 0.20)
    feat["squeeze_streak_p30"] = _causal_streak(bb20_bw_pct_126 <= 0.30)

    # Realized volatility estimators (annualized)
    rv5 = np.sqrt(sq_r.rolling(5, min_periods=5).mean()) * ANNUALIZE
    rv10 = np.sqrt(sq_r.rolling(10, min_periods=10).mean()) * ANNUALIZE
    rv20 = np.sqrt(sq_r.rolling(20, min_periods=20).mean()) * ANNUALIZE
    rv60 = np.sqrt(sq_r.rolling(60, min_periods=60).mean()) * ANNUALIZE
    ewma_var = sq_r.ewm(alpha=1.0 - EWMA_LAMBDA, adjust=False, min_periods=1).mean()
    ewma_vol = np.sqrt(ewma_var) * ANNUALIZE

    feat["rv5"] = rv5
    feat["rv10"] = rv10
    feat["rv20"] = rv20
    feat["rv60"] = rv60
    feat["log_rv5"] = np.log(rv5.clip(lower=1e-4))
    feat["log_rv20"] = np.log(rv20.clip(lower=1e-4))
    feat["log_rv60"] = np.log(rv60.clip(lower=1e-4))
    feat["ewma_vol_94"] = ewma_vol
    feat["rv_ratio_5_20"] = rv5 / rv20.clip(lower=1e-4)
    feat["rv_ratio_20_60"] = rv20 / rv60.clip(lower=1e-4)
    feat["rv20_pct_126"] = _causal_pct_rank(rv20, window=126, min_periods=60)

    squeeze_cols = [
        "ret_1d",
        "ret_5d",
        "ret_10d",
        "ret_20d",
        "close_vs_sma20",
        "close_vs_ema50",
        "close_vs_sma200",
        "ema50_vs_sma200",
        "rsi14",
        "trend_align_dir",
        "bb20_bw",
        "bb20_bw_pct_126",
        "bb20_bw_pct_252",
        "bb20_bw_ratio_med",
        "bb20_bw_chg_5d",
        "bb20_pos",
        "squeeze_p20",
        "squeeze_p30",
        "squeeze_streak_p20",
        "squeeze_streak_p30",
        "log_rv5",
        "log_rv20",
        "log_rv60",
        "ewma_vol_94",
        "rv_ratio_5_20",
        "rv_ratio_20_60",
        "rv20_pct_126",
    ]

    # OHLC features (strictly causal)
    if use_ohlc:
        open_p = raw["Open"].astype(float).clip(lower=1e-8)
        high_p = raw["High"].astype(float).clip(lower=1e-8)
        low_p = raw["Low"].astype(float).clip(lower=1e-8)
        vol = raw["Volume"].astype(float).clip(lower=1.0) if "Volume" in raw.columns else None

        feat["target_open"] = open_p
        feat["target_high"] = high_p
        feat["target_low"] = low_p

        tr = pd.concat(
            [
                high_p - low_p,
                (high_p - prev_close).abs(),
                (low_p - prev_close).abs(),
            ],
            axis=1,
        ).max(axis=1)
        atr14 = tr.ewm(alpha=1.0 / 14.0, min_periods=14, adjust=False).mean()
        feat["atr14"] = atr14
        feat["atr14_pct"] = atr14 / close

        # Keltner channel (20) width & TTM Squeeze ratio (BB width / KC width)
        kc20_bw = (3.0 * atr14) / ema20
        feat["kc20_bw"] = kc20_bw
        feat["bb_kc_ratio"] = bb20_bw / kc20_bw.clip(lower=1e-6)
        feat["ttm_squeeze"] = (feat["bb_kc_ratio"] < 1.0).astype(float)

        # Parkinson range estimator
        log_hl = np.log(high_p / low_p)
        pk_var = (log_hl ** 2) / (4.0 * math.log(2.0))
        feat["parkinson_vol_5"] = np.sqrt(pk_var.rolling(5, min_periods=5).mean()) * ANNUALIZE
        feat["parkinson_vol_20"] = np.sqrt(pk_var.rolling(20, min_periods=20).mean()) * ANNUALIZE

        # Causal rolling range-compression features
        feat["day_range_pct"] = (high_p - low_p) / close
        feat["range_5d_pct"] = (high_p.rolling(5).max() - low_p.rolling(5).min()) / close
        feat["range_20d_pct"] = (high_p.rolling(20).max() - low_p.rolling(20).min()) / close
        feat["range_ratio_5_20"] = feat["range_5d_pct"] / feat["range_20d_pct"].clip(lower=1e-6)
        feat["close_loc_bar"] = (close - low_p) / (high_p - low_p).clip(lower=1e-8)

        squeeze_cols.extend(
            [
                "atr14_pct",
                "kc20_bw",
                "bb_kc_ratio",
                "ttm_squeeze",
                "parkinson_vol_5",
                "parkinson_vol_20",
                "day_range_pct",
                "range_5d_pct",
                "range_20d_pct",
                "range_ratio_5_20",
                "close_loc_bar",
            ]
        )

        if vol is not None:
            feat["vol_ratio_5_20"] = vol.rolling(5).mean() / vol.rolling(20).mean().clip(lower=1.0)
            feat["vol_ratio_1_20"] = vol / vol.rolling(20).mean().clip(lower=1.0)
            squeeze_cols.extend(["vol_ratio_5_20", "vol_ratio_1_20"])

        # Open-only overnight gap features (use ONLY Open[t] and <= t-1 info!)
        gap_pct = (open_p - prev_close) / prev_close
        prev_atr14 = atr14.shift(1).clip(lower=1e-6)
        prev_high = high_p.shift(1)
        prev_low = low_p.shift(1)
        prev_sma20 = sma20.shift(1).clip(lower=1e-8)
        prev_ema50 = ema50.shift(1).clip(lower=1e-8)
        gap_dir = np.sign(gap_pct)

        feat["open_only_gap_pct"] = gap_pct
        feat["open_only_abs_gap_pct"] = gap_pct.abs()
        feat["open_only_gap_dir"] = gap_dir
        feat["open_only_gap_atr"] = (open_p - prev_close) / prev_atr14
        feat["open_only_abs_gap_atr"] = feat["open_only_gap_atr"].abs()
        feat["open_only_gap_vs_prev_sma20"] = (open_p - prev_sma20) / prev_sma20
        feat["open_only_gap_vs_prev_ema50"] = (open_p - prev_ema50) / prev_ema50
        feat["open_only_above_prev_high"] = (open_p > prev_high).astype(float)
        feat["open_only_below_prev_low"] = (open_p < prev_low).astype(float)
        feat["open_only_outside_prev_range"] = ((open_p > prev_high) | (open_p < prev_low)).astype(float)
        feat["open_only_gap_with_prev_day"] = gap_dir * np.sign(feat["ret_1d"].shift(1).fillna(0.0))
        feat["open_only_gap_with_prev_20d"] = gap_dir * np.sign(feat["ret_20d"].shift(1).fillna(0.0))

    # Cross-asset causal features
    if "VIX_Close" in raw.columns:
        vix = raw["VIX_Close"].astype(float).clip(lower=1e-4)
        feat["vix_level"] = vix
        feat["log_vix"] = np.log(vix)
        feat["vix_chg_5d"] = vix - vix.shift(5)
        feat["vix_rv20_ratio"] = (vix / 100.0) / rv20.clip(lower=1e-4)
        feat["vix_pct_126"] = _causal_pct_rank(vix, window=126, min_periods=60)
        squeeze_cols.extend(["log_vix", "vix_chg_5d", "vix_rv20_ratio", "vix_pct_126"])

    if "SPY_Close" in raw.columns and target_col != "SPY_Close":
        sc = raw["SPY_Close"].astype(float).clip(lower=1e-8)
        slr2 = np.log(sc / sc.shift(1).clip(lower=1e-8)) ** 2
        s_rv20 = np.sqrt(slr2.rolling(20, min_periods=20).mean()) * ANNUALIZE
        s_sma20 = sc.rolling(20, min_periods=20).mean().clip(lower=1e-8)
        s_bw = (4.0 * sc.rolling(20, min_periods=20).std(ddof=0)) / s_sma20
        feat["spy_ret_1d"] = sc.pct_change(1)
        feat["spy_ret_5d"] = sc.pct_change(5)
        feat["spy_rv20"] = s_rv20
        feat["spy_bb_bw_pct_126"] = _causal_pct_rank(s_bw, window=126, min_periods=60)
        squeeze_cols.extend(["spy_ret_1d", "spy_ret_5d", "spy_rv20", "spy_bb_bw_pct_126"])

    if "QQQ_Close" in raw.columns and target_col != "QQQ_Close":
        qc = raw["QQQ_Close"].astype(float).clip(lower=1e-8)
        qlr2 = np.log(qc / qc.shift(1).clip(lower=1e-8)) ** 2
        q_rv20 = np.sqrt(qlr2.rolling(20, min_periods=20).mean()) * ANNUALIZE
        q_sma20 = qc.rolling(20, min_periods=20).mean().clip(lower=1e-8)
        q_bw = (4.0 * qc.rolling(20, min_periods=20).std(ddof=0)) / q_sma20
        feat["qqq_ret_1d"] = qc.pct_change(1)
        feat["qqq_ret_5d"] = qc.pct_change(5)
        feat["qqq_rv20"] = q_rv20
        feat["qqq_bb_bw_pct_126"] = _causal_pct_rank(q_bw, window=126, min_periods=60)
        squeeze_cols.extend(["qqq_ret_1d", "qqq_ret_5d", "qqq_rv20", "qqq_bb_bw_pct_126"])

    if "TNX_Close" in raw.columns:
        tnx = raw["TNX_Close"].astype(float)
        feat["tnx_level"] = tnx
        feat["tnx_chg_5d"] = tnx - tnx.shift(5)
        squeeze_cols.extend(["tnx_level", "tnx_chg_5d"])

    # Drop warmup rows where squeeze feature columns are NaN
    required_cols = squeeze_cols + ["target_close"]
    if use_ohlc:
        required_cols.extend(["open_only_gap_atr", "target_open", "target_high", "target_low"])
    feat_clean = feat.dropna(subset=required_cols).copy()
    feat_clean = feat_clean.replace([np.inf, -np.inf], np.nan).dropna(subset=required_cols)
    return feat_clean, squeeze_cols


# ===========================================================================
# Shared Purged Walk-Forward Binary Evaluation Engine
# ===========================================================================
def _run_purged_binary_wf(
    X: np.ndarray,
    y_raw: np.ndarray | None,
    y_cont_for_train_median: np.ndarray | None,
    horizon: int,
    initial_train_val: int,
    test_step: int,
    persistence_score: np.ndarray,
    persistence_name: str,
    eval_mask: np.ndarray | None = None,
    fit_on_eval_mask_only: bool = False,
    seed: int = 42,
    extra_return_arrays: dict[str, np.ndarray] | None = None,
    compare_cont_to_self: np.ndarray | None = None,
) -> dict[str, Any]:
    """
    Generic strictly purged expanding walk-forward evaluator.

    Target modes (exactly one must be active):
      - `y_raw` provided: fixed causal binary label (e.g. gap fill, direction).
      - `y_cont_for_train_median` provided: label = (y_cont > train_fold_median)
        computed strictly from fold `train_idx` (zero test-fold threshold leakage).
      - `compare_cont_to_self` provided: label = (y_cont > current_value[t]).
    """
    n_rows = len(X)
    splits = make_purged_walkforward_splits(
        n_rows=n_rows,
        initial_train_val=initial_train_val,
        test_step=test_step,
        horizon=horizon,
        val_ratio=0.18,
        min_idx=0,
    )
    if not splits:
        return {"status": "insufficient_rows", "N_OOS": 0, "models": {}}

    model_names = [
        "Always-Majority (Train Mode)",
        persistence_name,
        "LogisticRegression (L2)",
        "HistGradientBoosting",
        "Ensemble (LR + HGB)",
    ]

    acc_preds: dict[str, list[np.ndarray]] = {m: [] for m in model_names}
    acc_probs: dict[str, list[np.ndarray]] = {m: [] for m in model_names}
    acc_y: list[np.ndarray] = []
    acc_idx: list[np.ndarray] = []
    acc_fold: list[np.ndarray] = []
    acc_train_maj: list[float] = []
    fold_meta: list[dict[str, Any]] = []
    val_sel_cutoffs: dict[str, dict[int, list[float]]] = {
        m: {c: [] for c in SELECTIVE_COVERAGES}
        for m in ("LogisticRegression (L2)", "HistGradientBoosting", "Ensemble (LR + HGB)")
    }
    acc_val_probs_for_sel: dict[str, list[np.ndarray]] = {
        m: [] for m in ("LogisticRegression (L2)", "HistGradientBoosting", "Ensemble (LR + HGB)")
    }
    blend_weights: list[float] = []

    for sp in splits:
        tr = sp["train_idx"]
        va = sp["val_idx"]
        te = sp["test_idx"]

        if fit_on_eval_mask_only and eval_mask is not None:
            tr_fit = tr[eval_mask[tr]]
            va_fit = va[eval_mask[va]]
        else:
            tr_fit = tr
            va_fit = va

        te_eval = te[eval_mask[te]] if eval_mask is not None else te
        if len(tr_fit) < 40 or len(va_fit) < 15 or len(te_eval) == 0:
            continue

        # Strictly fold-local target creation
        if y_raw is not None:
            y_tr = y_raw[tr_fit].astype(int)
            y_va = y_raw[va_fit].astype(int)
            y_te = y_raw[te_eval].astype(int)
            thr_val = None
        elif y_cont_for_train_median is not None:
            thr_val = float(np.median(y_cont_for_train_median[tr_fit]))
            y_tr = (y_cont_for_train_median[tr_fit] > thr_val).astype(int)
            y_va = (y_cont_for_train_median[va_fit] > thr_val).astype(int)
            y_te = (y_cont_for_train_median[te_eval] > thr_val).astype(int)
        else:
            assert compare_cont_to_self is not None
            y_tr = compare_cont_to_self[tr_fit].astype(int)
            y_va = compare_cont_to_self[va_fit].astype(int)
            y_te = compare_cont_to_self[te_eval].astype(int)
            thr_val = None

        if len(np.unique(y_tr)) < 2:
            continue

        scaler = RobustScaler()
        X_tr = np.clip(scaler.fit_transform(X[tr_fit]), -8.0, 8.0)
        X_va = np.clip(scaler.transform(X[va_fit]), -8.0, 8.0)
        X_te = np.clip(scaler.transform(X[te_eval]), -8.0, 8.0)

        maj_cls = int(np.mean(y_tr) >= 0.5)
        tr_pos_rate = float(np.mean(y_tr))
        acc_train_maj.append(max(tr_pos_rate, 1.0 - tr_pos_rate))

        # 1. Always-Majority
        p_maj = np.full(len(te_eval), tr_pos_rate, dtype=float)
        pred_maj = np.full(len(te_eval), maj_cls, dtype=int)

        # 2. Persistence / Causal Heuristic baseline
        ps_tr = persistence_score[tr_fit]
        ps_va = persistence_score[va_fit]
        ps_te = persistence_score[te_eval]
        p_pers_thr = float(np.median(ps_tr)) if y_cont_for_train_median is not None else float(np.median(ps_tr))
        # Fit simple 1D logistic calibration on train for proper AUC/probabilities
        lr_pers = LogisticRegression(C=1.0, max_iter=500, random_state=seed)
        lr_pers.fit(ps_tr.reshape(-1, 1), y_tr)
        p_pers_va = lr_pers.predict_proba(ps_va.reshape(-1, 1))[:, 1]
        p_pers_te = lr_pers.predict_proba(ps_te.reshape(-1, 1))[:, 1]
        thr_pers = _calibrate_threshold(y_va, p_pers_va)
        pred_pers = (p_pers_te >= thr_pers).astype(int)

        # 3. Logistic Regression (L2)
        lr = LogisticRegression(C=0.25, max_iter=300, class_weight="balanced", random_state=seed)
        lr.fit(X_tr, y_tr)
        p_lr_va = lr.predict_proba(X_va)[:, 1]
        p_lr_te = lr.predict_proba(X_te)[:, 1]
        thr_lr = _calibrate_threshold(y_va, p_lr_va)
        pred_lr = (p_lr_te >= thr_lr).astype(int)

        # 4. HistGradientBoosting
        hgb = HistGradientBoostingClassifier(
            max_iter=40,
            max_depth=3,
            max_bins=64,
            early_stopping=False,
            min_samples_leaf=max(12, min(30, len(tr_fit) // 15)),
            learning_rate=0.08,
            l2_regularization=2.0,
            random_state=seed + sp["fold"],
        )
        hgb.fit(X_tr, y_tr)
        p_hgb_va = hgb.predict_proba(X_va)[:, 1]
        p_hgb_te = hgb.predict_proba(X_te)[:, 1]
        thr_hgb = _calibrate_threshold(y_va, p_hgb_va)
        pred_hgb = (p_hgb_te >= thr_hgb).astype(int)

        # 5. Ensemble (LR + HGB), blend weight & cutoff strictly on inner val
        w_lr = _find_blend_weight(y_va, p_lr_va, p_hgb_va)
        blend_weights.append(w_lr)
        p_ens_va = w_lr * p_lr_va + (1.0 - w_lr) * p_hgb_va
        p_ens_te = w_lr * p_lr_te + (1.0 - w_lr) * p_hgb_te
        thr_ens = _calibrate_threshold(y_va, p_ens_va)
        pred_ens = (p_ens_te >= thr_ens).astype(int)

        # Selective conviction cutoffs strictly calibrated on inner val |p - thr|
        for m_key, p_v, p_t, t_c in (
            ("LogisticRegression (L2)", p_lr_va, p_lr_te, thr_lr),
            ("HistGradientBoosting", p_hgb_va, p_hgb_te, thr_hgb),
            ("Ensemble (LR + HGB)", p_ens_va, p_ens_te, thr_ens),
        ):
            margin_v = np.abs(p_v - t_c)
            for cov in SELECTIVE_COVERAGES:
                q_cut = float(np.quantile(margin_v, 1.0 - cov / 100.0))
                val_sel_cutoffs[m_key][cov].append(q_cut)
            acc_val_probs_for_sel[m_key].append(np.abs(p_t - t_c))

        acc_preds["Always-Majority (Train Mode)"].append(pred_maj)
        acc_probs["Always-Majority (Train Mode)"].append(p_maj)
        acc_preds[persistence_name].append(pred_pers)
        acc_probs[persistence_name].append(p_pers_te)
        acc_preds["LogisticRegression (L2)"].append(pred_lr)
        acc_probs["LogisticRegression (L2)"].append(p_lr_te)
        acc_preds["HistGradientBoosting"].append(pred_hgb)
        acc_probs["HistGradientBoosting"].append(p_hgb_te)
        acc_preds["Ensemble (LR + HGB)"].append(pred_ens)
        acc_probs["Ensemble (LR + HGB)"].append(p_ens_te)

        acc_y.append(y_te)
        acc_idx.append(te_eval)
        acc_fold.append(np.full(len(te_eval), sp["fold"], dtype=int))

        fold_meta.append(
            {
                "fold": int(sp["fold"]),
                "n_train": int(len(tr_fit)),
                "n_val": int(len(va_fit)),
                "n_test": int(len(te_eval)),
                "train_pos_rate_pct": round(100.0 * tr_pos_rate, 2),
                "test_pos_rate_pct": round(100.0 * float(np.mean(y_te)), 2),
                "train_median_thr": _safe_float(thr_val, 5) if thr_val is not None else None,
                "w_lr": round(w_lr, 3),
                "thr_ens": thr_ens,
            }
        )

    if not acc_y:
        return {"status": "no_valid_folds", "N_OOS": 0, "models": {}}

    y_cat = np.concatenate(acc_y)
    idx_cat = np.concatenate(acc_idx)
    fold_cat = np.concatenate(acc_fold)
    nov_mask = _non_overlap_indices(idx_cat, horizon)
    pos_rate_oos = float(np.mean(y_cat))
    maj_rate_oos = max(pos_rate_oos, 1.0 - pos_rate_oos)

    models_out: dict[str, Any] = {}
    unique_folds = sorted(int(f) for f in np.unique(fold_cat))

    for m in model_names:
        pr_cat = np.concatenate(acc_preds[m])
        pb_cat = np.concatenate(acc_probs[m])

        full_m = _eval_binary(y_cat, pr_cat, pb_cat, majority_rate=maj_rate_oos)
        per_fold_acc: dict[str, float] = {}
        for f in unique_folds:
            fm = fold_cat == f
            per_fold_acc[f"F{f}"] = round(100.0 * float(np.mean(y_cat[fm] == pr_cat[fm])), 2)
        full_m["per_fold_acc_pct"] = per_fold_acc

        nov_m = _eval_binary(y_cat[nov_mask], pr_cat[nov_mask], pb_cat[nov_mask])

        entry: dict[str, Any] = {
            "full_oos": full_m,
            "non_overlapping": nov_m,
            "selective_gating": [],
        }

        if m in val_sel_cutoffs:
            margins_by_fold = acc_val_probs_for_sel[m]
            margin_cat = np.concatenate(margins_by_fold)
            for cov in SELECTIVE_COVERAGES:
                sel_mask = np.zeros(len(y_cat), dtype=bool)
                pos = 0
                for k, arr_m in enumerate(margins_by_fold):
                    cut = val_sel_cutoffs[m][cov][k]
                    sel_mask[pos : pos + len(arr_m)] = arr_m >= cut
                    pos += len(arr_m)
                if int(np.sum(sel_mask)) >= 15:
                    sm = _eval_binary(y_cat[sel_mask], pr_cat[sel_mask], pb_cat[sel_mask])
                    sm["target_coverage_pct"] = cov
                    sm["realized_coverage_pct"] = round(100.0 * float(np.mean(sel_mask)), 2)
                    entry["selective_gating"].append(sm)

        models_out[m] = entry

    result: dict[str, Any] = {
        "status": "ok",
        "n_folds_executed": len(fold_meta),
        "purge_gap": int(horizon),
        "N_OOS": int(len(y_cat)),
        "NonOverlap_N": int(np.sum(nov_mask)),
        "Actual_Pos_Rate_pct": round(100.0 * pos_rate_oos, 2),
        "Majority_Base_Rate_pct": round(100.0 * maj_rate_oos, 2),
        "mean_w_lr": round(float(np.mean(blend_weights)), 3) if blend_weights else 0.5,
        "folds": fold_meta,
        "models": models_out,
    }

    if extra_return_arrays is not None:
        # Optional trade/return diagnostic on Ensemble predictions
        r_arr = {k: v[idx_cat] for k, v in extra_return_arrays.items()}
        ens_pred = np.concatenate(acc_preds["Ensemble (LR + HGB)"])
        if "fade_ret" in r_arr:
            fade_r = r_arr["fade_ret"]
            sel_fade = fade_r[ens_pred == 1]
            result["ensemble_trade_diagnostics"] = {
                "all_gap_fade_mean_bps": _safe_float(1e4 * float(np.mean(fade_r)), 2),
                "all_gap_fade_win_rate_pct": round(100.0 * float(np.mean(fade_r > 0)), 2),
                "pred_fill_count": int(len(sel_fade)),
                "pred_fill_mean_bps": _safe_float(1e4 * float(np.mean(sel_fade)), 2) if len(sel_fade) else None,
                "pred_fill_win_rate_pct": round(100.0 * float(np.mean(sel_fade > 0)), 2) if len(sel_fade) else None,
                "pred_fill_profit_factor": _safe_float(
                    float(np.sum(sel_fade[sel_fade > 0]) / max(abs(np.sum(sel_fade[sel_fade < 0])), 1e-12)), 3
                )
                if len(sel_fade) and np.any(sel_fade < 0)
                else None,
            }

    return result


# ===========================================================================
# Experiment 1: Volatility-Band Squeeze -> Expansion & Directional Breakout
# ===========================================================================
def run_squeeze_experiments(raw_df: pd.DataFrame) -> dict[str, Any]:
    asset_specs = [
        ("AAPL", "Close", True),
        ("SPY", "SPY_Close", False),
        ("QQQ", "QQQ_Close", False),
    ]
    out: dict[str, Any] = {}

    for asset, col, use_ohlc in asset_specs:
        df_feat, feat_cols = build_causal_gap_squeeze_features(raw_df, target_col=col, use_ohlc=use_ohlc)
        X = df_feat[feat_cols].to_numpy(dtype=float)
        close = df_feat["target_close"].to_numpy(dtype=float)
        lr1 = df_feat["lr1"].to_numpy(dtype=float)
        rv20 = df_feat["rv20"].to_numpy(dtype=float)
        trend_dir = df_feat["trend_align_dir"].to_numpy(dtype=float)
        sq_p20 = df_feat["squeeze_p20"].to_numpy(dtype=float) == 1.0
        sq_p30 = df_feat["squeeze_p30"].to_numpy(dtype=float) == 1.0

        high = df_feat["target_high"].to_numpy(dtype=float) if use_ohlc else None
        low = df_feat["target_low"].to_numpy(dtype=float) if use_ohlc else None
        range_20d = df_feat["range_20d_pct"].to_numpy(dtype=float) if use_ohlc else None

        n = len(df_feat)
        asset_res: dict[str, Any] = {
            "rows": int(n),
            "n_features": int(len(feat_cols)),
            "use_ohlc": bool(use_ohlc),
            "horizons": {},
        }

        for h in SQUEEZE_HORIZONS:
            # Strictly forward realized H-day volatility (computed over [t+1..t+H])
            fwd_rv = np.full(n, np.nan, dtype=float)
            fwd_ret = np.full(n, np.nan, dtype=float)
            fwd_range = np.full(n, np.nan, dtype=float)
            for t in range(n - h):
                fwd_rv[t] = math.sqrt(float(np.mean(lr1[t + 1 : t + h + 1] ** 2))) * ANNUALIZE
                fwd_ret[t] = (close[t + h] / close[t]) - 1.0
                if high is not None and low is not None:
                    fwd_range[t] = (float(np.max(high[t + 1 : t + h + 1])) - float(np.min(low[t + 1 : t + h + 1]))) / close[t]

            valid_end = n - h
            X_v = X[:valid_end]
            fwd_rv_v = fwd_rv[:valid_end]
            fwd_ret_v = fwd_ret[:valid_end]
            rv20_v = rv20[:valid_end]
            sq20_v = sq_p20[:valid_end]
            sq30_v = sq_p30[:valid_end]
            tdir_v = trend_dir[:valid_end]

            # Expansion vs current rv20: 1 if next H-day realized vol > current rv20
            y_exp_vs_curr = (fwd_rv_v > rv20_v).astype(int)
            # Directional trend-aligned continuation: sign(fwd_ret) == trend_align_dir
            y_dir_bull_bear = np.where(tdir_v > 0, (fwd_ret_v > 0).astype(int), (fwd_ret_v < 0).astype(int))
            y_up = (fwd_ret_v > 0).astype(int)

            h_key = f"{h}D"
            h_out: dict[str, Any] = {}

            # (a) All-days baseline: fwd_rv > train median (benchmark against squeeze slices)
            h_out["all_days_rv_gt_train_median"] = _run_purged_binary_wf(
                X=X_v,
                y_raw=None,
                y_cont_for_train_median=fwd_rv_v,
                horizon=h,
                initial_train_val=900,
                test_step=280,
                persistence_score=rv20_v,
                persistence_name="RV20 Persistence",
                eval_mask=None,
            )

            # (b) Squeeze slices: p20 and p30
            for label, sq_mask in (("squeeze_p20", sq20_v), ("squeeze_p30", sq30_v)):
                # Task 1: Does next H-day RV exceed train-fold global median?
                h_out[f"{label}_rv_gt_train_global_median"] = _run_purged_binary_wf(
                    X=X_v,
                    y_raw=None,
                    y_cont_for_train_median=fwd_rv_v,
                    horizon=h,
                    initial_train_val=900,
                    test_step=280,
                    persistence_score=rv20_v,
                    persistence_name="RV20 Persistence",
                    eval_mask=sq_mask,
                    fit_on_eval_mask_only=False,
                )
                # Task 2: Within squeeze days only, which squeezes expand above train squeeze median?
                h_out[f"{label}_rv_gt_train_squeeze_median"] = _run_purged_binary_wf(
                    X=X_v,
                    y_raw=None,
                    y_cont_for_train_median=fwd_rv_v,
                    horizon=h,
                    initial_train_val=900,
                    test_step=280,
                    persistence_score=rv20_v,
                    persistence_name="RV20 Persistence",
                    eval_mask=sq_mask,
                    fit_on_eval_mask_only=True,
                )
                # Task 3: Mean-reversion breakout: does next H-day RV expand above current rv20?
                h_out[f"{label}_rv_expands_vs_current_rv20"] = _run_purged_binary_wf(
                    X=X_v,
                    y_raw=None,
                    y_cont_for_train_median=None,
                    compare_cont_to_self=y_exp_vs_curr,
                    horizon=h,
                    initial_train_val=900,
                    test_step=280,
                    persistence_score=-df_feat["bb20_bw_pct_126"].to_numpy(dtype=float)[:valid_end],
                    persistence_name="Low-BW Compression Heuristic",
                    eval_mask=sq_mask,
                    fit_on_eval_mask_only=False,
                )

                # Task 4: AAPL OHLC realized range expansion vs train-fold median
                if use_ohlc and range_20d is not None:
                    fwd_range_v = fwd_range[:valid_end]
                    h_out[f"{label}_range_gt_train_global_median"] = _run_purged_binary_wf(
                        X=X_v,
                        y_raw=None,
                        y_cont_for_train_median=fwd_range_v,
                        horizon=h,
                        initial_train_val=900,
                        test_step=280,
                        persistence_score=range_20d[:valid_end],
                        persistence_name="Range20D Persistence",
                        eval_mask=sq_mask,
                        fit_on_eval_mask_only=False,
                    )

            # (c) Directional Squeeze Breakout aligned with EMA(50) & SMA(200)
            aligned_sq30 = sq30_v & (tdir_v != 0)
            h_out["squeeze_p30_ema50_sma200_aligned_breakout"] = _run_purged_binary_wf(
                X=X_v,
                y_raw=y_dir_bull_bear,
                y_cont_for_train_median=None,
                horizon=h,
                initial_train_val=900,
                test_step=280,
                persistence_score=tdir_v,
                persistence_name="Trend-Alignment Persistence",
                eval_mask=aligned_sq30,
                fit_on_eval_mask_only=False,
            )
            bull_sq30 = sq30_v & (tdir_v > 0)
            h_out["squeeze_p30_bull_aligned_up_return"] = _run_purged_binary_wf(
                X=X_v,
                y_raw=y_up,
                y_cont_for_train_median=None,
                horizon=h,
                initial_train_val=900,
                test_step=280,
                persistence_score=df_feat["close_vs_sma200"].to_numpy(dtype=float)[:valid_end],
                persistence_name="SMA200 Distance Persistence",
                eval_mask=bull_sq30,
                fit_on_eval_mask_only=False,
            )

            asset_res["horizons"][h_key] = h_out
            print(f"  [Exp 1] {asset} {h_key} complete", flush=True)
        out[asset] = asset_res

    return out


# ===========================================================================
# Experiment 2: Daily Overnight Gap Fill vs Gap-and-Go (Strictly Open-Time)
# ===========================================================================
def _build_strict_open_time_gap_df(raw_df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """
    Build strictly market-open causal feature matrix for day t.
    Uses ONLY Open[t] plus information observed at close of day t-1 (strictly shifted).
    Zero High[t], Low[t], Close[t], Volume[t], or day-t cross-asset closes enter X.
    """
    base, _ = build_causal_gap_squeeze_features(raw_df, target_col="Close", use_ohlc=True)
    raw = raw_df.sort_index().loc[base.index]

    open_t = raw["Open"].astype(float)
    high_t = raw["High"].astype(float)
    low_t = raw["Low"].astype(float)
    close_t = raw["Close"].astype(float)
    prev_close = base["target_close"].shift(1)

    gap_df = pd.DataFrame(index=base.index)
    # Outcomes (TARGETS ONLY -- never in feature_cols!)
    gap_abs_dollars = open_t - prev_close
    gap_pct = gap_abs_dollars / prev_close.clip(lower=1e-8)
    gap_mid = prev_close + 0.5 * gap_abs_dollars

    # Intraday >= 50% fill
    fill_50 = np.where(
        gap_abs_dollars > 0,
        (low_t <= gap_mid).astype(int),
        np.where(gap_abs_dollars < 0, (high_t >= gap_mid).astype(int), 0),
    )
    # Intraday 100% full fill
    fill_100 = np.where(
        gap_abs_dollars > 0,
        (low_t <= prev_close).astype(int),
        np.where(gap_abs_dollars < 0, (high_t >= prev_close).astype(int), 0),
    )
    # Close-based fade (Close[t] moves opposite to gap from Open[t]) vs Gap-and-Go
    close_fade = np.where(
        gap_abs_dollars > 0,
        (close_t < open_t).astype(int),
        np.where(gap_abs_dollars < 0, (close_t > open_t).astype(int), 0),
    )
    # Trade return if fading the gap at Open[t] and exiting at Close[t]
    fade_ret_close = np.where(
        gap_abs_dollars > 0,
        (open_t - close_t) / open_t.clip(lower=1e-8),
        np.where(gap_abs_dollars < 0, (close_t - open_t) / open_t.clip(lower=1e-8), 0.0),
    )

    gap_df["y_fill_50"] = fill_50
    gap_df["y_fill_100"] = fill_100
    gap_df["y_close_fade"] = close_fade
    gap_df["y_gap_and_go_close"] = 1 - close_fade
    gap_df["fade_ret_close"] = fade_ret_close
    gap_df["gap_pct_raw"] = gap_pct

    # Strictly open-time causal features (Open[t] + shifted t-1 features)
    open_cols = [
        "open_only_gap_pct",
        "open_only_abs_gap_pct",
        "open_only_gap_dir",
        "open_only_gap_atr",
        "open_only_abs_gap_atr",
        "open_only_gap_vs_prev_sma20",
        "open_only_gap_vs_prev_ema50",
        "open_only_above_prev_high",
        "open_only_below_prev_low",
        "open_only_outside_prev_range",
        "open_only_gap_with_prev_day",
        "open_only_gap_with_prev_20d",
    ]
    for c in open_cols:
        gap_df[c] = base[c]

    # Day-of-week (known before open!)
    dow = gap_df.index.dayofweek.to_numpy(dtype=float)
    gap_df["open_dow_sin"] = np.sin(2.0 * math.pi * dow / 5.0)
    gap_df["open_dow_cos"] = np.cos(2.0 * math.pi * dow / 5.0)
    gap_df["open_is_monday"] = (dow == 0).astype(float)

    # Strictly lagged t-1 state variables
    lag_candidates = [
        "ret_1d",
        "ret_5d",
        "ret_20d",
        "close_vs_sma20",
        "close_vs_ema50",
        "close_vs_sma200",
        "rsi14",
        "bb20_bw_pct_126",
        "log_rv5",
        "log_rv20",
        "rv_ratio_5_20",
        "atr14_pct",
        "day_range_pct",
        "close_loc_bar",
        "vol_ratio_1_20",
        "log_vix",
        "vix_chg_5d",
        "spy_ret_1d",
        "spy_ret_5d",
        "qqq_ret_1d",
        "qqq_ret_5d",
        "tnx_chg_5d",
    ]
    feature_cols = list(open_cols) + ["open_dow_sin", "open_dow_cos", "open_is_monday"]
    for c in lag_candidates:
        if c in base.columns:
            lag_name = f"prev_{c}"
            gap_df[lag_name] = base[c].shift(1)
            feature_cols.append(lag_name)

    gap_df = gap_df.replace([np.inf, -np.inf], np.nan).dropna(subset=feature_cols + ["gap_pct_raw"])
    return gap_df, feature_cols


def run_daily_gap_experiments(raw_df: pd.DataFrame) -> dict[str, Any]:
    gap_df, feat_cols = _build_strict_open_time_gap_df(raw_df)
    X = gap_df[feat_cols].to_numpy(dtype=float)
    abs_gap = gap_df["open_only_abs_gap_pct"].to_numpy(dtype=float)
    abs_gap_atr = gap_df["open_only_abs_gap_atr"].to_numpy(dtype=float)
    fade_ret = gap_df["fade_ret_close"].to_numpy(dtype=float)

    out: dict[str, Any] = {
        "AAPL": {
            "total_valid_days": int(len(gap_df)),
            "n_open_time_features": int(len(feat_cols)),
            "setups": {},
        },
        "SPY": {
            "status": "unavailable_no_ohlc",
            "reason": "AAPL_ohlcv_extended.csv stores only SPY_Close (no SPY Open/High/Low). Synthetic OHLC is strictly prohibited.",
        },
        "QQQ": {
            "status": "unavailable_no_ohlc",
            "reason": "AAPL_ohlcv_extended.csv stores only QQQ_Close (no QQQ Open/High/Low). Synthetic OHLC is strictly prohibited.",
        },
    }

    slices = [
        ("abs_gap_ge_0p3pct", abs_gap >= 0.003),
        ("abs_gap_ge_0p5pct", abs_gap >= 0.005),
        ("abs_gap_0p3_to_2p0pct", (abs_gap >= 0.003) & (abs_gap <= 0.020)),
    ]
    targets = [
        ("intraday_partial_fill_50pct", "y_fill_50"),
        ("intraday_full_fill_100pct", "y_fill_100"),
        ("close_fade", "y_close_fade"),
        ("gap_and_go_close", "y_gap_and_go_close"),
    ]

    for sl_name, sl_mask in slices:
        n_sl = int(np.sum(sl_mask))
        # Descriptive full-sample base rates recorded purely as EDA note (never fed to models)
        sl_block: dict[str, Any] = {
            "total_events_2015_2026": n_sl,
            "targets": {},
        }
        for t_name, t_col in targets:
            y = gap_df[t_col].to_numpy(dtype=int)
            # Negative abs_gap_atr: smaller gaps are more likely to fill
            pers = abs_gap_atr if t_name == "gap_and_go_close" else -abs_gap_atr
            pers_label = "Gap-ATR Size Heuristic"
            res = _run_purged_binary_wf(
                X=X,
                y_raw=y,
                y_cont_for_train_median=None,
                horizon=1,
                initial_train_val=800,
                test_step=280,
                persistence_score=pers,
                persistence_name=pers_label,
                eval_mask=sl_mask,
                fit_on_eval_mask_only=True,
                extra_return_arrays={"fade_ret": fade_ret} if t_name == "close_fade" else None,
            )
            sl_block["targets"][t_name] = res
        out["AAPL"]["setups"][sl_name] = sl_block
        print(f"  [Exp 2] AAPL {sl_name} complete", flush=True)

    return out


# ===========================================================================
# Experiment 3: Intraday Session Patterns & Gap Replication (AAPL_1h_730d.csv)
# ===========================================================================
def _build_session_table_from_1h(df_1h: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate regular 7-bar sessions (09:30-15:30 ET) into a clean session-level
    table with strictly separated causal feature blocks (open, after-1h, after-2h)
    and forward session outcome targets.
    """
    df = df_1h.copy()
    df["Datetime"] = pd.to_datetime(df["Datetime"])
    df = df.sort_values("Datetime").reset_index(drop=True)
    df["date"] = df["Datetime"].dt.normalize()
    df["hm"] = df["Datetime"].dt.strftime("%H:%M")

    rows: list[dict[str, Any]] = []
    expected_times = ["09:30", "10:30", "11:30", "12:30", "13:30", "14:30", "15:30"]
    for dt, grp in df.groupby("date", sort=True):
        grp = grp.sort_values("Datetime")
        if list(grp["hm"]) != expected_times:
            # Skip scheduled half-days (3 bars) and single incomplete 6-bar session
            continue

        o = grp["Open"].to_numpy(dtype=float)
        h = grp["High"].to_numpy(dtype=float)
        l = grp["Low"].to_numpy(dtype=float)
        c = grp["Close"].to_numpy(dtype=float)
        v = grp["Volume"].to_numpy(dtype=float)

        rows.append(
            {
                "date": dt,
                "day_open": o[0],
                "day_high": float(np.max(h)),
                "day_low": float(np.min(l)),
                "day_close": c[-1],
                "day_vol": float(np.sum(v)),
                "h1_open": o[0],
                "h1_high": h[0],
                "h1_low": l[0],
                "h1_close": c[0],
                "h1_vol": v[0],
                "h2_high": float(np.max(h[:2])),
                "h2_low": float(np.min(l[:2])),
                "h2_close": c[1],
                "h2_vol": float(np.sum(v[:2])),
                "rest_after_h1_high": float(np.max(h[1:])),
                "rest_after_h1_low": float(np.min(l[1:])),
                "rest_after_h2_high": float(np.max(h[2:])),
                "rest_after_h2_low": float(np.min(l[2:])),
                "last_h_open": o[-1],
                "last_h_high": h[-1],
                "last_h_low": l[-1],
                "last_h_close": c[-1],
                "last_h_vol": v[-1],
            }
        )

    sess = pd.DataFrame(rows).set_index("date").sort_index()
    prev_c = sess["day_close"].shift(1).clip(lower=1e-8)
    prev_o = sess["day_open"].shift(1).clip(lower=1e-8)
    prev_h = sess["day_high"].shift(1)
    prev_l = sess["day_low"].shift(1)

    # Prior-day & overnight open-time features
    sess["overnight_gap_pct"] = (sess["day_open"] - prev_c) / prev_c
    sess["abs_gap_pct"] = sess["overnight_gap_pct"].abs()
    sess["gap_dir"] = np.sign(sess["overnight_gap_pct"])
    sess["prev_day_ret"] = (prev_c - prev_o) / prev_o
    sess["prev_day_cc_ret"] = sess["day_close"].pct_change(1).shift(1)
    sess["prev_day_range_pct"] = (prev_h - prev_l) / prev_c
    sess["prev_last_h_ret"] = ((sess["last_h_close"] - sess["last_h_open"]) / sess["last_h_open"].clip(lower=1e-8)).shift(1)
    sess["prev_rv5"] = sess["day_close"].pct_change(1).rolling(5).std().shift(1) * ANNUALIZE
    sess["prev_rv20"] = sess["day_close"].pct_change(1).rolling(20).std().shift(1) * ANNUALIZE
    prev_sma20 = sess["day_close"].rolling(20).mean().shift(1).clip(lower=1e-8)
    sess["prev_close_vs_sma20"] = (prev_c - prev_sma20) / prev_sma20
    prev_tr = np.maximum(prev_h - prev_l, np.maximum((prev_h - prev_c.shift(1)).abs(), (prev_l - prev_c.shift(1)).abs()))
    sess["prev_atr14"] = prev_tr.ewm(alpha=1.0 / 14.0, min_periods=14, adjust=False).mean()
    sess["gap_atr"] = (sess["day_open"] - prev_c) / sess["prev_atr14"].clip(lower=1e-6)
    sess["abs_gap_atr"] = sess["gap_atr"].abs()

    dow = sess.index.dayofweek.to_numpy(dtype=float)
    sess["dow_sin"] = np.sin(2.0 * math.pi * dow / 5.0)
    sess["dow_cos"] = np.cos(2.0 * math.pi * dow / 5.0)

    # First-hour features (strictly available at 10:30 close of bar 0)
    h1_rng = (sess["h1_high"] - sess["h1_low"]).clip(lower=1e-8)
    sess["h1_ret"] = (sess["h1_close"] - sess["h1_open"]) / sess["h1_open"].clip(lower=1e-8)
    sess["h1_abs_ret"] = sess["h1_ret"].abs()
    sess["h1_dir"] = np.sign(sess["h1_ret"])
    sess["h1_range_pct"] = (sess["h1_high"] - sess["h1_low"]) / sess["h1_open"].clip(lower=1e-8)
    sess["h1_body_ratio"] = (sess["h1_close"] - sess["h1_open"]).abs() / h1_rng
    sess["h1_close_loc"] = (sess["h1_close"] - sess["h1_low"]) / h1_rng
    h1_vol_ma20 = sess["h1_vol"].rolling(20, min_periods=10).mean().shift(1).clip(lower=1.0)
    h1_rng_ma20 = sess["h1_range_pct"].rolling(20, min_periods=10).mean().shift(1).clip(lower=1e-6)
    sess["h1_vol_ratio_20d"] = sess["h1_vol"] / h1_vol_ma20
    sess["h1_range_ratio_20d"] = sess["h1_range_pct"] / h1_rng_ma20
    sess["h1_range_vs_prev_atr"] = (sess["h1_high"] - sess["h1_low"]) / sess["prev_atr14"].clip(lower=1e-6)
    sess["h1_vs_gap_agree"] = (sess["h1_dir"] == sess["gap_dir"]).astype(float)
    sess["h1_vol_high_flag"] = (sess["h1_vol_ratio_20d"] >= 1.15).astype(float)

    # First-2-hour features (strictly available at 11:30 close of bar 1)
    h2_rng = (sess["h2_high"] - sess["h2_low"]).clip(lower=1e-8)
    sess["h2_ret"] = (sess["h2_close"] - sess["h1_open"]) / sess["h1_open"].clip(lower=1e-8)
    sess["h2_abs_ret"] = sess["h2_ret"].abs()
    sess["h2_dir"] = np.sign(sess["h2_ret"])
    sess["h2_range_pct"] = (sess["h2_high"] - sess["h2_low"]) / sess["h1_open"].clip(lower=1e-8)
    sess["h2_close_loc"] = (sess["h2_close"] - sess["h2_low"]) / h2_rng
    h2_vol_ma20 = sess["h2_vol"].rolling(20, min_periods=10).mean().shift(1).clip(lower=1.0)
    sess["h2_vol_ratio_20d"] = sess["h2_vol"] / h2_vol_ma20

    # Targets (strictly outcome values -- NEVER passed into feature lists)
    sess["full_day_ret"] = (sess["day_close"] - sess["day_open"]) / sess["day_open"].clip(lower=1e-8)
    sess["full_day_up"] = (sess["day_close"] > sess["day_open"]).astype(int)
    sess["full_day_range_pct"] = (sess["day_high"] - sess["day_low"]) / sess["day_open"].clip(lower=1e-8)
    sess["rest_after_h1_ret"] = (sess["day_close"] - sess["h1_close"]) / sess["h1_close"].clip(lower=1e-8)
    sess["rest_after_h1_up"] = (sess["day_close"] > sess["h1_close"]).astype(int)
    sess["rest_after_h1_range_pct"] = (sess["rest_after_h1_high"] - sess["rest_after_h1_low"]) / sess["h1_close"].clip(lower=1e-8)
    sess["rest_after_h2_ret"] = (sess["day_close"] - sess["h2_close"]) / sess["h2_close"].clip(lower=1e-8)
    sess["last_h_ret"] = (sess["last_h_close"] - sess["last_h_open"]) / sess["last_h_open"].clip(lower=1e-8)
    sess["last_h_range_pct"] = (sess["last_h_high"] - sess["last_h_low"]) / sess["last_h_open"].clip(lower=1e-8)

    # Gap-fill replication outcomes on 1H sessions
    gap_mid = prev_c + 0.5 * (sess["day_open"] - prev_c)
    sess["y_gap_fill_50"] = np.where(
        sess["overnight_gap_pct"] > 0,
        (sess["day_low"] <= gap_mid).astype(int),
        np.where(sess["overnight_gap_pct"] < 0, (sess["day_high"] >= gap_mid).astype(int), 0),
    )
    sess["y_gap_close_fade"] = np.where(
        sess["overnight_gap_pct"] > 0,
        (sess["day_close"] < sess["day_open"]).astype(int),
        np.where(sess["overnight_gap_pct"] < 0, (sess["day_close"] > sess["day_open"]).astype(int), 0),
    )
    sess["y_h1_cont_full_day"] = ((sess["h1_ret"] * sess["full_day_ret"]) > 0).astype(int)
    sess["y_h1_cont_rest_of_day"] = ((sess["h1_ret"] * sess["rest_after_h1_ret"]) > 0).astype(int)
    sess["y_h1_cont_last_h"] = ((sess["h1_ret"] * sess["last_h_ret"]) > 0).astype(int)
    sess["y_h2_cont_full_day"] = ((sess["h2_ret"] * sess["full_day_ret"]) > 0).astype(int)
    sess["y_h2_cont_rest_of_day"] = ((sess["h2_ret"] * sess["rest_after_h2_ret"]) > 0).astype(int)

    sess = sess.replace([np.inf, -np.inf], np.nan).dropna()
    return sess


def run_intraday_session_experiments(df_1h: pd.DataFrame) -> dict[str, Any]:
    sess = _build_session_table_from_1h(df_1h)

    open_cols = [
        "overnight_gap_pct",
        "abs_gap_pct",
        "gap_dir",
        "gap_atr",
        "abs_gap_atr",
        "prev_day_ret",
        "prev_day_cc_ret",
        "prev_day_range_pct",
        "prev_last_h_ret",
        "prev_rv5",
        "prev_rv20",
        "prev_close_vs_sma20",
        "dow_sin",
        "dow_cos",
    ]
    h1_cols = open_cols + [
        "h1_ret",
        "h1_abs_ret",
        "h1_dir",
        "h1_range_pct",
        "h1_body_ratio",
        "h1_close_loc",
        "h1_vol_ratio_20d",
        "h1_range_ratio_20d",
        "h1_range_vs_prev_atr",
        "h1_vs_gap_agree",
        "h1_vol_high_flag",
    ]
    h2_cols = h1_cols + [
        "h2_ret",
        "h2_abs_ret",
        "h2_dir",
        "h2_range_pct",
        "h2_close_loc",
        "h2_vol_ratio_20d",
    ]

    X_open = sess[open_cols].to_numpy(dtype=float)
    X_h1 = sess[h1_cols].to_numpy(dtype=float)
    X_h2 = sess[h2_cols].to_numpy(dtype=float)

    abs_gap = sess["abs_gap_pct"].to_numpy(dtype=float)
    h1_vol_high = sess["h1_vol_ratio_20d"].to_numpy(dtype=float) >= 1.0
    h1_dir = sess["h1_dir"].to_numpy(dtype=float)
    h1_abs_ret = sess["h1_abs_ret"].to_numpy(dtype=float)
    h1_rng = sess["h1_range_pct"].to_numpy(dtype=float)
    h2_dir = sess["h2_dir"].to_numpy(dtype=float)
    h2_abs_ret = sess["h2_abs_ret"].to_numpy(dtype=float)

    # Compact expanding WF sized for ~700 complete daily sessions (5 folds, ~95 sessions/test)
    init_tv = 240
    step = 95

    out: dict[str, Any] = {
        "n_complete_7bar_sessions": int(len(sess)),
        "start_date": str(sess.index.min().date()),
        "end_date": str(sess.index.max().date()),
        "setups": {
            "h1_dir_to_full_day_direction_target_up": _run_purged_binary_wf(
                X=X_h1,
                y_raw=sess["full_day_up"].to_numpy(dtype=int),
                y_cont_for_train_median=None,
                horizon=1,
                initial_train_val=init_tv,
                test_step=step,
                persistence_score=h1_dir * h1_abs_ret,
                persistence_name="First-Hour Return Persistence",
            ),
            "h1_dir_continues_to_full_day_close": _run_purged_binary_wf(
                X=X_h1,
                y_raw=sess["y_h1_cont_full_day"].to_numpy(dtype=int),
                y_cont_for_train_median=None,
                horizon=1,
                initial_train_val=init_tv,
                test_step=step,
                persistence_score=h1_abs_ret,
                persistence_name="First-Hour Move Magnitude",
            ),
            "h1_dir_continues_rest_of_day_zero_overlap": _run_purged_binary_wf(
                X=X_h1,
                y_raw=sess["y_h1_cont_rest_of_day"].to_numpy(dtype=int),
                y_cont_for_train_median=None,
                horizon=1,
                initial_train_val=init_tv,
                test_step=step,
                persistence_score=h1_abs_ret,
                persistence_name="First-Hour Move Magnitude",
            ),
            "h1_dir_continues_last_hour_zero_overlap": _run_purged_binary_wf(
                X=X_h1,
                y_raw=sess["y_h1_cont_last_h"].to_numpy(dtype=int),
                y_cont_for_train_median=None,
                horizon=1,
                initial_train_val=init_tv,
                test_step=step,
                persistence_score=h1_abs_ret,
                persistence_name="First-Hour Move Magnitude",
            ),
            "h2_dir_continues_to_full_day_close": _run_purged_binary_wf(
                X=X_h2,
                y_raw=sess["y_h2_cont_full_day"].to_numpy(dtype=int),
                y_cont_for_train_median=None,
                horizon=1,
                initial_train_val=init_tv,
                test_step=step,
                persistence_score=h2_abs_ret,
                persistence_name="First-2H Move Magnitude",
            ),
            "h2_dir_continues_rest_of_day_zero_overlap": _run_purged_binary_wf(
                X=X_h2,
                y_raw=sess["y_h2_cont_rest_of_day"].to_numpy(dtype=int),
                y_cont_for_train_median=None,
                horizon=1,
                initial_train_val=init_tv,
                test_step=step,
                persistence_score=h2_abs_ret,
                persistence_name="First-2H Move Magnitude",
            ),
            "h1_features_full_day_range_gt_train_median": _run_purged_binary_wf(
                X=X_h1,
                y_raw=None,
                y_cont_for_train_median=sess["full_day_range_pct"].to_numpy(dtype=float),
                horizon=1,
                initial_train_val=init_tv,
                test_step=step,
                persistence_score=h1_rng,
                persistence_name="First-Hour Range Persistence",
            ),
            "h1_high_vol_subset_full_day_range_gt_train_median": _run_purged_binary_wf(
                X=X_h1,
                y_raw=None,
                y_cont_for_train_median=sess["full_day_range_pct"].to_numpy(dtype=float),
                horizon=1,
                initial_train_val=init_tv,
                test_step=step,
                persistence_score=h1_rng,
                persistence_name="First-Hour Range Persistence",
                eval_mask=h1_vol_high,
                fit_on_eval_mask_only=False,
            ),
            "h1_features_rest_of_day_range_gt_train_median_zero_overlap": _run_purged_binary_wf(
                X=X_h1,
                y_raw=None,
                y_cont_for_train_median=sess["rest_after_h1_range_pct"].to_numpy(dtype=float),
                horizon=1,
                initial_train_val=init_tv,
                test_step=step,
                persistence_score=h1_rng,
                persistence_name="First-Hour Range Persistence",
            ),
            "h1_features_last_hour_range_gt_train_median_zero_overlap": _run_purged_binary_wf(
                X=X_h1,
                y_raw=None,
                y_cont_for_train_median=sess["last_h_range_pct"].to_numpy(dtype=float),
                horizon=1,
                initial_train_val=init_tv,
                test_step=step,
                persistence_score=h1_rng,
                persistence_name="First-Hour Range Persistence",
            ),
            "session_gap_ge_0p3pct_fill_50pct_replication": _run_purged_binary_wf(
                X=X_open,
                y_raw=sess["y_gap_fill_50"].to_numpy(dtype=int),
                y_cont_for_train_median=None,
                horizon=1,
                initial_train_val=init_tv,
                test_step=step,
                persistence_score=-sess["abs_gap_atr"].to_numpy(dtype=float),
                persistence_name="Gap-ATR Size Heuristic",
                eval_mask=abs_gap >= 0.003,
                fit_on_eval_mask_only=True,
            ),
            "session_gap_ge_0p3pct_close_fade_replication": _run_purged_binary_wf(
                X=X_open,
                y_raw=sess["y_gap_close_fade"].to_numpy(dtype=int),
                y_cont_for_train_median=None,
                horizon=1,
                initial_train_val=init_tv,
                test_step=step,
                persistence_score=-sess["abs_gap_atr"].to_numpy(dtype=float),
                persistence_name="Gap-ATR Size Heuristic",
                eval_mask=abs_gap >= 0.003,
                fit_on_eval_mask_only=True,
            ),
        },
        "descriptive_unconditional_rates_pct": {
            "h1_matches_full_day_dir": round(100.0 * float(sess["y_h1_cont_full_day"].mean()), 2),
            "h1_matches_rest_of_day_dir_zero_overlap": round(100.0 * float(sess["y_h1_cont_rest_of_day"].mean()), 2),
            "h1_matches_last_hour_dir_zero_overlap": round(100.0 * float(sess["y_h1_cont_last_h"].mean()), 2),
            "h2_matches_full_day_dir": round(100.0 * float(sess["y_h2_cont_full_day"].mean()), 2),
            "h2_matches_rest_of_day_dir_zero_overlap": round(100.0 * float(sess["y_h2_cont_rest_of_day"].mean()), 2),
            "gap_ge_0p3pct_fill_50pct_rate": round(100.0 * float(sess.loc[abs_gap >= 0.003, "y_gap_fill_50"].mean()), 2),
            "gap_ge_0p5pct_fill_50pct_rate": round(100.0 * float(sess.loc[abs_gap >= 0.005, "y_gap_fill_50"].mean()), 2),
        },
    }
    return out


# ===========================================================================
# Qualification Collector
# ===========================================================================
def _collect_hits(
    squeeze_res: dict[str, Any],
    gap_res: dict[str, Any],
    intraday_res: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """
    Separate:
      - `achieved_70_plus`: strictly Acc >= 70.0%, BalAcc >= 70.0%, ROC_AUC >= 0.70,
        N_OOS >= 100, p_vs_50 < 1e-4, AND Acc > Majority_Base_Rate_pct.
      - `raw_acc_70_plus_base_rate_driven`: Acc >= 70.0%, N_OOS >= 100, p_vs_50 < 1e-4
        where BalAcc < 70.0% or AUC < 0.70 or driven primarily by natural base rate
        (logged transparently so base-rate effects are never confused with alpha).
    """
    strict_hits: list[dict[str, Any]] = []
    base_rate_hits: list[dict[str, Any]] = []

    def _inspect_block(family: str, asset: str, setup: str, block: dict[str, Any]) -> None:
        if block.get("status") != "ok":
            return
        for mname, mres in block.get("models", {}).items():
            fm = mres["full_oos"]
            nov = mres["non_overlapping"]
            auc = fm["ROC_AUC"]
            if fm["Acc_pct"] >= 70.0 and fm["N_OOS"] >= 100 and fm["p_vs_50"] < 1e-4:
                rec = {
                    "family": family,
                    "asset": asset,
                    "setup": setup,
                    "model": mname,
                    "coverage_mode": "100%_full_oos",
                    "N_OOS": fm["N_OOS"],
                    "Acc_pct": fm["Acc_pct"],
                    "BalAcc_pct": fm["BalAcc_pct"],
                    "ROC_AUC": auc,
                    "MCC": fm["MCC"],
                    "Majority_Base_Rate_pct": fm["Majority_Base_Rate_pct"],
                    "Beat_Majority_pp": round(fm["Acc_pct"] - fm["Majority_Base_Rate_pct"], 2),
                    "p_vs_50": fm["p_vs_50"],
                    "p_vs_base": fm["p_vs_base"],
                    "NonOverlap_N": nov["N_OOS"],
                    "NonOverlap_Acc_pct": nov["Acc_pct"],
                    "NonOverlap_BalAcc_pct": nov["BalAcc_pct"],
                }
                if (
                    fm["BalAcc_pct"] >= 70.0
                    and auc is not None
                    and auc >= 0.70
                    and fm["Acc_pct"] > fm["Majority_Base_Rate_pct"]
                ):
                    strict_hits.append(rec)
                else:
                    base_rate_hits.append(rec)

            for sb in mres.get("selective_gating", []):
                s_auc = sb["ROC_AUC"]
                if sb["Acc_pct"] >= 70.0 and sb["N_OOS"] >= 100 and sb["p_vs_50"] < 1e-4:
                    srec = {
                        "family": family,
                        "asset": asset,
                        "setup": setup,
                        "model": mname,
                        "coverage_mode": f"val_gated_{sb['target_coverage_pct']}pct",
                        "realized_coverage_pct": sb["realized_coverage_pct"],
                        "N_OOS": sb["N_OOS"],
                        "Acc_pct": sb["Acc_pct"],
                        "BalAcc_pct": sb["BalAcc_pct"],
                        "ROC_AUC": s_auc,
                        "MCC": sb["MCC"],
                        "Majority_Base_Rate_pct": sb["Majority_Base_Rate_pct"],
                        "Beat_Majority_pp": round(sb["Acc_pct"] - sb["Majority_Base_Rate_pct"], 2),
                        "p_vs_50": sb["p_vs_50"],
                        "p_vs_base": sb["p_vs_base"],
                    }
                    if (
                        sb["BalAcc_pct"] >= 70.0
                        and s_auc is not None
                        and s_auc >= 0.70
                        and sb["Acc_pct"] > sb["Majority_Base_Rate_pct"]
                    ):
                        strict_hits.append(srec)
                    else:
                        base_rate_hits.append(srec)

    for asset, a_res in squeeze_res.items():
        for h_key, h_map in a_res["horizons"].items():
            for s_name, s_block in h_map.items():
                _inspect_block("squeeze", asset, f"{h_key}:{s_name}", s_block)

    for sl_name, sl_block in gap_res["AAPL"]["setups"].items():
        for t_name, t_block in sl_block["targets"].items():
            _inspect_block("overnight_gap", "AAPL", f"{sl_name}:{t_name}", t_block)

    for s_name, s_block in intraday_res["setups"].items():
        _inspect_block("intraday_1h", "AAPL_1H", s_name, s_block)

    strict_hits.sort(key=lambda r: (-r["BalAcc_pct"], -r["Acc_pct"], -r["N_OOS"]))
    base_rate_hits.sort(key=lambda r: (-r["Acc_pct"], -r["BalAcc_pct"], -r["N_OOS"]))
    return strict_hits, base_rate_hits


# ===========================================================================
# Prefix-Invariance Self-Check
# ===========================================================================
def verify_prefix_invariance(raw_df: pd.DataFrame) -> dict[str, Any]:
    """Assert build_causal_gap_squeeze_features matches on truncated prefixes."""
    full_f, cols = build_causal_gap_squeeze_features(raw_df, target_col="Close", use_ohlc=True)
    max_abs_diff = 0.0
    checked_cuts: list[int] = []
    for cut in (1200, 2000, len(raw_df) - 100):
        pref_raw = raw_df.iloc[:cut].copy()
        pref_f, _ = build_causal_gap_squeeze_features(pref_raw, target_col="Close", use_ohlc=True)
        common_idx = full_f.index.intersection(pref_f.index)
        diff = np.max(np.abs(full_f.loc[common_idx, cols].to_numpy(dtype=float) - pref_f.loc[common_idx, cols].to_numpy(dtype=float)))
        max_abs_diff = max(max_abs_diff, float(diff))
        checked_cuts.append(int(cut))
    passed = max_abs_diff < 1e-10
    if not passed:
        raise AssertionError(f"Prefix-invariance check failed: max_abs_diff={max_abs_diff}")
    return {"passed": bool(passed), "checked_prefix_lengths": checked_cuts, "max_abs_diff": float(f"{max_abs_diff:.3e}")}


# ===========================================================================
# Main Entrypoint
# ===========================================================================
def main() -> None:
    t0 = time.time()
    if not DAILY_DATA_PATH.exists():
        raise FileNotFoundError(f"Missing daily dataset: {DAILY_DATA_PATH}")
    if not INTRADAY_DATA_PATH.exists():
        raise FileNotFoundError(f"Missing intraday dataset: {INTRADAY_DATA_PATH}")

    raw_df = pd.read_csv(DAILY_DATA_PATH, index_col=0, parse_dates=True)
    raw_df.index = pd.to_datetime(raw_df.index).tz_localize(None).normalize()
    raw_df = raw_df.sort_index()

    df_1h = pd.read_csv(INTRADAY_DATA_PATH)
    print(
        f"[Gap & Squeeze] Loaded daily={raw_df.shape} ({raw_df.index.min().date()}->{raw_df.index.max().date()}) "
        f"| 1h={df_1h.shape}",
        flush=True,
    )

    pref_check = verify_prefix_invariance(raw_df)
    print(f"[Prefix Invariance] passed={pref_check['passed']} max_abs_diff={pref_check['max_abs_diff']}", flush=True)

    t1 = time.time()
    squeeze_res = run_squeeze_experiments(raw_df)
    print(f"[Exp 1: Squeeze] complete in {time.time() - t1:.1f}s", flush=True)

    t2 = time.time()
    gap_res = run_daily_gap_experiments(raw_df)
    print(f"[Exp 2: Daily Gap] complete in {time.time() - t2:.1f}s", flush=True)

    t3 = time.time()
    intraday_res = run_intraday_session_experiments(df_1h)
    print(f"[Exp 3: Intraday 1H] complete in {time.time() - t3:.1f}s", flush=True)

    strict_hits, base_rate_hits = _collect_hits(squeeze_res, gap_res, intraday_res)
    elapsed = round(time.time() - t0, 1)

    payload: dict[str, Any] = {
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "runtime_sec": elapsed,
        "datasets": {
            "daily": {
                "path": "raw_data/prices/AAPL_ohlcv_extended.csv",
                "rows": int(raw_df.shape[0]),
                "cols": int(raw_df.shape[1]),
                "start_date": str(raw_df.index.min().date()),
                "end_date": str(raw_df.index.max().date()),
                "spy_qqq_note": "SPY_Close and QQQ_Close only (no OHLC columns for SPY/QQQ).",
            },
            "intraday_1h": {
                "path": "raw_data/prices/AAPL_1h_730d.csv",
                "rows": int(df_1h.shape[0]),
                "cols": int(df_1h.shape[1]),
                "complete_7bar_sessions": intraday_res["n_complete_7bar_sessions"],
            },
        },
        "prefix_invariance_check": pref_check,
        "protocol": {
            "validation": "Chronological expanding purged walk-forward (make_purged_walkforward_splits).",
            "anti_leakage_guarantees": [
                "build_causal_gap_squeeze_features(df) verified prefix-invariant across truncated prefixes.",
                "RobustScaler, binary expansion medians, and heuristic calibration fitted strictly on fold train_idx.",
                "Ensemble blend weight, decision threshold, and selective conviction cutoffs fitted strictly on fold val_idx.",
                "Experiment 2 uses strictly market-open features (Open[t] + shifted t-1 features); zero same-day High/Low/Close/Volume.",
                "Experiment 3 separates overlapping full-day targets from strictly non-overlapping post-open/last-hour targets.",
            ],
            "qualification_criteria_strict": {
                "Acc_pct_min": 70.0,
                "BalAcc_pct_min": 70.0,
                "ROC_AUC_min": 0.70,
                "N_OOS_min": 100,
                "p_vs_50_max": 1e-4,
                "must_beat_majority_baseline": True,
            },
        },
        "achieved_70_plus_count": len(strict_hits),
        "achieved_70_plus": strict_hits,
        "raw_acc_70_plus_base_rate_driven_count": len(base_rate_hits),
        "raw_acc_70_plus_base_rate_driven": base_rate_hits[:30],
        "experiments": {
            "squeeze_expansion": squeeze_res,
            "daily_overnight_gap": gap_res,
            "intraday_1h_session": intraday_res,
        },
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")

    print("\n" + "=" * 96)
    print(f"GAP & SQUEEZE STUDY COMPLETE in {elapsed:.1f}s | Saved: {OUT_JSON}")
    print(f"STRICT 70%+ hits (Acc>=70, BalAcc>=70, AUC>=0.70, N>=100, p50<1e-4, >maj): {len(strict_hits)}")
    print(f"Raw >=70% base-rate/unbalanced hits (logged separately for honesty): {len(base_rate_hits)}")
    print("=" * 96)
    for r in strict_hits[:20]:
        print(
            f"  [STRICT] {r['family']:13s} | {r['asset']:7s} | {r['setup']:46s} | {r['model']:24s} | "
            f"{r['coverage_mode']:17s} | N={r['N_OOS']:4d} | Acc={r['Acc_pct']:5.2f}% | Bal={r['BalAcc_pct']:5.2f}% | "
            f"AUC={r['ROC_AUC']:.4f} | Maj={r['Majority_Base_Rate_pct']:5.2f}% | p50={r['p_vs_50']}"
        )
    print("-" * 96)
    for r in base_rate_hits[:10]:
        print(
            f"  [BASE-R] {r['family']:13s} | {r['asset']:7s} | {r['setup']:46s} | {r['model']:24s} | "
            f"{r['coverage_mode']:17s} | N={r['N_OOS']:4d} | Acc={r['Acc_pct']:5.2f}% | Bal={r['BalAcc_pct']:5.2f}% | "
            f"AUC={r['ROC_AUC']} | Maj={r['Majority_Base_Rate_pct']:5.2f}%"
        )


if __name__ == "__main__":
    main()
