"""
StockSentinel FYP — Strictly Leak-Free 70%+ Directional Breakthrough Study
---------------------------------------------------------------------------
Evaluates three strictly causal, purged, expanding walk-forward directional
tracks to identify genuine, statistically significant setups reaching >= 70.0%
out-of-sample directional accuracy (N >= 30, exact binomial tests vs 50% and
vs majority/drift base rate):

  Track 1 — Selective High-Conviction Directional T+1
      1A. FYP Holdout (N=154, saved AAPL_lstm_sentiment.keras) + Dataset A
          (2016–2020 + cutoff-aligned FinBERT, 7 purged expanding WF folds).
          Combines LSTM+FinBERT probabilities, LWMA(5/10) Volatility-Envelope
          Pullback signals, Microstructure Price Action, and calibrated
          meta-classifiers (Logistic L2, HistGB, Soft-Voting Blend, and
          meta-labeling correctness gate) with val-frozen conviction cutoffs.
      1B. Dataset B (2015–2026 extended AAPL + cross-asset, 7 purged WF folds).
          Filters LWMA(5/10) Volatility-Envelope Pullback Re-Entry signals
          with strictly causal secular regime (EMA50/SMA200), VIX regime,
          SPY/QQQ relative strength, and val-calibrated meta-conviction gates.

  Track 2 — Causal Oversold Dip-in-Uptrend / Volatility-Envelope Mean-Reversion
      Horizons H in {1, 3, 5} trading days on AAPL, plus identical out-of-sample
      cross-asset validation on SPY_Close and QQQ_Close from
      raw_data/prices/AAPL_ohlcv_extended.csv. Thresholds, VIX quantiles, and
      meta-classifiers (Logistic L2 + HistGB + PyTorch LSTM) are fitted
      strictly inside each expanding train/val fold. Reports BOTH full purged
      OOS and strictly non-overlapping (minimum H-bar cooldown) trade metrics.

  Track 3 — Purged Multi-Horizon Swing Trend
      Horizons H in {20, 40, 60} trading days on Dataset B (7 purged expanding
      WF folds) comparing Always-Up (Drift), Causal Regime Filter, Logistic L2,
      HistGradientBoosting, PyTorch LSTM-Trend, and Selective High-Conviction
      Regime Ensemble across BOTH full purged OOS and strictly non-overlapping
      (step=H) blocks. Also reports cross-asset SPY/QQQ swing regime checks.

Strict anti-leakage guarantees:
  - Every RobustScaler, quantile, threshold, conviction cutoff, and blend
    weight is fitted strictly on train_idx / val_idx inside each fold.
  - Every horizon H >= 1 uses make_purged_walkforward_splits ensuring
    max(train_idx) + H <= min(val_idx) and max(val_idx) + H <= min(test_idx).
  - Runtime prefix-invariance perturbation check verifies
    build_causal_directional_features(df) accesses zero future bars (> t).

Outputs:
  - StockSentinel_FYP/results/breakthrough_70_directional.json (allow_nan=False)
"""

from __future__ import annotations

import copy
import json
import math
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

MPL_CACHE = ROOT / ".mpl_cache"
MPL_CACHE.mkdir(parents=True, exist_ok=True)
(MPL_CACHE / "keras").mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MPL_CACHE))
os.environ.setdefault("KERAS_HOME", str(MPL_CACHE / "keras"))
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy import stats
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    balanced_accuracy_score,
    matthews_corrcoef,
    roc_auc_score,
)
from sklearn.preprocessing import RobustScaler

from src.advanced_targets import make_purged_walkforward_splits
from src.candlestick_rules import (
    compute_envelope_channel_features,
    detect_engulfing,
    detect_price_action_structure,
    detect_sr_sbr_rbs_trendlines,
)
from src.features import SENTIMENT_FEATURES
from src.walkforward import load_dataset_a

torch.set_num_threads(1)

EXT_CSV = ROOT / "raw_data" / "prices" / "AAPL_ohlcv_extended.csv"
FEATURES_CSV = ROOT / "processed_data" / "AAPL_features.csv"
SEQUENCES_NPZ = ROOT / "processed_data" / "AAPL_sequences.npz"
SAVED_HYBRID_KERAS = ROOT / "saved_models" / "AAPL_lstm_sentiment.keras"
OUT_JSON = ROOT / "results" / "breakthrough_70_directional.json"

SELECTIVE_COVERAGES_1A = [100, 50, 35, 25, 20, 15, 10]
SELECTIVE_COVERAGES_1B = [100, 50, 35, 25, 20, 15]
SELECTIVE_COVERAGES_3 = [100, 75, 60, 50]


# ===========================================================================
# Utility & Statistical Helpers
# ===========================================================================
def _safe_float(val: float | int | None, ndigits: int = 4) -> float | None:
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


def _sanitize_for_json(obj: Any) -> Any:
    """Recursively convert numpy types and guarantee strictly finite JSON."""
    if isinstance(obj, dict):
        return {str(k): _sanitize_for_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_for_json(v) for v in obj]
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        fv = float(obj)
        return None if not math.isfinite(fv) else fv
    return obj


def _eval_binary(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray | None = None,
    base_rate: float | None = None,
    n_total: int | None = None,
) -> dict[str, Any]:
    """Compute exact directional classification metrics & binomial tests."""
    y_t = np.asarray(y_true, dtype=int)
    y_p = np.asarray(y_pred, dtype=int)
    n = int(len(y_t))
    cov_pct = 100.0 * n / max(int(n_total), 1) if n_total is not None else 100.0

    if n == 0:
        return {
            "N": 0,
            "Coverage_pct": round(cov_pct, 2),
            "Hits": 0,
            "DirAcc_pct": 0.0,
            "BalAcc_pct": 50.0,
            "ROC_AUC": None,
            "MCC": 0.0,
            "Actual_Up_Rate_pct": 0.0,
            "Pred_Up_Share_pct": 0.0,
            "p_vs_50": 1.0,
            "p_vs_base": 1.0,
        }

    hits = int(np.sum(y_t == y_p))
    acc = 100.0 * hits / n
    actual_up = float(np.mean(y_t))
    maj_p = float(base_rate) if base_rate is not None else max(actual_up, 1.0 - actual_up)
    maj_p = max(maj_p, 1.0 - maj_p) if base_rate is None else maj_p

    if len(np.unique(y_t)) == 2:
        bal = 100.0 * float(balanced_accuracy_score(y_t, y_p))
        mcc = _safe_float(matthews_corrcoef(y_t, y_p), 4) or 0.0
        auc = None
        if y_prob is not None:
            prob_arr = np.asarray(y_prob, dtype=np.float64)
            if np.all(np.isfinite(prob_arr)) and len(np.unique(prob_arr)) > 1:
                auc = _safe_float(roc_auc_score(y_t, prob_arr), 4)
    else:
        bal = 50.0
        mcc = 0.0
        auc = None

    return {
        "N": n,
        "Coverage_pct": round(cov_pct, 2),
        "Hits": hits,
        "DirAcc_pct": round(acc, 2),
        "BalAcc_pct": round(bal, 2),
        "ROC_AUC": auc,
        "MCC": mcc,
        "Actual_Up_Rate_pct": round(100.0 * actual_up, 2),
        "Pred_Up_Share_pct": round(100.0 * float(np.mean(y_p)), 2),
        "p_vs_50": round(_binom_p_greater(hits, n, 0.50), 8),
        "p_vs_base": round(_binom_p_greater(hits, n, maj_p), 8),
    }


def _apply_cooldown_mask(signal_mask: np.ndarray, horizon: int) -> np.ndarray:
    """Select strictly non-overlapping trades with minimum `horizon`-bar cooldown."""
    arr = np.asarray(signal_mask, dtype=bool)
    out = np.zeros_like(arr, dtype=bool)
    next_allowed = 0
    step = max(1, int(horizon))
    for i in range(len(arr)):
        if arr[i] and i >= next_allowed:
            out[i] = True
            next_allowed = i + step
    return out


def _per_fold_summary(
    fold_ids: np.ndarray,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    mask: np.ndarray | None = None,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    m = np.ones(len(y_true), dtype=bool) if mask is None else np.asarray(mask, dtype=bool)
    for fid in sorted(np.unique(fold_ids)):
        fm = m & (fold_ids == fid)
        nf = int(np.sum(fm))
        if nf == 0:
            rows.append({"fold": int(fid), "N": 0, "DirAcc_pct": None, "BalAcc_pct": None})
            continue
        acc = 100.0 * float(np.mean(y_true[fm] == y_pred[fm]))
        if len(np.unique(y_true[fm])) == 2:
            bal = round(100.0 * float(balanced_accuracy_score(y_true[fm], y_pred[fm])), 2)
        else:
            bal = None
        rows.append(
            {
                "fold": int(fid),
                "N": nf,
                "DirAcc_pct": round(acc, 2),
                "BalAcc_pct": bal,
            }
        )
    return rows


def _calibrate_threshold(
    y_val: np.ndarray,
    p_val: np.ndarray,
    metric: str = "bal_acc",
) -> float:
    """Calibrate binary decision threshold strictly on inner validation rows."""
    if len(y_val) < 10 or len(np.unique(y_val)) < 2:
        return 0.50
    best_t = 0.50
    best_score = -1e9
    for t in np.linspace(0.35, 0.70, 36):
        pred = (p_val >= t).astype(int)
        if metric == "acc":
            s = float(np.mean(y_val == pred))
        else:
            s = float(balanced_accuracy_score(y_val, pred))
        score = s - 0.005 * abs(t - 0.50)
        if score > best_score:
            best_score = score
            best_t = float(t)
    return round(best_t, 4)


def _find_simplex_weights(
    y_val: np.ndarray,
    probs_val_list: list[np.ndarray],
) -> tuple[float, ...]:
    """Find best convex blend weights strictly on inner validation rows."""
    m = len(probs_val_list)
    if m == 1:
        return (1.0,)
    has_both = len(np.unique(y_val)) == 2
    if m == 2:
        best_w = (0.5, 0.5)
        best_s = -1e9
        for w0 in (0.0, 0.2, 0.35, 0.5, 0.65, 0.8, 1.0):
            w1 = round(1.0 - w0, 2)
            blend = w0 * probs_val_list[0] + w1 * probs_val_list[1]
            if has_both and len(np.unique(blend)) > 1:
                s = float(roc_auc_score(y_val, blend))
            else:
                s = -float(np.mean((y_val - blend) ** 2))
            if s > best_s:
                best_s = s
                best_w = (w0, w1)
        return best_w

    best_w3 = (0.34, 0.33, 0.33)
    best_s = -1e9
    for w0 in (0.15, 0.25, 0.34, 0.50, 0.60):
        for w1 in (0.15, 0.25, 0.33, 0.50):
            w2 = round(1.0 - w0 - w1, 2)
            if w2 < 0.0 or w2 > 0.70:
                continue
            blend = w0 * probs_val_list[0] + w1 * probs_val_list[1] + w2 * probs_val_list[2]
            if has_both and len(np.unique(blend)) > 1:
                s = float(roc_auc_score(y_val, blend))
            else:
                s = -float(np.mean((y_val - blend) ** 2))
            if s > best_s:
                best_s = s
                best_w3 = (w0, w1, w2)
    return best_w3


def _build_sequences(X_2d: np.ndarray, indices: np.ndarray, lookback: int) -> np.ndarray:
    """Build strictly causal (N, lookback, F) sequences ending at each index."""
    n = len(indices)
    f = X_2d.shape[1]
    out = np.empty((n, lookback, f), dtype=np.float32)
    for k, idx in enumerate(indices):
        out[k] = X_2d[idx - lookback + 1 : idx + 1]
    return out


def _causal_wilder_rsi(close: pd.Series, period: int) -> pd.Series:
    """Strictly causal Wilder RSI using bars <= t only."""
    delta = close.diff()
    gain = delta.clip(lower=0.0).ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    loss = (-delta).clip(lower=0.0).ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    rs = gain / loss.replace(0.0, np.nan)
    rsi = 100.0 - 100.0 / (1.0 + rs)
    # Handle zero-loss (all gains) cleanly as 100, zero-gain & zero-loss as 50
    both_zero = (gain == 0.0) & (loss == 0.0)
    only_gain = (loss == 0.0) & (gain > 0.0)
    rsi = rsi.where(~only_gain, 100.0)
    rsi = rsi.where(~both_zero, 50.0)
    return rsi.fillna(50.0)


def _causal_rolling_pct_rank(arr: np.ndarray, window: int = 252) -> np.ndarray:
    """Strictly causal percentile rank of arr[t] within arr[max(0, t-window+1):t+1]."""
    n = len(arr)
    out = np.full(n, 0.5, dtype=np.float64)
    for t in range(n):
        val = arr[t]
        if not np.isfinite(val):
            continue
        start = max(0, t - window + 1)
        win = arr[start : t + 1]
        win = win[np.isfinite(win)]
        if len(win) >= 5:
            out[t] = float(np.mean(win <= val))
    return out


def _causal_consec_down(ret_1d: np.ndarray, cap: int = 10) -> np.ndarray:
    """Strictly causal count of consecutive negative 1-day returns ending at t."""
    n = len(ret_1d)
    out = np.zeros(n, dtype=np.float64)
    streak = 0
    for t in range(n):
        r = ret_1d[t]
        if np.isfinite(r) and r < 0.0:
            streak = min(streak + 1, cap)
        else:
            streak = 0
        out[t] = float(streak)
    return out


# ===========================================================================
# Reusable Strictly Causal Directional Feature Builder (Verifier Entry Point)
# ===========================================================================
CORE_ML_FEATURES: list[str] = [
    "ret_1d", "ret_2d", "ret_3d", "ret_5d", "ret_10d", "ret_20d", "ret_60d",
    "close_vs_sma20", "close_vs_sma50", "close_vs_sma200",
    "ema50_slope_5d", "sma200_slope_20d", "ema20_above_sma50",
    "rsi_2_norm", "rsi_5_norm", "rsi_14_norm",
    "zscore_20", "bb_pct_b", "bb_width_20", "consec_down",
    "drawdown_20", "drawdown_60",
    "rv5", "rv20", "rv60", "vol_ratio_5_20",
    "atr14_pct", "hl_range", "oc_return", "gap_return", "body_pos",
    "env_pullback_reentry_sig", "env_mid_cross_sig", "env_band_breakout_sig",
    "env_momentum_depletion_sig", "env_overextension_sig", "env_ema50_regime",
    "env_score", "fvg_fill_sig", "bos_choch_sig", "liq_sweep_sig",
    "engulfing_sig", "sr_support_bounce", "sr_resist_reject",
    "sbr_rbs_flip_sig", "trendline_sig",
]

CROSS_ASSET_EXTRA_FEATURES: list[str] = [
    "vix_level", "vix_chg_1d", "vix_chg_5d", "vix_z20", "vix_pct_rank_252",
    "spy_ret_1d", "spy_ret_5d", "spy_ret_20d", "aapl_rel_spy_5d", "aapl_rel_spy_20d",
    "spy_above_sma200",
    "qqq_ret_1d", "qqq_ret_5d", "qqq_ret_20d", "aapl_rel_qqq_5d", "aapl_rel_qqq_20d", "qqq_above_sma200",
    "tnx_chg_5d", "tnx_chg_20d",
]


def build_causal_directional_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Build strictly causal (bars <= t only) directional features for Track 1, 2, 3.

    Works on full OHLCV (+ optional SPY_Close, QQQ_Close, VIX_Close, TNX_Close)
    DataFrames. Every rolling window, EWM, volatility-envelope state tracker,
    microstructure PA detector, SR/SBR/RBS pivot tracker, and VIX percentile
    rank uses strictly historical/current bars <= t with ZERO lookahead.
    """
    if len(df) == 0:
        return pd.DataFrame(index=df.index)

    work = df.sort_index().copy()
    close = work["Close"].astype(float).clip(lower=1e-8)
    open_p = work["Open"].astype(float).clip(lower=1e-8) if "Open" in work.columns else close.copy()
    high = work["High"].astype(float).clip(lower=1e-8) if "High" in work.columns else close.copy()
    low = work["Low"].astype(float).clip(lower=1e-8) if "Low" in work.columns else close.copy()

    ohlc = pd.DataFrame(
        {"Open": open_p, "High": high, "Low": low, "Close": close},
        index=work.index,
    )
    if "Volume" in work.columns:
        ohlc["Volume"] = work["Volume"].astype(float)
    else:
        ohlc["Volume"] = 1.0

    feat = pd.DataFrame(index=work.index)
    feat["Close"] = close
    feat["Open"] = open_p
    feat["High"] = high
    feat["Low"] = low

    # Multi-horizon log returns
    prev_c = close.shift(1)
    for k in (1, 2, 3, 5, 10, 20, 60):
        feat[f"ret_{k}d"] = np.log(close / close.shift(k))

    # Trend / Secular Regime
    sma20 = close.rolling(20, min_periods=20).mean()
    sma50 = close.rolling(50, min_periods=50).mean()
    sma200 = close.rolling(200, min_periods=200).mean()
    ema20 = close.ewm(span=20, adjust=False, min_periods=20).mean()
    ema50 = close.ewm(span=50, adjust=False, min_periods=50).mean()

    feat["sma20"] = sma20
    feat["sma50"] = sma50
    feat["sma200"] = sma200
    feat["ema50"] = ema50
    feat["close_vs_sma20"] = (close / sma20) - 1.0
    feat["close_vs_sma50"] = (close / sma50) - 1.0
    feat["close_vs_sma200"] = (close / sma200) - 1.0
    feat["above_sma200"] = (close > sma200).astype(np.float64)
    feat["above_ema50"] = (close > ema50).astype(np.float64)
    feat["ema50_slope_5d"] = (ema50 / ema50.shift(5)) - 1.0
    feat["sma200_slope_20d"] = (sma200 / sma200.shift(20)) - 1.0
    feat["ema20_above_sma50"] = (ema20 > sma50).astype(np.float64)

    # Fast Oversold / Mean-Reversion Indicators
    rsi2 = _causal_wilder_rsi(close, 2)
    rsi5 = _causal_wilder_rsi(close, 5)
    rsi14 = _causal_wilder_rsi(close, 14)
    feat["rsi_2"] = rsi2
    feat["rsi_2_norm"] = (rsi2 - 50.0) / 50.0
    feat["rsi_5_norm"] = (rsi5 - 50.0) / 50.0
    feat["rsi_14_norm"] = (rsi14 - 50.0) / 50.0

    std20 = close.rolling(20, min_periods=20).std(ddof=0)
    bb_up = sma20 + 2.0 * std20
    bb_lo = sma20 - 2.0 * std20
    feat["bb_low_20"] = bb_lo
    feat["bb_up_20"] = bb_up
    feat["zscore_20"] = (close - sma20) / std20.replace(0.0, np.nan)
    feat["bb_pct_b"] = (close - bb_lo) / (bb_up - bb_lo).replace(0.0, np.nan)
    feat["bb_width_20"] = (bb_up - bb_lo) / sma20.replace(0.0, np.nan)
    feat["consec_down"] = _causal_consec_down(feat["ret_1d"].to_numpy(dtype=np.float64))
    feat["drawdown_20"] = (close / close.rolling(20, min_periods=1).max()) - 1.0
    feat["drawdown_60"] = (close / close.rolling(60, min_periods=1).max()) - 1.0

    # Volatility & Intraday Bar Geometry
    r1 = feat["ret_1d"]
    rv5 = r1.rolling(5, min_periods=5).std(ddof=0)
    rv20 = r1.rolling(20, min_periods=20).std(ddof=0)
    rv60 = r1.rolling(60, min_periods=60).std(ddof=0)
    feat["rv5"] = rv5
    feat["rv20"] = rv20
    feat["rv60"] = rv60
    feat["vol_ratio_5_20"] = rv5 / rv20.replace(0.0, np.nan)

    tr = pd.concat(
        [high - low, (high - prev_c).abs(), (low - prev_c).abs()],
        axis=1,
    ).max(axis=1)
    atr14 = tr.ewm(alpha=1.0 / 14.0, min_periods=14, adjust=False).mean()
    feat["atr14_pct"] = atr14 / close
    feat["hl_range"] = (high - low) / close
    feat["oc_return"] = np.log(close / open_p)
    feat["gap_return"] = np.log(open_p / prev_c.clip(lower=1e-8))
    feat["body_pos"] = (close - low) / (high - low).replace(0.0, np.nan)
    feat["body_pos"] = feat["body_pos"].fillna(0.5)

    # Strictly causal Bollinger-LWMA Volatility-Envelope signals
    env_df = compute_envelope_channel_features(ohlc, prefix="")
    for col in (
        "env_pullback_reentry_sig",
        "env_mid_cross_sig",
        "env_band_breakout_sig",
        "env_momentum_depletion_sig",
        "env_overextension_sig",
        "env_ema50_regime",
        "env_score",
    ):
        feat[col] = env_df[col].to_numpy(dtype=np.float64)

    # Strictly causal Microstructure Price Action (FVG, BOS/CHoCH, Liquidity Sweep)
    pa_df = detect_price_action_structure(ohlc)
    for col in ("fvg_fill_sig", "bos_choch_sig", "liq_sweep_sig"):
        feat[col] = pa_df[col].to_numpy(dtype=np.float64)

    # Strictly causal Engulfing & SR/SBR/RBS/Trendlines
    feat["engulfing_sig"] = detect_engulfing(open_p, high, low, close)
    sr_df = detect_sr_sbr_rbs_trendlines(ohlc)
    for col in ("sr_support_bounce", "sr_resist_reject", "sbr_rbs_flip_sig", "trendline_sig"):
        feat[col] = sr_df[col].to_numpy(dtype=np.float64)

    # Optional Cross-Asset / Macro features (all strictly causal <= t)
    if "VIX_Close" in work.columns:
        vix = work["VIX_Close"].astype(float).ffill().clip(lower=1e-6)
        feat["vix_level"] = vix
        feat["vix_chg_1d"] = np.log(vix / vix.shift(1))
        feat["vix_chg_5d"] = np.log(vix / vix.shift(5))
        vm20 = vix.rolling(20, min_periods=5).mean()
        vs20 = vix.rolling(20, min_periods=5).std(ddof=0).replace(0.0, np.nan)
        feat["vix_z20"] = ((vix - vm20) / vs20).fillna(0.0)
        feat["vix_pct_rank_252"] = _causal_rolling_pct_rank(vix.to_numpy(dtype=np.float64), window=252)

    if "SPY_Close" in work.columns:
        spy = work["SPY_Close"].astype(float).ffill().clip(lower=1e-6)
        spy_r5 = np.log(spy / spy.shift(5))
        spy_r20 = np.log(spy / spy.shift(20))
        spy_sma200 = spy.rolling(200, min_periods=200).mean()
        feat["spy_ret_1d"] = np.log(spy / spy.shift(1))
        feat["spy_ret_5d"] = spy_r5
        feat["spy_ret_20d"] = spy_r20
        feat["aapl_rel_spy_5d"] = feat["ret_5d"] - spy_r5
        feat["aapl_rel_spy_20d"] = feat["ret_20d"] - spy_r20
        feat["spy_above_sma200"] = (spy > spy_sma200).astype(np.float64)

    if "QQQ_Close" in work.columns:
        qqq = work["QQQ_Close"].astype(float).ffill().clip(lower=1e-6)
        qqq_r5 = np.log(qqq / qqq.shift(5))
        qqq_r20 = np.log(qqq / qqq.shift(20))
        qqq_sma200 = qqq.rolling(200, min_periods=200).mean()
        feat["qqq_ret_1d"] = np.log(qqq / qqq.shift(1))
        feat["qqq_ret_5d"] = qqq_r5
        feat["qqq_ret_20d"] = qqq_r20
        feat["aapl_rel_qqq_5d"] = feat["ret_5d"] - qqq_r5
        feat["aapl_rel_qqq_20d"] = feat["ret_20d"] - qqq_r20
        feat["qqq_above_sma200"] = (qqq > qqq_sma200).astype(np.float64)

    if "TNX_Close" in work.columns:
        tnx = work["TNX_Close"].astype(float).ffill()
        feat["tnx_chg_5d"] = tnx - tnx.shift(5)
        feat["tnx_chg_20d"] = tnx - tnx.shift(20)

    feat = feat.replace([np.inf, -np.inf], np.nan)
    return feat


def verify_prefix_invariance(df_ext: pd.DataFrame) -> dict[str, Any]:
    """Perturb all rows after cutoff t and verify zero change for rows <= t."""
    sample = df_ext.iloc[:600].copy()
    cutoff = 420
    perturbed = sample.copy()
    rng = np.random.default_rng(123)
    noise = rng.uniform(0.75, 1.35, size=(len(perturbed) - cutoff - 1,))
    for col in ("Open", "High", "Low", "Close"):
        perturbed[col] = perturbed[col].astype(np.float64)
        perturbed.iloc[cutoff + 1 :, perturbed.columns.get_loc(col)] *= noise
    if "Volume" in perturbed.columns:
        perturbed["Volume"] = perturbed["Volume"].astype(np.float64)
        perturbed.iloc[cutoff + 1 :, perturbed.columns.get_loc("Volume")] *= rng.uniform(0.5, 2.0, size=len(noise))
    for col in ("SPY_Close", "QQQ_Close", "VIX_Close", "TNX_Close"):
        if col in perturbed.columns:
            perturbed.iloc[cutoff + 1 :, perturbed.columns.get_loc(col)] *= rng.uniform(0.8, 1.2, size=len(noise))

    f_base = build_causal_directional_features(sample).iloc[: cutoff + 1]
    f_pert = build_causal_directional_features(perturbed).iloc[: cutoff + 1]

    max_diff = 0.0
    mismatched_cols: list[str] = []
    for col in f_base.columns:
        a = f_base[col].to_numpy(dtype=np.float64)
        b = f_pert[col].to_numpy(dtype=np.float64)
        both_nan = np.isnan(a) & np.isnan(b)
        diff_mask = ~both_nan
        if np.any(diff_mask):
            if np.any(np.isnan(a[diff_mask]) != np.isnan(b[diff_mask])):
                mismatched_cols.append(col)
                continue
            d = float(np.max(np.abs(a[diff_mask] - b[diff_mask])))
            if d > max_diff:
                max_diff = d
            if d > 1e-12:
                mismatched_cols.append(col)

    passed = len(mismatched_cols) == 0 and max_diff <= 1e-12
    assert passed, f"Prefix-invariance check FAILED on {mismatched_cols}, max_diff={max_diff}"
    return {
        "passed": passed,
        "cutoff_row": cutoff,
        "n_features_checked": int(len(f_base.columns)),
        "max_abs_diff": max_diff,
        "mismatched_cols": mismatched_cols,
    }


# ===========================================================================
# Lightweight CPU-Fast 2-Layer PyTorch LSTM Classifier (32 -> 16)
# ===========================================================================
class _CompactLSTM(nn.Module):
    def __init__(self, n_features: int, h1: int = 32, h2: int = 16, dropout: float = 0.30):
        super().__init__()
        self.lstm1 = nn.LSTM(n_features, h1, batch_first=True)
        self.ln1 = nn.LayerNorm(h1)
        self.drop1 = nn.Dropout(dropout)
        self.lstm2 = nn.LSTM(h1, h2, batch_first=True)
        self.ln2 = nn.LayerNorm(h2)
        self.drop2 = nn.Dropout(dropout)
        self.fc = nn.Linear(h2, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm1(x)
        out = self.drop1(self.ln1(out))
        out, _ = self.lstm2(out)
        out = self.drop2(self.ln2(out[:, -1, :]))
        return self.fc(out).squeeze(-1)


def _fit_lstm_probs(
    X_tr_seq: np.ndarray,
    y_tr: np.ndarray,
    X_va_seq: np.ndarray,
    y_va: np.ndarray,
    X_te_seq: np.ndarray,
    epochs: int = 8,
    batch_size: int = 128,
    lr: float = 2e-3,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Train compact CPU PyTorch LSTM (32->16, LayerNorm, Dropout=0.30)."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    model = _CompactLSTM(n_features=X_tr_seq.shape[2], h1=32, h2=16, dropout=0.30)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    criterion = nn.BCEWithLogitsLoss()

    Xtr_t = torch.tensor(X_tr_seq, dtype=torch.float32)
    ytr_t = torch.tensor(y_tr, dtype=torch.float32)
    Xva_t = torch.tensor(X_va_seq, dtype=torch.float32)
    yva_t = torch.tensor(y_va, dtype=torch.float32)
    Xte_t = torch.tensor(X_te_seq, dtype=torch.float32)

    n_tr = Xtr_t.shape[0]
    best_loss = float("inf")
    best_state = copy.deepcopy(model.state_dict())

    for _ in range(epochs):
        model.train()
        perm = torch.randperm(n_tr)
        for start in range(0, n_tr, batch_size):
            b = perm[start : start + batch_size]
            optimizer.zero_grad()
            loss = criterion(model(Xtr_t[b]), ytr_t[b])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        model.eval()
        with torch.no_grad():
            va_loss = float(criterion(model(Xva_t), yva_t).item())
        if math.isfinite(va_loss) and va_loss < best_loss:
            best_loss = va_loss
            best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        p_va = torch.sigmoid(model(Xva_t)).cpu().numpy().astype(np.float64)
        p_te = torch.sigmoid(model(Xte_t)).cpu().numpy().astype(np.float64)
    return p_va, p_te


def _fit_tabular_pair(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    X_te: np.ndarray,
    seed: int = 42,
) -> tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]:
    """Fit LogisticRegression (L2) and HistGradientBoostingClassifier strictly on train."""
    if len(np.unique(y_tr)) < 2:
        p0 = float(np.mean(y_tr)) if len(y_tr) > 0 else 0.5
        return (
            (np.full(len(X_va), p0), np.full(len(X_te), p0)),
            (np.full(len(X_va), p0), np.full(len(X_te), p0)),
        )

    lr = LogisticRegression(C=0.08, max_iter=500, random_state=seed)
    lr.fit(X_tr, y_tr)
    p_lr_va = lr.predict_proba(X_va)[:, 1]
    p_lr_te = lr.predict_proba(X_te)[:, 1]

    min_leaf = max(10, min(30, len(y_tr) // 12))
    hgb = HistGradientBoostingClassifier(
        max_depth=3,
        learning_rate=0.04,
        max_iter=100,
        min_samples_leaf=min_leaf,
        l2_regularization=3.0,
        random_state=seed,
    )
    hgb.fit(X_tr, y_tr)
    p_hgb_va = hgb.predict_proba(X_va)[:, 1]
    p_hgb_te = hgb.predict_proba(X_te)[:, 1]
    return (p_lr_va, p_lr_te), (p_hgb_va, p_hgb_te)


# ===========================================================================
# Track 1A: Holdout N=154 (Saved LSTM+FinBERT) + Dataset A (7 WF Folds)
# ===========================================================================
def run_track1a_holdout_and_dataset_a() -> dict[str, Any]:
    t0 = time.time()
    print("[Track 1A] Running FYP Holdout (N=154) & Dataset A (2016–2020 + FinBERT, 7 WF folds)...", flush=True)

    # --- Part 1: Holdout N=154 with saved AAPL_lstm_sentiment.keras ---
    import tensorflow as tf

    seq = np.load(SEQUENCES_NPZ, allow_pickle=True)
    X_tr_seq, y_tr = seq["X_train"], seq["y_dir_train"].astype(int)
    X_va_seq, y_va = seq["X_val"], seq["y_dir_val"].astype(int)
    X_te_seq, y_te = seq["X_test"], seq["y_dir_test"].astype(int)

    feat_raw = pd.read_csv(FEATURES_CSV, parse_dates=["date"]).set_index("date").sort_index()
    assert np.allclose(y_tr, feat_raw["target_dir_up"].iloc[59:774].to_numpy()), "Train NPZ misalignment"
    assert np.allclose(y_va, feat_raw["target_dir_up"].iloc[774:927].to_numpy()), "Val NPZ misalignment"
    assert np.allclose(y_te, feat_raw["target_dir_up"].iloc[927:1081].to_numpy()), "Test NPZ misalignment"

    # Compute strictly causal OHLCV Volatility-Envelope + PA + SR features on Dataset A history
    ohlc_a = feat_raw[["Open", "High", "Low", "Close", "Volume"]].astype(float)
    causal_a = build_causal_directional_features(ohlc_a)

    # Load saved Hybrid LSTM+FinBERT model
    hyb_model = tf.keras.models.load_model(SAVED_HYBRID_KERAS)
    out_tr = hyb_model.predict([X_tr_seq[:, :, :12], X_tr_seq[:, -1, 12:]], verbose=0)
    out_va = hyb_model.predict([X_va_seq[:, :, :12], X_va_seq[:, -1, 12:]], verbose=0)
    out_te = hyb_model.predict([X_te_seq[:, :, :12], X_te_seq[:, -1, 12:]], verbose=0)

    p_tr = out_tr["dir_out"].ravel().astype(np.float64)
    p_va = out_va["dir_out"].ravel().astype(np.float64)
    p_te = out_te["dir_out"].ravel().astype(np.float64)
    r_tr = out_tr["ret_out"].ravel().astype(np.float64)
    r_va = out_va["ret_out"].ravel().astype(np.float64)
    r_te = out_te["ret_out"].ravel().astype(np.float64)

    # Saved metrics threshold if available, else val-calibrated
    metrics_p = ROOT / "results" / "metrics.json"
    saved_m = json.loads(metrics_p.read_text(encoding="utf-8")) if metrics_p.exists() else {}
    tau_lstm = float(
        saved_m.get("models", {}).get("LSTM+FinBERT (Hybrid)", {}).get("DirHead_Threshold")
        or _calibrate_threshold(y_va, p_va)
    )

    # Meta feature matrix using strictly causal features + FinBERT + LSTM outputs
    meta_cols_causal = [
        "ret_1d", "ret_5d", "close_vs_sma20", "close_vs_sma50",
        "rsi_2_norm", "rsi_14_norm", "zscore_20", "bb_pct_b",
        "rv5", "rv20", "vol_ratio_5_20", "atr14_pct", "body_pos",
        "env_pullback_reentry_sig", "env_mid_cross_sig", "env_band_breakout_sig",
        "env_momentum_depletion_sig", "env_ema50_regime", "env_score",
        "fvg_fill_sig", "bos_choch_sig", "liq_sweep_sig", "engulfing_sig",
        "sr_support_bounce", "sr_resist_reject", "sbr_rbs_flip_sig",
    ]
    sent_cols = [c for c in SENTIMENT_FEATURES if c in feat_raw.columns]

    def _slice_meta(start: int, end: int, p_arr: np.ndarray, r_arr: np.ndarray) -> np.ndarray:
        c_mat = causal_a[meta_cols_causal].iloc[start:end].fillna(0.0).to_numpy(dtype=np.float64)
        s_mat = feat_raw[sent_cols].iloc[start:end].fillna(0.0).to_numpy(dtype=np.float64)
        l_mat = np.column_stack([p_arr, p_arr - tau_lstm, np.abs(p_arr - tau_lstm), r_arr])
        return np.hstack([l_mat, s_mat, c_mat])

    M_tr = _slice_meta(59, 774, p_tr, r_tr)
    M_va = _slice_meta(774, 927, p_va, r_va)
    M_te = _slice_meta(927, 1081, p_te, r_te)

    sc_m = RobustScaler().fit(M_tr)
    M_tr_s = np.clip(sc_m.transform(M_tr), -8.0, 8.0)
    M_va_s = np.clip(sc_m.transform(M_va), -8.0, 8.0)
    M_te_s = np.clip(sc_m.transform(M_te), -8.0, 8.0)

    base_rate_te = float(np.mean(y_te))

    # Helper to emit val-frozen selective buckets
    def _selective_rows(
        y_t: np.ndarray,
        p_t: np.ndarray,
        conv_v: np.ndarray,
        conv_t: np.ndarray,
        tau: float,
        cov_list: list[int],
    ) -> list[dict[str, Any]]:
        pred_t = (p_t >= tau).astype(int)
        out = []
        for cov in cov_list:
            if cov >= 100:
                mask = np.ones(len(y_t), dtype=bool)
                cutoff = 0.0
            else:
                cutoff = float(np.percentile(conv_v, 100.0 - float(cov)))
                mask = conv_t >= cutoff
            m = _eval_binary(
                y_t[mask],
                pred_t[mask],
                y_prob=p_t[mask] if np.any(mask) else None,
                base_rate=base_rate_te,
                n_total=len(y_t),
            )
            out.append({"target_coverage_pct": cov, "val_cutoff": round(cutoff, 5), **m})
        return out

    # Baseline: standalone LSTM+FinBERT conviction
    holdout_baseline = _selective_rows(
        y_te, p_te, np.abs(p_va - tau_lstm), np.abs(p_te - tau_lstm), tau_lstm, SELECTIVE_COVERAGES_1A
    )

    # Meta classifiers predicting direction y_dir using LSTM+FinBERT + Envelope + PA + FinBERT
    (plr_va, plr_te), (phgb_va, phgb_te) = _fit_tabular_pair(M_tr_s, y_tr, M_va_s, M_te_s, seed=42)
    w_lr, w_hgb, w_ls = _find_simplex_weights(y_va, [plr_va, phgb_va, p_va])
    pens_va = w_lr * plr_va + w_hgb * phgb_va + w_ls * p_va
    pens_te = w_lr * plr_te + w_hgb * phgb_te + w_ls * p_te

    tau_lr = _calibrate_threshold(y_va, plr_va)
    tau_hgb = _calibrate_threshold(y_va, phgb_va)
    tau_ens = _calibrate_threshold(y_va, pens_va)

    holdout_lr = _selective_rows(
        y_te, plr_te, np.abs(plr_va - tau_lr), np.abs(plr_te - tau_lr), tau_lr, SELECTIVE_COVERAGES_1A
    )
    holdout_hgb = _selective_rows(
        y_te, phgb_te, np.abs(phgb_va - tau_hgb), np.abs(phgb_te - tau_hgb), tau_hgb, SELECTIVE_COVERAGES_1A
    )
    holdout_ens = _selective_rows(
        y_te, pens_te, np.abs(pens_va - tau_ens), np.abs(pens_te - tau_ens), tau_ens, SELECTIVE_COVERAGES_1A
    )

    # True Meta-Labeling (predicting whether LSTM+FinBERT direction is CORRECT)
    # Note: strictly fitted on train_idx, cutoff frozen on val_idx!
    y_meta_tr = ((p_tr >= tau_lstm).astype(int) == y_tr).astype(int)
    y_meta_va = ((p_va >= tau_lstm).astype(int) == y_va).astype(int)
    (mlr_va, mlr_te), (mhgb_va, mhgb_te) = _fit_tabular_pair(M_tr_s, y_meta_tr, M_va_s, M_te_s, seed=77)
    wm0, wm1 = _find_simplex_weights(y_meta_va, [mlr_va, mhgb_va])
    p_meta_va = wm0 * mlr_va + wm1 * mhgb_va
    p_meta_te = wm0 * mlr_te + wm1 * mhgb_te
    # Score = probability LSTM is right (rank purely by meta-labeler confidence)
    holdout_metalabel = _selective_rows(
        y_te, p_te, p_meta_va, p_meta_te, tau_lstm, SELECTIVE_COVERAGES_1A
    )

    # Holdout Volatility-Envelope Pullback Re-Entry + LSTM+FinBERT agreement
    env_te = causal_a["env_pullback_reentry_sig"].iloc[927:1081].to_numpy(dtype=np.float64)
    lstm_dir_te = (p_te >= tau_lstm).astype(int)
    agree_mask = (env_te != 0.0) & (((env_te > 0.0).astype(int)) == lstm_dir_te)
    holdout_env_lstm_agree = _eval_binary(
        y_te[agree_mask], lstm_dir_te[agree_mask], p_te[agree_mask], base_rate=base_rate_te, n_total=len(y_te)
    )
    env_any_mask = env_te != 0.0
    holdout_env_only = _eval_binary(
        y_te[env_any_mask],
        (env_te[env_any_mask] > 0.0).astype(int),
        None,
        base_rate=base_rate_te,
        n_total=len(y_te),
    )

    # --- Part 2: Dataset A (2016–2020 + FinBERT), 7 strictly purged expanding WF folds ---
    df_a_base, _ = load_dataset_a()
    # Rebuild strictly causal features on Dataset A OHLCV + join FinBERT sentiment
    causal_a_wf = build_causal_directional_features(df_a_base[["Open", "High", "Low", "Close", "Volume"]])
    for col in SENTIMENT_FEATURES:
        causal_a_wf[col] = df_a_base[col].reindex(causal_a_wf.index).fillna(0.0)

    wf_cols_a = [c for c in CORE_ML_FEATURES if c in causal_a_wf.columns] + list(SENTIMENT_FEATURES)
    causal_a_wf = causal_a_wf.dropna(subset=wf_cols_a).copy()

    close_a = causal_a_wf["Close"].to_numpy(dtype=np.float64)
    X_a = causal_a_wf[wf_cols_a].to_numpy(dtype=np.float64)
    y_a = np.zeros(len(causal_a_wf), dtype=int)
    y_a[:-1] = (close_a[1:] > close_a[:-1]).astype(int)

    lookback = 20
    splits_a = make_purged_walkforward_splits(
        n_rows=len(causal_a_wf),
        initial_train_val=360,
        test_step=70,
        horizon=1,
        val_ratio=0.20,
        min_idx=lookback - 1,
        max_folds=7,
    )

    # Wait: verify we got 7 folds (fallback slightly tighter initial_train_val if needed)
    if len(splits_a) < 7:
        splits_a = make_purged_walkforward_splits(
            n_rows=len(causal_a_wf),
            initial_train_val=320,
            test_step=70,
            horizon=1,
            val_ratio=0.20,
            min_idx=lookback - 1,
            max_folds=7,
        )

    wf_y_list, wf_fold_list = [], []
    wf_p_ens_list, wf_p_lstm_list, wf_p_lr_list, wf_p_hgb_list = [], [], [], []
    wf_tau_list = []
    wf_pass = {c: [] for c in SELECTIVE_COVERAGES_1A}
    wf_env_sig_list = []

    for sp in splits_a:
        tr, va, te = sp["train_idx"], sp["val_idx"], sp["test_idx"]
        sc = RobustScaler().fit(X_a[tr])
        X_sc = np.clip(sc.transform(X_a), -8.0, 8.0).astype(np.float32)

        (p_lr_v, p_lr_t), (p_hgb_v, p_hgb_t) = _fit_tabular_pair(X_sc[tr], y_a[tr], X_sc[va], X_sc[te], seed=42 + sp["fold"])
        Xtr_s = _build_sequences(X_sc, tr, lookback)
        Xva_s = _build_sequences(X_sc, va, lookback)
        Xte_s = _build_sequences(X_sc, te, lookback)
        p_ls_v, p_ls_t = _fit_lstm_probs(Xtr_s, y_a[tr], Xva_s, y_a[va], Xte_s, epochs=8, seed=42 + sp["fold"])

        w0, w1, w2 = _find_simplex_weights(y_a[va], [p_ls_v, p_lr_v, p_hgb_v])
        p_e_v = w0 * p_ls_v + w1 * p_lr_v + w2 * p_hgb_v
        p_e_t = w0 * p_ls_t + w1 * p_lr_t + w2 * p_hgb_t
        tau_e = _calibrate_threshold(y_a[va], p_e_v)

        conv_v = np.abs(p_e_v - tau_e)
        conv_t = np.abs(p_e_t - tau_e)
        for cov in SELECTIVE_COVERAGES_1A:
            if cov >= 100:
                wf_pass[cov].append(np.ones(len(te), dtype=bool))
            else:
                cut = float(np.percentile(conv_v, 100.0 - float(cov)))
                wf_pass[cov].append(conv_t >= cut)

        wf_y_list.append(y_a[te])
        wf_fold_list.append(np.full(len(te), sp["fold"], dtype=int))
        wf_p_ens_list.append(p_e_t)
        wf_p_lstm_list.append(p_ls_t)
        wf_p_lr_list.append(p_lr_t)
        wf_p_hgb_list.append(p_hgb_t)
        wf_tau_list.append(np.full(len(te), tau_e, dtype=np.float64))
        wf_env_sig_list.append(causal_a_wf["env_pullback_reentry_sig"].to_numpy(dtype=np.float64)[te])

    ya_cat = np.concatenate(wf_y_list)
    fa_cat = np.concatenate(wf_fold_list)
    pe_cat = np.concatenate(wf_p_ens_list)
    ta_cat = np.concatenate(wf_tau_list)
    pred_a = (pe_cat >= ta_cat).astype(int)
    env_a_cat = np.concatenate(wf_env_sig_list)
    base_a = float(np.mean(ya_cat))

    wf_a_buckets = []
    for cov in SELECTIVE_COVERAGES_1A:
        mask = np.concatenate(wf_pass[cov])
        m = _eval_binary(ya_cat[mask], pred_a[mask], pe_cat[mask] if np.any(mask) else None, base_rate=base_a, n_total=len(ya_cat))
        m["target_coverage_pct"] = cov
        m["per_fold"] = _per_fold_summary(fa_cat, ya_cat, pred_a, mask=mask)
        wf_a_buckets.append(m)

    # Volatility-Envelope Pullback filtered by ensemble agreement on Dataset A
    env_a_mask = env_a_cat != 0.0
    env_a_only = _eval_binary(
        ya_cat[env_a_mask], (env_a_cat[env_a_mask] > 0.0).astype(int), None, base_rate=base_a, n_total=len(ya_cat)
    )
    env_a_agree_mask = env_a_mask & (((env_a_cat > 0.0).astype(int)) == pred_a)
    env_a_agree = _eval_binary(
        ya_cat[env_a_agree_mask], pred_a[env_a_agree_mask], pe_cat[env_a_agree_mask] if np.any(env_a_agree_mask) else None,
        base_rate=base_a, n_total=len(ya_cat),
    )

    elapsed = time.time() - t0
    print(
        f"  [Track 1A Done | {elapsed:.1f}s] Holdout N=154 | "
        f"LSTM@35%: {holdout_baseline[2]['DirAcc_pct']:.2f}% (N={holdout_baseline[2]['N']}) | "
        f"MetaEns@25%: {holdout_ens[3]['DirAcc_pct']:.2f}% (N={holdout_ens[3]['N']}) | "
        f"MetaLabel@25%: {holdout_metalabel[3]['DirAcc_pct']:.2f}% (N={holdout_metalabel[3]['N']}) | "
        f"DatasetA WF {len(splits_a)} folds N={len(ya_cat)}",
        flush=True,
    )

    return {
        "runtime_sec": round(elapsed, 2),
        "holdout_N154": {
            "N_train": int(len(y_tr)),
            "N_val": int(len(y_va)),
            "N_test": int(len(y_te)),
            "test_date_range": [str(feat_raw.index[927].date()), str(feat_raw.index[1080].date())],
            "test_up_base_rate_pct": round(100.0 * base_rate_te, 2),
            "lstm_tau_val": round(tau_lstm, 4),
            "blend_weights_lr_hgb_lstm": [round(float(w_lr), 3), round(float(w_hgb), 3), round(float(w_ls), 3)],
            "metalabel_weights_lr_hgb": [round(float(wm0), 3), round(float(wm1), 3)],
            "baseline_lstm_finbert_selective": holdout_baseline,
            "meta_logistic_l2_selective": holdout_lr,
            "meta_histgb_selective": holdout_hgb,
            "meta_soft_blend_selective": holdout_ens,
            "metalabel_correctness_gate_selective": holdout_metalabel,
            "envelope_pullback_only": holdout_env_only,
            "envelope_pullback_lstm_agreement": holdout_env_lstm_agree,
        },
        "dataset_a_wf_finbert": {
            "n_folds": len(splits_a),
            "N_OOS": int(len(ya_cat)),
            "oos_up_base_rate_pct": round(100.0 * base_a, 2),
            "date_range": [str(causal_a_wf.index[splits_a[0]["test_idx"][0]].date()), str(causal_a_wf.index[splits_a[-1]["test_idx"][-1]].date())],
            "soft_blend_selective": wf_a_buckets,
            "envelope_pullback_only": env_a_only,
            "envelope_pullback_ensemble_agreement": env_a_agree,
        },
    }


# ===========================================================================
# Track 1B: Dataset B (2015–2026) Volatility-Envelope Pullback + Causal Gates
# ===========================================================================
def run_track1b_dataset_b_pullback(df_b: pd.DataFrame) -> dict[str, Any]:
    t0 = time.time()
    print("[Track 1B] Running Dataset B (2015–2026, 7 purged WF folds) Pullback Re-Entry + Meta Gates...", flush=True)

    feat_cols = [c for c in CORE_ML_FEATURES + CROSS_ASSET_EXTRA_FEATURES if c in df_b.columns]
    close = df_b["Close"].to_numpy(dtype=np.float64)
    y_up = np.zeros(len(df_b), dtype=int)
    y_up[:-1] = (close[1:] > close[:-1]).astype(int)

    env_sig = df_b["env_pullback_reentry_sig"].to_numpy(dtype=np.float64)
    above_sma200 = df_b["above_sma200"].to_numpy(dtype=np.float64)
    above_ema50 = df_b["above_ema50"].to_numpy(dtype=np.float64)
    vix = df_b["vix_level"].to_numpy(dtype=np.float64)
    rel_spy20 = df_b["aapl_rel_spy_20d"].to_numpy(dtype=np.float64)
    rel_qqq20 = df_b["aapl_rel_qqq_20d"].to_numpy(dtype=np.float64)
    X_all = df_b[feat_cols].to_numpy(dtype=np.float64)

    splits = make_purged_walkforward_splits(
        n_rows=len(df_b),
        initial_train_val=840,
        test_step=260,
        horizon=1,
        val_ratio=0.18,
        min_idx=20,
        max_folds=7,
    )

    y_list, f_list, env_list = [], [], []
    gate_sma200, gate_dual_vix, gate_long_up, gate_rel_str = [], [], [], []
    p_all_list, tau_all_list = [], []
    pass_all = {c: [] for c in SELECTIVE_COVERAGES_1B}
    meta_prob_pb_list = []
    meta_pass_pb = {c: [] for c in [100, 50, 35, 25]}

    for sp in splits:
        tr, va, te = sp["train_idx"], sp["val_idx"], sp["test_idx"]
        vix_p75_tr = float(np.percentile(vix[tr], 75))
        sc = RobustScaler().fit(X_all[tr])
        X_sc = np.clip(sc.transform(X_all), -8.0, 8.0).astype(np.float32)

        # 1) All-bar directional meta ensemble (LR + HGB + LSTM)
        (plr_v, plr_t), (phgb_v, phgb_t) = _fit_tabular_pair(X_sc[tr], y_up[tr], X_sc[va], X_sc[te], seed=100 + sp["fold"])
        Xtr_s = _build_sequences(X_sc, tr, 20)
        Xva_s = _build_sequences(X_sc, va, 20)
        Xte_s = _build_sequences(X_sc, te, 20)
        pls_v, pls_t = _fit_lstm_probs(Xtr_s, y_up[tr], Xva_s, y_up[va], Xte_s, epochs=7, seed=100 + sp["fold"])

        w0, w1, w2 = _find_simplex_weights(y_up[va], [pls_v, plr_v, phgb_v])
        pe_v = w0 * pls_v + w1 * plr_v + w2 * phgb_v
        pe_t = w0 * pls_t + w1 * plr_t + w2 * phgb_t
        tau_e = _calibrate_threshold(y_up[va], pe_v)

        conv_v = np.abs(pe_v - tau_e)
        conv_t = np.abs(pe_t - tau_e)
        for c in SELECTIVE_COVERAGES_1B:
            if c >= 100:
                pass_all[c].append(np.ones(len(te), dtype=bool))
            else:
                cut = float(np.percentile(conv_v, 100.0 - float(c)))
                pass_all[c].append(conv_t >= cut)

        # 2) Pullback Re-Entry Meta-Labeler (predicts whether env_pullback_reentry_sig direction succeeds)
        tr_pb = tr[env_sig[tr] != 0.0]
        va_pb = va[env_sig[va] != 0.0]
        y_pb_tr = ((env_sig[tr_pb] > 0.0).astype(int) == y_up[tr_pb]).astype(int)
        y_pb_va = ((env_sig[va_pb] > 0.0).astype(int) == y_up[va_pb]).astype(int)

        # Include signal sign explicitly as feature
        X_pb_tr = np.hstack([X_sc[tr_pb], np.sign(env_sig[tr_pb])[:, None]])
        X_pb_va = np.hstack([X_sc[va_pb], np.sign(env_sig[va_pb])[:, None]])
        X_pb_te = np.hstack([X_sc[te], np.sign(env_sig[te])[:, None]])

        (mlr_v, mlr_t), (mhgb_v, mhgb_t) = _fit_tabular_pair(X_pb_tr, y_pb_tr, X_pb_va, X_pb_te, seed=200 + sp["fold"])
        wm0, wm1 = _find_simplex_weights(y_pb_va, [mlr_v, mhgb_v]) if len(va_pb) >= 10 else (0.5, 0.5)
        pm_v = wm0 * mlr_v + wm1 * mhgb_v
        pm_t = wm0 * mlr_t + wm1 * mhgb_t

        te_pb_flag = env_sig[te] != 0.0
        for c in [100, 50, 35, 25]:
            if c >= 100 or len(pm_v) < 5:
                meta_pass_pb[c].append(te_pb_flag)
            else:
                cut = float(np.percentile(pm_v, 100.0 - float(c)))
                meta_pass_pb[c].append(te_pb_flag & (pm_t >= cut))

        # Causal deterministic gates on test fold
        sig_te = env_sig[te]
        is_pb = sig_te != 0.0
        is_long = sig_te > 0.0
        is_short = sig_te < 0.0
        g_sma200 = is_pb & ((is_long & (above_sma200[te] == 1.0)) | (is_short & (above_sma200[te] == 0.0)))
        g_dual_vix = is_pb & (
            (is_long & (above_sma200[te] == 1.0) & (above_ema50[te] == 1.0) & (vix[te] < vix_p75_tr))
            | (is_short & (above_sma200[te] == 0.0) & (above_ema50[te] == 0.0))
        )
        g_long_up = is_long & (above_sma200[te] == 1.0)
        g_rel = is_pb & (
            (is_long & (rel_spy20[te] > 0.0) & (rel_qqq20[te] > 0.0) & (above_sma200[te] == 1.0))
            | (is_short & (rel_spy20[te] < 0.0) & (rel_qqq20[te] < 0.0) & (above_sma200[te] == 0.0))
        )

        y_list.append(y_up[te])
        f_list.append(np.full(len(te), sp["fold"], dtype=int))
        env_list.append(sig_te)
        gate_sma200.append(g_sma200)
        gate_dual_vix.append(g_dual_vix)
        gate_long_up.append(g_long_up)
        gate_rel_str.append(g_rel)
        p_all_list.append(pe_t)
        tau_all_list.append(np.full(len(te), tau_e))
        meta_prob_pb_list.append(pm_t)

    y_cat = np.concatenate(y_list)
    f_cat = np.concatenate(f_list)
    env_cat = np.concatenate(env_list)
    pb_dir_cat = (env_cat > 0.0).astype(int)
    base_up = float(np.mean(y_cat))
    n_oos = len(y_cat)

    def _pb_eval(mask_arr: np.ndarray, label: str, prob_arr: np.ndarray | None = None) -> dict[str, Any]:
        m = _eval_binary(
            y_cat[mask_arr],
            pb_dir_cat[mask_arr],
            prob_arr[mask_arr] if prob_arr is not None and np.any(mask_arr) else None,
            base_rate=base_up,
            n_total=n_oos,
        )
        m["setup"] = label
        m["per_fold"] = _per_fold_summary(f_cat, y_cat, pb_dir_cat, mask=mask_arr)
        return m

    pb_all_mask = env_cat != 0.0
    m_pb_unfiltered = _pb_eval(pb_all_mask, "LWMA(5/10) Pullback Re-Entry (Unfiltered)")
    m_pb_sma200 = _pb_eval(np.concatenate(gate_sma200), "Pullback Re-Entry + SMA200 Alignment")
    m_pb_dual_vix = _pb_eval(np.concatenate(gate_dual_vix), "Pullback Re-Entry + EMA50/SMA200 + VIX<val_p75")
    m_pb_long_up = _pb_eval(np.concatenate(gate_long_up), "Pullback Re-Entry Long-Only (Close>SMA200)")
    m_pb_rel = _pb_eval(np.concatenate(gate_rel_str), "Pullback Re-Entry + SPY/QQQ RelStrength + SMA200")

    pb_meta_buckets = []
    pm_cat = np.concatenate(meta_prob_pb_list)
    for c in [100, 50, 35, 25]:
        mc = np.concatenate(meta_pass_pb[c])
        row = _pb_eval(mc, f"Pullback Re-Entry + Meta-Labeler (Target {c}% of Signals)", prob_arr=None)
        row["target_signal_coverage_pct"] = c
        pb_meta_buckets.append(row)

    # All-bar T+1 ensemble selective buckets
    pe_cat = np.concatenate(p_all_list)
    ta_cat = np.concatenate(tau_all_list)
    pred_all = (pe_cat >= ta_cat).astype(int)
    all_bar_buckets = []
    for c in SELECTIVE_COVERAGES_1B:
        mc = np.concatenate(pass_all[c])
        m = _eval_binary(y_cat[mc], pred_all[mc], pe_cat[mc] if np.any(mc) else None, base_rate=base_up, n_total=n_oos)
        m["target_coverage_pct"] = c
        m["per_fold"] = _per_fold_summary(f_cat, y_cat, pred_all, mask=mc)
        all_bar_buckets.append(m)

    elapsed = time.time() - t0
    print(
        f"  [Track 1B Done | {elapsed:.1f}s] N_OOS={n_oos} | "
        f"PB Unfiltered: {m_pb_unfiltered['DirAcc_pct']:.2f}% (Bal={m_pb_unfiltered['BalAcc_pct']:.2f}%, N={m_pb_unfiltered['N']}) | "
        f"PB+SMA200: {m_pb_sma200['DirAcc_pct']:.2f}% (N={m_pb_sma200['N']}) | "
        f"PB Long>SMA200: {m_pb_long_up['DirAcc_pct']:.2f}% (N={m_pb_long_up['N']}) | "
        f"AllBar Ens@15%: {all_bar_buckets[-1]['DirAcc_pct']:.2f}% (N={all_bar_buckets[-1]['N']})",
        flush=True,
    )

    return {
        "runtime_sec": round(elapsed, 2),
        "n_folds": len(splits),
        "N_OOS": n_oos,
        "date_range": [str(df_b.index[splits[0]["test_idx"][0]].date()), str(df_b.index[splits[-1]["test_idx"][-1]].date())],
        "oos_up_base_rate_pct": round(100.0 * base_up, 2),
        "pullback_unfiltered": m_pb_unfiltered,
        "pullback_regime_gates": [m_pb_sma200, m_pb_dual_vix, m_pb_long_up, m_pb_rel],
        "pullback_metalabel_selective": pb_meta_buckets,
        "all_bar_ensemble_selective": all_bar_buckets,
    }


# ===========================================================================
# Track 2: Causal Oversold Dip-in-Uptrend (H in {1, 3, 5}) + Cross-Asset SPY/QQQ
# ===========================================================================
def _run_track2_for_asset(
    asset_name: str,
    df_feat: pd.DataFrame,
    include_lstm: bool = True,
    max_folds: int = 7,
) -> dict[str, Any]:
    """Run strictly purged Track 2 oversold dip-in-uptrend protocol for one asset."""
    close = df_feat["Close"].to_numpy(dtype=np.float64)
    rsi2 = df_feat["rsi_2"].to_numpy(dtype=np.float64)
    z20 = df_feat["zscore_20"].to_numpy(dtype=np.float64)
    bb_pct = df_feat["bb_pct_b"].to_numpy(dtype=np.float64)
    above_sma200 = df_feat["above_sma200"].to_numpy(dtype=np.float64) == 1.0
    consec_dn = df_feat["consec_down"].to_numpy(dtype=np.float64)
    env_pb = df_feat["env_pullback_reentry_sig"].to_numpy(dtype=np.float64)
    vix = df_feat["vix_level"].to_numpy(dtype=np.float64) if "vix_level" in df_feat.columns else np.full(len(df_feat), 18.0)

    # Asset-specific causal ML feature columns (avoid NaN/constant columns)
    cand_cols = [c for c in CORE_ML_FEATURES if c in df_feat.columns]
    for vc in ("vix_level", "vix_chg_1d", "vix_chg_5d", "vix_z20", "vix_pct_rank_252", "tnx_chg_5d", "tnx_chg_20d"):
        if vc in df_feat.columns:
            cand_cols.append(vc)
    X_all = df_feat[cand_cols].to_numpy(dtype=np.float64)

    n_rows = len(df_feat)
    horizons_out: dict[str, Any] = {}

    for h in (1, 3, 5):
        y_all = np.zeros(n_rows, dtype=int)
        y_all[:-h] = (close[h:] > close[:-h]).astype(int)

        splits = make_purged_walkforward_splits(
            n_rows=n_rows,
            initial_train_val=840,
            test_step=260,
            horizon=h,
            val_ratio=0.18,
            min_idx=20,
            max_folds=max_folds,
        )

        # Accumulators across purged test folds
        y_list, f_list = [], []
        masks: dict[str, list[np.ndarray]] = {
            "uptrend_always_up": [],
            "rsi2_val_thr_uptrend": [],
            "rsi2_lt10_uptrend": [],
            "zscore_lt_neg15_uptrend": [],
            "zscore_val_thr_uptrend": [],
            "lower_bb_excursion_uptrend": [],
            "consec_dn2_vix_uptrend": [],
            "multifactor_dip_vix_uptrend": [],
            "multifactor_strict_rsi5_bb": [],
            "env_pullback_long_uptrend": [],
            "ml_dip_meta_all": [],
            "ml_dip_meta_top50": [],
            "ml_dip_meta_top35": [],
            "ml_uptrend_meta_top35": [],
        }
        chosen_rsi_thrs = []
        chosen_z_thrs = []
        chosen_vix_p85s = []
        ml_prob_all_list = []

        for sp in splits:
            tr, va, te = sp["train_idx"], sp["val_idx"], sp["test_idx"]
            tr_va = np.concatenate([tr, va])

            # 1) Select RSI(2) threshold strictly on train+val (purged from test!)
            best_rsi_thr, best_rsi_score = 10.0, -1.0
            for cand_thr in (5.0, 10.0, 15.0, 20.0, 25.0):
                cm = above_sma200[tr_va] & (rsi2[tr_va] < cand_thr)
                nc = int(np.sum(cm))
                if nc < 25:
                    continue
                acc_c = float(np.mean(y_all[tr_va][cm] == 1))
                # Penalize very small N slightly to avoid noise spikes on train
                sc_c = acc_c - 0.15 / math.sqrt(max(nc, 1))
                if sc_c > best_rsi_score:
                    best_rsi_score = sc_c
                    best_rsi_thr = cand_thr
            chosen_rsi_thrs.append(best_rsi_thr)

            # 2) Select Z-score(20) threshold strictly on train+val
            best_z_thr, best_z_score = -1.5, -1.0
            for cand_z in (-2.0, -1.75, -1.5, -1.25):
                cm = above_sma200[tr_va] & (z20[tr_va] < cand_z)
                nc = int(np.sum(cm))
                if nc < 20:
                    continue
                acc_c = float(np.mean(y_all[tr_va][cm] == 1))
                sc_c = acc_c - 0.15 / math.sqrt(max(nc, 1))
                if sc_c > best_z_score:
                    best_z_score = sc_c
                    best_z_thr = cand_z
            chosen_z_thrs.append(best_z_thr)

            # 3) VIX 85th percentile frozen strictly on train+val
            vix_p85 = float(np.percentile(vix[tr_va], 85))
            chosen_vix_p85s.append(round(vix_p85, 2))

            # Deterministic causal setup masks on test fold
            up_te = above_sma200[te]
            rsi_te = rsi2[te]
            z_te = z20[te]
            bb_te = bb_pct[te]
            cdn_te = consec_dn[te]
            vix_te = vix[te]
            epb_te = env_pb[te]

            m_dip_multi = up_te & ((rsi_te < 10.0) | (bb_te <= 0.05) | (z_te < -1.5)) & (vix_te < vix_p85)
            m_dip_strict = up_te & ((rsi_te < 5.0) | (bb_te <= 0.0) | (z_te < -1.75)) & (vix_te < vix_p85)
            m_cdn_vix = up_te & ((cdn_te >= 2.0) | (rsi_te < 10.0)) & (vix_te < vix_p85)

            masks["uptrend_always_up"].append(up_te)
            masks["rsi2_val_thr_uptrend"].append(up_te & (rsi_te < best_rsi_thr))
            masks["rsi2_lt10_uptrend"].append(up_te & (rsi_te < 10.0))
            masks["zscore_lt_neg15_uptrend"].append(up_te & (z_te < -1.5))
            masks["zscore_val_thr_uptrend"].append(up_te & (z_te < best_z_thr))
            masks["lower_bb_excursion_uptrend"].append(up_te & (bb_te <= 0.05))
            masks["consec_dn2_vix_uptrend"].append(m_cdn_vix)
            masks["multifactor_dip_vix_uptrend"].append(m_dip_multi)
            masks["multifactor_strict_rsi5_bb"].append(m_dip_strict)
            masks["env_pullback_long_uptrend"].append(up_te & (epb_te > 0.0))

            # 4) Causal ML Meta-Classifier (Logistic L2 + HistGB + compact LSTM)
            sc = RobustScaler().fit(X_all[tr])
            X_sc = np.clip(sc.transform(X_all), -8.0, 8.0).astype(np.float32)
            (plr_v, plr_t), (phgb_v, phgb_t) = _fit_tabular_pair(
                X_sc[tr], y_all[tr], X_sc[va], X_sc[te], seed=300 + h * 10 + sp["fold"]
            )
            if include_lstm:
                Xtr_s = _build_sequences(X_sc, tr, 20)
                Xva_s = _build_sequences(X_sc, va, 20)
                Xte_s = _build_sequences(X_sc, te, 20)
                pls_v, pls_t = _fit_lstm_probs(
                    Xtr_s, y_all[tr], Xva_s, y_all[va], Xte_s, epochs=7, seed=300 + h * 10 + sp["fold"]
                )
                w0, w1, w2 = _find_simplex_weights(y_all[va], [pls_v, plr_v, phgb_v])
                pe_v = w0 * pls_v + w1 * plr_v + w2 * phgb_v
                pe_t = w0 * pls_t + w1 * plr_t + w2 * phgb_t
            else:
                w0, w1 = _find_simplex_weights(y_all[va], [plr_v, phgb_v])
                pe_v = w0 * plr_v + w1 * phgb_v
                pe_t = w0 * plr_t + w1 * phgb_t

            # Freeze conviction cutoffs on val subset matching uptrend / dip candidates
            up_va = above_sma200[va]
            dip_va = up_va & ((rsi2[va] < 15.0) | (bb_pct[va] <= 0.10) | (z20[va] < -1.25)) & (vix[va] < vix_p85)
            dip_te_pool = m_dip_multi

            if int(np.sum(dip_va)) >= 8:
                cut50 = float(np.percentile(pe_v[dip_va], 50))
                cut35 = float(np.percentile(pe_v[dip_va], 65))
            elif int(np.sum(up_va)) >= 10:
                cut50 = float(np.percentile(pe_v[up_va], 50))
                cut35 = float(np.percentile(pe_v[up_va], 65))
            else:
                cut50 = float(np.percentile(pe_v, 50))
                cut35 = float(np.percentile(pe_v, 65))

            cut_up35 = float(np.percentile(pe_v[up_va], 65)) if int(np.sum(up_va)) >= 10 else cut35

            masks["ml_dip_meta_all"].append(dip_te_pool & (pe_t >= 0.50))
            masks["ml_dip_meta_top50"].append(dip_te_pool & (pe_t >= cut50))
            masks["ml_dip_meta_top35"].append(dip_te_pool & (pe_t >= cut35))
            masks["ml_uptrend_meta_top35"].append(up_te & (pe_t >= cut_up35))

            y_list.append(y_all[te])
            f_list.append(np.full(len(te), sp["fold"], dtype=int))
            ml_prob_all_list.append(pe_t)

        y_cat = np.concatenate(y_list)
        f_cat = np.concatenate(f_list)
        p_cat = np.concatenate(ml_prob_all_list)
        n_oos = len(y_cat)
        base_up_all = float(np.mean(y_cat))
        up_all_mask = np.concatenate(masks["uptrend_always_up"])
        base_up_uptrend = float(np.mean(y_cat[up_all_mask])) if np.any(up_all_mask) else base_up_all
        pred_long = np.ones(n_oos, dtype=int)

        setup_labels = {
            "uptrend_always_up": "Uptrend Baseline (Close>SMA200, Always-Up)",
            "rsi2_val_thr_uptrend": "RSI(2)<val_thr in Uptrend",
            "rsi2_lt10_uptrend": "RSI(2)<10 in Uptrend",
            "zscore_lt_neg15_uptrend": "Z-Score(20)<-1.5 in Uptrend",
            "zscore_val_thr_uptrend": "Z-Score(20)<val_thr in Uptrend",
            "lower_bb_excursion_uptrend": "Lower BB(20,2) Excursion (pctB<=0.05) in Uptrend",
            "consec_dn2_vix_uptrend": "ConsecDown>=2 or RSI(2)<10 + VIX<val_p85 (Uptrend)",
            "multifactor_dip_vix_uptrend": "Multi-Factor Dip (RSI2<10|BB<=0.05|Z<-1.5)+VIX<p85",
            "multifactor_strict_rsi5_bb": "Strict Dip (RSI2<5|BB<=0|Z<-1.75)+VIX<p85",
            "env_pullback_long_uptrend": "LWMA(5/10) Pullback Re-Entry Long (Close>SMA200)",
            "ml_dip_meta_all": "Multi-Factor Dip + ML Meta (P>=0.50)",
            "ml_dip_meta_top50": "Multi-Factor Dip + ML Meta (Val Top-50%)",
            "ml_dip_meta_top35": "Multi-Factor Dip + ML Meta (Val Top-35%)",
            "ml_uptrend_meta_top35": "Uptrend + ML Meta Ensemble (Val Top-35%)",
        }

        setups_res: dict[str, Any] = {}
        for key, label in setup_labels.items():
            full_m = np.concatenate(masks[key])
            nov_m = np.zeros(n_oos, dtype=bool)
            # Apply cooldown INSIDE each fold separately so no boundary leakage
            for fid in sorted(np.unique(f_cat)):
                idx_f = np.where(f_cat == fid)[0]
                nov_m[idx_f] = _apply_cooldown_mask(full_m[idx_f], horizon=h)

            em_full = _eval_binary(y_cat[full_m], pred_long[full_m], p_cat[full_m] if np.any(full_m) else None, base_rate=base_up_all, n_total=n_oos)
            em_nov = _eval_binary(y_cat[nov_m], pred_long[nov_m], p_cat[nov_m] if np.any(nov_m) else None, base_rate=base_up_all, n_total=n_oos)
            p_vs_up_base = _binom_p_greater(em_full["Hits"], em_full["N"], base_up_uptrend) if em_full["N"] > 0 else 1.0
            p_vs_up_base_nov = _binom_p_greater(em_nov["Hits"], em_nov["N"], base_up_uptrend) if em_nov["N"] > 0 else 1.0

            setups_res[key] = {
                "label": label,
                "full_purged": {
                    **em_full,
                    "p_vs_uptrend_base": round(p_vs_up_base, 8),
                },
                "non_overlapping_cooldown": {
                    **em_nov,
                    "p_vs_uptrend_base": round(p_vs_up_base_nov, 8),
                },
                "per_fold_full": _per_fold_summary(f_cat, y_cat, pred_long, mask=full_m),
            }

        # Overall all-bar ML AUC for reference
        ml_all_auc = _safe_float(roc_auc_score(y_cat, p_cat), 4) if len(np.unique(y_cat)) == 2 else None

        horizons_out[f"{h}D"] = {
            "horizon_days": h,
            "n_folds": len(splits),
            "N_OOS": n_oos,
            "oos_up_base_rate_pct": round(100.0 * base_up_all, 2),
            "uptrend_up_base_rate_pct": round(100.0 * base_up_uptrend, 2),
            "ml_all_bars_roc_auc": ml_all_auc,
            "val_chosen_rsi_thrs": chosen_rsi_thrs,
            "val_chosen_z_thrs": chosen_z_thrs,
            "val_chosen_vix_p85s": chosen_vix_p85s,
            "setups": setups_res,
        }

        s_mf = setups_res["multifactor_dip_vix_uptrend"]
        s_r10 = setups_res["rsi2_lt10_uptrend"]
        s_ml50 = setups_res["ml_dip_meta_top50"]
        print(
            f"  [Track 2 | {asset_name:4s} H={h}D] Base={100*base_up_all:5.2f}% (Up={100*base_up_uptrend:5.2f}%) | "
            f"RSI2<10: {s_r10['full_purged']['DirAcc_pct']:5.2f}% (N={s_r10['full_purged']['N']:3d}, Nov={s_r10['non_overlapping_cooldown']['DirAcc_pct']:5.2f}%/N={s_r10['non_overlapping_cooldown']['N']:3d}) | "
            f"MultiDip: {s_mf['full_purged']['DirAcc_pct']:5.2f}% (N={s_mf['full_purged']['N']:3d}, Nov={s_mf['non_overlapping_cooldown']['DirAcc_pct']:5.2f}%/N={s_mf['non_overlapping_cooldown']['N']:3d}) | "
            f"Dip+ML50: {s_ml50['full_purged']['DirAcc_pct']:5.2f}% (N={s_ml50['full_purged']['N']:3d})",
            flush=True,
        )

    return {
        "asset": asset_name,
        "data_note": "Full OHLCV + cross-asset macro" if asset_name == "AAPL" else "Close-only proxy from AAPL_ohlcv_extended.csv + VIX/TNX",
        "date_range": [str(df_feat.index[0].date()), str(df_feat.index[-1].date())],
        "horizons": horizons_out,
    }


def _build_close_only_proxy_df(raw_ext: pd.DataFrame, close_col: str) -> pd.DataFrame:
    """Build strictly causal Close-only OHLCV proxy DataFrame for SPY/QQQ."""
    px = raw_ext[close_col].astype(float).ffill()
    proxy = pd.DataFrame(
        {
            "Open": px,
            "High": px,
            "Low": px,
            "Close": px,
            "Volume": 1.0,
            "VIX_Close": raw_ext["VIX_Close"].astype(float).ffill(),
            "TNX_Close": raw_ext["TNX_Close"].astype(float).ffill(),
        },
        index=raw_ext.index,
    )
    feat = build_causal_directional_features(proxy)
    req_cols = ["sma200", "rv60", "zscore_20", "rsi_2", "bb_pct_b", "vix_level"]
    return feat.dropna(subset=req_cols).copy()


def run_track2_all_assets(raw_ext: pd.DataFrame, df_b: pd.DataFrame) -> dict[str, Any]:
    t0 = time.time()
    print("[Track 2] Running Oversold Dip-in-Uptrend (H in {1, 3, 5}) on AAPL, SPY, QQQ...", flush=True)
    res_aapl = _run_track2_for_asset("AAPL", df_b, include_lstm=True, max_folds=7)
    df_spy = _build_close_only_proxy_df(raw_ext, "SPY_Close")
    df_qqq = _build_close_only_proxy_df(raw_ext, "QQQ_Close")
    res_spy = _run_track2_for_asset("SPY", df_spy, include_lstm=False, max_folds=7)
    res_qqq = _run_track2_for_asset("QQQ", df_qqq, include_lstm=False, max_folds=7)
    return {
        "runtime_sec": round(time.time() - t0, 2),
        "AAPL": res_aapl,
        "SPY": res_spy,
        "QQQ": res_qqq,
    }


# ===========================================================================
# Track 3: Purged Multi-Horizon Swing Trend (H in {20, 40, 60})
# ===========================================================================
def run_track3_swing_trend(raw_ext: pd.DataFrame, df_b: pd.DataFrame) -> dict[str, Any]:
    t0 = time.time()
    print("[Track 3] Running Purged Multi-Horizon Swing Trend (H in {20, 40, 60})...", flush=True)

    feat_cols = [c for c in CORE_ML_FEATURES + CROSS_ASSET_EXTRA_FEATURES if c in df_b.columns]
    X_all = df_b[feat_cols].to_numpy(dtype=np.float64)
    close = df_b["Close"].to_numpy(dtype=np.float64)
    above_sma200 = df_b["above_sma200"].to_numpy(dtype=np.float64) == 1.0
    vix = df_b["vix_level"].to_numpy(dtype=np.float64)
    n_rows = len(df_b)

    df_spy = _build_close_only_proxy_df(raw_ext, "SPY_Close")
    df_qqq = _build_close_only_proxy_df(raw_ext, "QQQ_Close")

    horizons_out: dict[str, Any] = {}

    for h in (20, 40, 60):
        y_all = np.zeros(n_rows, dtype=int)
        y_all[:-h] = (close[h:] > close[:-h]).astype(int)

        splits = make_purged_walkforward_splits(
            n_rows=n_rows,
            initial_train_val=840,
            test_step=260,
            horizon=h,
            val_ratio=0.18,
            min_idx=20,
            max_folds=7,
        )

        y_list, f_list, nov_list = [], [], []
        model_preds: dict[str, list[np.ndarray]] = {
            k: []
            for k in (
                "Always-Up (Drift)",
                "Causal Regime Filter (Close>SMA200 & VIX<val_p85)",
                "LogisticRegression (L2)",
                "HistGradientBoosting",
                "LSTM-Trend (32->16)",
                "Regime Ensemble (LR+HGB+LSTM)",
            )
        }
        model_probs: dict[str, list[np.ndarray | None]] = {k: [] for k in model_preds}
        ens_pass: dict[int, list[np.ndarray]] = {c: [] for c in SELECTIVE_COVERAGES_3}
        ens_reg_pass: dict[int, list[np.ndarray]] = {c: [] for c in SELECTIVE_COVERAGES_3}

        for sp in splits:
            tr, va, te = sp["train_idx"], sp["val_idx"], sp["test_idx"]
            sc = RobustScaler().fit(X_all[tr])
            X_sc = np.clip(sc.transform(X_all), -8.0, 8.0).astype(np.float32)
            vix_p85 = float(np.percentile(np.concatenate([vix[tr], vix[va]]), 85))

            # Non-overlapping step=H mask strictly inside each test fold
            nov = np.zeros(len(te), dtype=bool)
            nov[::h] = True
            nov_list.append(nov)
            y_list.append(y_all[te])
            f_list.append(np.full(len(te), sp["fold"], dtype=int))

            # 1. Always-Up (Drift)
            model_preds["Always-Up (Drift)"].append(np.ones(len(te), dtype=int))
            model_probs["Always-Up (Drift)"].append(None)

            # 2. Causal Regime Filter (predicts Up when Close>SMA200 & VIX<val_p85, else Down)
            reg_te = (above_sma200[te] & (vix[te] < vix_p85)).astype(int)
            reg_va = (above_sma200[va] & (vix[va] < vix_p85)).astype(int)
            model_preds["Causal Regime Filter (Close>SMA200 & VIX<val_p85)"].append(reg_te)
            model_probs["Causal Regime Filter (Close>SMA200 & VIX<val_p85)"].append(None)

            # 3 & 4. Logistic L2 & HistGB
            (plr_v, plr_t), (phgb_v, phgb_t) = _fit_tabular_pair(
                X_sc[tr], y_all[tr], X_sc[va], X_sc[te], seed=400 + h + sp["fold"]
            )
            tau_lr = _calibrate_threshold(y_all[va], plr_v)
            tau_hgb = _calibrate_threshold(y_all[va], phgb_v)
            model_preds["LogisticRegression (L2)"].append((plr_t >= tau_lr).astype(int))
            model_probs["LogisticRegression (L2)"].append(plr_t)
            model_preds["HistGradientBoosting"].append((phgb_t >= tau_hgb).astype(int))
            model_probs["HistGradientBoosting"].append(phgb_t)

            # 5. PyTorch LSTM-Trend (32->16)
            Xtr_s = _build_sequences(X_sc, tr, 20)
            Xva_s = _build_sequences(X_sc, va, 20)
            Xte_s = _build_sequences(X_sc, te, 20)
            pls_v, pls_t = _fit_lstm_probs(
                Xtr_s, y_all[tr], Xva_s, y_all[va], Xte_s, epochs=7, seed=400 + h + sp["fold"]
            )
            tau_ls = _calibrate_threshold(y_all[va], pls_v)
            model_preds["LSTM-Trend (32->16)"].append((pls_t >= tau_ls).astype(int))
            model_probs["LSTM-Trend (32->16)"].append(pls_t)

            # 6. Selective High-Conviction Regime Ensemble
            w0, w1, w2 = _find_simplex_weights(y_all[va], [pls_v, plr_v, phgb_v])
            pe_v = w0 * pls_v + w1 * plr_v + w2 * phgb_v
            pe_t = w0 * pls_t + w1 * plr_t + w2 * phgb_t
            tau_e = _calibrate_threshold(y_all[va], pe_v)
            model_preds["Regime Ensemble (LR+HGB+LSTM)"].append((pe_t >= tau_e).astype(int))
            model_probs["Regime Ensemble (LR+HGB+LSTM)"].append(pe_t)

            conv_v = np.abs(pe_v - tau_e)
            conv_t = np.abs(pe_t - tau_e)
            # Also blend conviction with regime flag agreement (val-calibrated)
            p_agree_v = ((pe_v >= tau_e).astype(int) == reg_va)
            p_agree_t = ((pe_t >= tau_e).astype(int) == reg_te)

            for c in SELECTIVE_COVERAGES_3:
                if c >= 100:
                    ens_pass[c].append(np.ones(len(te), dtype=bool))
                    ens_reg_pass[c].append(reg_te == 1)
                else:
                    cut = float(np.percentile(conv_v, 100.0 - float(c)))
                    ens_pass[c].append(conv_t >= cut)
                    # Regime-conditioned selective gate
                    cv_reg = conv_v[reg_va == 1]
                    cut_r = float(np.percentile(cv_reg, 100.0 - float(c))) if len(cv_reg) >= 10 else cut
                    ens_reg_pass[c].append((reg_te == 1) & (conv_t >= cut_r) & p_agree_t)

        y_cat = np.concatenate(y_list)
        f_cat = np.concatenate(f_list)
        nov_cat = np.concatenate(nov_list)
        base_up = float(np.mean(y_cat))
        base_up_nov = float(np.mean(y_cat[nov_cat]))
        n_oos = len(y_cat)

        models_res: dict[str, Any] = {}
        for mname in model_preds:
            pred_cat = np.concatenate(model_preds[mname])
            prob_cat = None if model_probs[mname][0] is None else np.concatenate(model_probs[mname])
            fm = _eval_binary(y_cat, pred_cat, prob_cat, base_rate=base_up, n_total=n_oos)
            nm = _eval_binary(
                y_cat[nov_cat], pred_cat[nov_cat],
                None if prob_cat is None else prob_cat[nov_cat],
                base_rate=base_up_nov, n_total=int(np.sum(nov_cat)),
            )
            models_res[mname] = {
                "full_purged": fm,
                "non_overlapping_step_H": nm,
                "per_fold_full": _per_fold_summary(f_cat, y_cat, pred_cat),
            }

        # Selective Ensemble & Regime-Gated Ensemble buckets
        pe_cat = np.concatenate(model_probs["Regime Ensemble (LR+HGB+LSTM)"])
        pred_e_cat = np.concatenate(model_preds["Regime Ensemble (LR+HGB+LSTM)"])
        sel_ens_buckets = []
        sel_reg_ens_buckets = []
        for c in SELECTIVE_COVERAGES_3:
            m1 = np.concatenate(ens_pass[c])
            m1_nov = m1 & nov_cat
            sel_ens_buckets.append(
                {
                    "target_coverage_pct": c,
                    "full_purged": _eval_binary(y_cat[m1], pred_e_cat[m1], pe_cat[m1] if np.any(m1) else None, base_rate=base_up, n_total=n_oos),
                    "non_overlapping_step_H": _eval_binary(y_cat[m1_nov], pred_e_cat[m1_nov], pe_cat[m1_nov] if np.any(m1_nov) else None, base_rate=base_up_nov, n_total=int(np.sum(nov_cat))),
                    "per_fold_full": _per_fold_summary(f_cat, y_cat, pred_e_cat, mask=m1),
                }
            )
            m2 = np.concatenate(ens_reg_pass[c])
            m2_nov = m2 & nov_cat
            sel_reg_ens_buckets.append(
                {
                    "target_coverage_pct": c,
                    "full_purged": _eval_binary(y_cat[m2], np.ones(int(np.sum(m2)), dtype=int), pe_cat[m2] if np.any(m2) else None, base_rate=base_up, n_total=n_oos),
                    "non_overlapping_step_H": _eval_binary(y_cat[m2_nov], np.ones(int(np.sum(m2_nov)), dtype=int), pe_cat[m2_nov] if np.any(m2_nov) else None, base_rate=base_up_nov, n_total=int(np.sum(nov_cat))),
                }
            )

        # Cross-asset SPY & QQQ Always-Up & Uptrend-Only Regime check
        ca_swing = {}
        for cname, cdf in (("SPY", df_spy), ("QQQ", df_qqq)):
            cc = cdf["Close"].to_numpy(dtype=np.float64)
            yc = np.zeros(len(cdf), dtype=int)
            yc[:-h] = (cc[h:] > cc[:-h]).astype(int)
            up_c = cdf["above_sma200"].to_numpy(dtype=np.float64) == 1.0
            vx_c = cdf["vix_level"].to_numpy(dtype=np.float64)
            spc = make_purged_walkforward_splits(
                n_rows=len(cdf), initial_train_val=840, test_step=260, horizon=h, val_ratio=0.18, min_idx=20, max_folds=7
            )
            yc_l, rc_l, nov_c_l = [], [], []
            for sp in spc:
                te_c = sp["test_idx"]
                v85 = float(np.percentile(np.concatenate([vx_c[sp["train_idx"]], vx_c[sp["val_idx"]]]), 85))
                nv = np.zeros(len(te_c), dtype=bool)
                nv[::h] = True
                yc_l.append(yc[te_c])
                rc_l.append(up_c[te_c] & (vx_c[te_c] < v85))
                nov_c_l.append(nv)
            yc_a = np.concatenate(yc_l)
            rc_a = np.concatenate(rc_l)
            nv_a = np.concatenate(nov_c_l)
            b_ca = float(np.mean(yc_a))
            ca_swing[cname] = {
                "always_up_full": _eval_binary(yc_a, np.ones(len(yc_a), dtype=int), base_rate=b_ca, n_total=len(yc_a)),
                "always_up_non_overlap": _eval_binary(yc_a[nv_a], np.ones(int(np.sum(nv_a)), dtype=int), base_rate=b_ca, n_total=int(np.sum(nv_a))),
                "regime_long_only_full": _eval_binary(yc_a[rc_a], np.ones(int(np.sum(rc_a)), dtype=int), base_rate=b_ca, n_total=len(yc_a)),
                "regime_long_only_non_overlap": _eval_binary(yc_a[rc_a & nv_a], np.ones(int(np.sum(rc_a & nv_a)), dtype=int), base_rate=b_ca, n_total=int(np.sum(nv_a))),
            }

        horizons_out[f"{h}D"] = {
            "horizon_days": h,
            "n_folds": len(splits),
            "N_OOS": n_oos,
            "NonOverlap_N": int(np.sum(nov_cat)),
            "oos_up_base_rate_pct": round(100.0 * base_up, 2),
            "models": models_res,
            "selective_ensemble": sel_ens_buckets,
            "selective_regime_long_ensemble": sel_reg_ens_buckets,
            "cross_asset_sanity": ca_swing,
        }

        au = models_res["Always-Up (Drift)"]
        re = models_res["Regime Ensemble (LR+HGB+LSTM)"]
        sr_top = sel_reg_ens_buckets[0]
        print(
            f"  [Track 3 | H={h:2d}D] N={n_oos} (Nov={int(np.sum(nov_cat))}) | "
            f"AlwaysUp={au['full_purged']['DirAcc_pct']:.2f}% (Nov={au['non_overlapping_step_H']['DirAcc_pct']:.2f}%) | "
            f"Ens={re['full_purged']['DirAcc_pct']:.2f}% (AUC={re['full_purged']['ROC_AUC']}, Nov={re['non_overlapping_step_H']['DirAcc_pct']:.2f}%) | "
            f"RegLong+Ens={sr_top['full_purged']['DirAcc_pct']:.2f}% (N={sr_top['full_purged']['N']})",
            flush=True,
        )

    return {
        "runtime_sec": round(time.time() - t0, 2),
        "horizons": horizons_out,
    }


# ===========================================================================
# Harvest Clean achieved_70_plus List (Strictly N >= 30, DirAcc >= 70.0%)
# ===========================================================================
def _collect_achieved_70_plus(t1a: dict, t1b: dict, t2: dict, t3: dict) -> list[dict[str, Any]]:
    hits: list[dict[str, Any]] = []

    def _maybe_add(
        track: str,
        asset: str,
        horizon: str,
        setup: str,
        m: dict[str, Any],
        metric_type: str,
        extra: dict[str, Any] | None = None,
    ) -> None:
        n = int(m.get("N", 0))
        acc = float(m.get("DirAcc_pct", 0.0))
        if n >= 30 and acc >= 70.0:
            row = {
                "track": track,
                "asset": asset,
                "horizon": horizon,
                "setup": setup,
                "evaluation_type": metric_type,
                "N": n,
                "Coverage_pct": m.get("Coverage_pct"),
                "DirAcc_pct": acc,
                "BalAcc_pct": m.get("BalAcc_pct"),
                "ROC_AUC": m.get("ROC_AUC"),
                "p_vs_50": m.get("p_vs_50"),
                "p_vs_base": m.get("p_vs_base"),
            }
            if extra:
                row.update(extra)
            hits.append(row)

    # Track 1A Holdout
    h1a = t1a["holdout_N154"]
    for key, label in (
        ("baseline_lstm_finbert_selective", "LSTM+FinBERT (Baseline)"),
        ("meta_logistic_l2_selective", "Meta Logistic L2 (LSTM+FinBERT+Env+PA)"),
        ("meta_histgb_selective", "Meta HistGB (LSTM+FinBERT+Env+PA)"),
        ("meta_soft_blend_selective", "Meta Soft-Blend (LSTM+FinBERT+Env+PA)"),
        ("metalabel_correctness_gate_selective", "Meta-Labeling Correctness Gate"),
    ):
        for b in h1a[key]:
            _maybe_add("1A_Holdout", "AAPL", "1D", f"{label} @ target {b['target_coverage_pct']}% cov", b, "holdout_N154")
    _maybe_add("1A_Holdout", "AAPL", "1D", "Volatility-Envelope Pullback + LSTM Agreement", h1a["envelope_pullback_lstm_agreement"], "holdout_N154")

    # Track 1A Dataset A WF
    for b in t1a["dataset_a_wf_finbert"]["soft_blend_selective"]:
        _maybe_add("1A_DatasetA_WF", "AAPL", "1D", f"Soft-Blend + FinBERT + Env @ {b['target_coverage_pct']}% cov", b, "purged_wf_7fold")
    _maybe_add("1A_DatasetA_WF", "AAPL", "1D", "Volatility-Envelope Pullback + Ensemble Agreement", t1a["dataset_a_wf_finbert"]["envelope_pullback_ensemble_agreement"], "purged_wf_7fold")

    # Track 1B Dataset B WF
    for g in t1b["pullback_regime_gates"]:
        _maybe_add("1B_DatasetB_WF", "AAPL", "1D", g["setup"], g, "purged_wf_7fold")
    for b in t1b["pullback_metalabel_selective"]:
        _maybe_add("1B_DatasetB_WF", "AAPL", "1D", b["setup"], b, "purged_wf_7fold")
    for b in t1b["all_bar_ensemble_selective"]:
        _maybe_add("1B_DatasetB_WF", "AAPL", "1D", f"All-Bar Ensemble @ {b['target_coverage_pct']}% cov", b, "purged_wf_7fold")

    # Track 2 (AAPL, SPY, QQQ)
    for asset in ("AAPL", "SPY", "QQQ"):
        for hkey, hdata in t2[asset]["horizons"].items():
            for skey, sdata in hdata["setups"].items():
                _maybe_add(
                    "2_DipInUptrend",
                    asset,
                    hkey,
                    sdata["label"],
                    sdata["full_purged"],
                    "purged_wf_full",
                    extra={"p_vs_uptrend_base": sdata["full_purged"]["p_vs_uptrend_base"]},
                )
                _maybe_add(
                    "2_DipInUptrend",
                    asset,
                    hkey,
                    sdata["label"],
                    sdata["non_overlapping_cooldown"],
                    "non_overlapping_cooldown",
                    extra={"p_vs_uptrend_base": sdata["non_overlapping_cooldown"]["p_vs_uptrend_base"]},
                )

    # Track 3 Swing Trend
    for hkey, hdata in t3["horizons"].items():
        for mname, mdata in hdata["models"].items():
            _maybe_add("3_SwingTrend", "AAPL", hkey, mname, mdata["full_purged"], "purged_wf_full")
            _maybe_add("3_SwingTrend", "AAPL", hkey, mname, mdata["non_overlapping_step_H"], "non_overlapping_step_H")
        for b in hdata["selective_ensemble"]:
            _maybe_add("3_SwingTrend", "AAPL", hkey, f"Regime Ensemble @ {b['target_coverage_pct']}% cov", b["full_purged"], "purged_wf_full")
            _maybe_add("3_SwingTrend", "AAPL", hkey, f"Regime Ensemble @ {b['target_coverage_pct']}% cov", b["non_overlapping_step_H"], "non_overlapping_step_H")
        for b in hdata["selective_regime_long_ensemble"]:
            _maybe_add("3_SwingTrend", "AAPL", hkey, f"Regime Long + Ensemble @ {b['target_coverage_pct']}% cov", b["full_purged"], "purged_wf_full")
            _maybe_add("3_SwingTrend", "AAPL", hkey, f"Regime Long + Ensemble @ {b['target_coverage_pct']}% cov", b["non_overlapping_step_H"], "non_overlapping_step_H")
        for ca_name, ca_d in hdata["cross_asset_sanity"].items():
            _maybe_add("3_SwingTrend_CrossAsset", ca_name, hkey, "Always-Up (Drift)", ca_d["always_up_full"], "purged_wf_full")
            _maybe_add("3_SwingTrend_CrossAsset", ca_name, hkey, "Regime Long-Only (Close>SMA200 & VIX<val_p85)", ca_d["regime_long_only_full"], "purged_wf_full")
            _maybe_add("3_SwingTrend_CrossAsset", ca_name, hkey, "Regime Long-Only (Close>SMA200 & VIX<val_p85)", ca_d["regime_long_only_non_overlap"], "non_overlapping_step_H")

    # Sort descending by DirAcc_pct, then N
    hits.sort(key=lambda r: (r["DirAcc_pct"], r["N"]), reverse=True)
    return hits


def main() -> None:
    t_start = time.time()
    print("=== StockSentinel FYP — Breakthrough 70%+ Directional Study ===", flush=True)

    # Load extended Dataset B (read-only)
    raw_ext = pd.read_csv(EXT_CSV, index_col=0, parse_dates=True)
    raw_ext.index = pd.to_datetime(raw_ext.index).tz_localize(None).normalize()
    raw_ext = raw_ext.sort_index()
    print(f"Loaded extended dataset: {raw_ext.shape} ({raw_ext.index[0].date()} -> {raw_ext.index[-1].date()})", flush=True)

    # Runtime prefix-invariance verification on build_causal_directional_features
    pi_check = verify_prefix_invariance(raw_ext)
    print(f"Prefix-invariance check PASSED: {pi_check['n_features_checked']} features, max_diff={pi_check['max_abs_diff']}", flush=True)

    df_b = build_causal_directional_features(raw_ext)
    req_b = [c for c in CORE_ML_FEATURES + CROSS_ASSET_EXTRA_FEATURES if c in df_b.columns] + ["sma200", "rsi_2", "bb_pct_b", "zscore_20"]
    df_b = df_b.dropna(subset=req_b).copy()
    print(f"Dataset B causal feature matrix: {df_b.shape} ({df_b.index[0].date()} -> {df_b.index[-1].date()})", flush=True)

    t1a = run_track1a_holdout_and_dataset_a()
    t1b = run_track1b_dataset_b_pullback(df_b)
    t2 = run_track2_all_assets(raw_ext, df_b)
    t3 = run_track3_swing_trend(raw_ext, df_b)

    achieved_70 = _collect_achieved_70_plus(t1a, t1b, t2, t3)
    total_sec = round(time.time() - t_start, 2)

    payload = {
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "runtime_sec": total_sec,
        "methodology_note": (
            "All scalers (RobustScaler), quantiles, thresholds, conviction cutoffs, "
            "and blend weights are fitted strictly on train_idx/val_idx inside each "
            "chronological expanding walk-forward fold. Every horizon H >= 1 enforces "
            "strict target purging (max(train_idx) + H <= min(val_idx) and "
            "max(val_idx) + H <= min(test_idx)) via make_purged_walkforward_splits. "
            "Multi-day setups additionally report strictly non-overlapping cooldown / step=H results."
        ),
        "prefix_invariance_verified": bool(pi_check["passed"]),
        "prefix_invariance_check": pi_check,
        "criteria_70_plus": {"min_DirAcc_pct": 70.0, "min_N": 30},
        "achieved_70_plus_count": len(achieved_70),
        "achieved_70_plus": achieved_70,
        "track_1a_selective_finbert": t1a,
        "track_1b_dataset_b_pullback": t1b,
        "track_2_oversold_dip_in_uptrend": t2,
        "track_3_swing_trend": t3,
    }

    clean = _sanitize_for_json(payload)
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(clean, indent=2, allow_nan=False), encoding="utf-8")
    print(f"\nSaved strictly finite JSON -> {OUT_JSON} ({len(achieved_70)} configs >= 70.0%, total {total_sec:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
