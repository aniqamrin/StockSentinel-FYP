"""
StockSentinel FYP — Triple-Barrier Meta-Labeling Study (AAPL, SPY, QQQ)
-----------------------------------------------------------------------
Implements López de Prado Triple-Barrier Labeling and Secondary Meta-Labeling
across AAPL (full OHLCV intrabar barriers), SPY, and QQQ (explicitly flagged
close-only barriers) using raw_data/prices/AAPL_ohlcv_extended.csv (2015–2026).

Primary Causal Signals (evaluated independently):
  1. lwma_env_pullback        — LWMA(5/10) Volatility-Envelope Pullback Re-Entry
                                (AAPL uses src.candlestick_rules.compute_candlestick_features;
                                SPY/QQQ use an honest close-only equivalent).
  2. secular_uptrend_pullback — Close > SMA(200) and RSI(2) < thr, where thr is
                                selected strictly on each fold's train split.
  3. sr_sbr_rbs_tl_reaction   — Causal pivot-confirmed SR / SBR / RBS / Trendline
                                reaction bars (AAPL via compute_candlestick_features;
                                SPY/QQQ via a causal close-only pivot detector).

Triple-Barrier Configurations (forward scan strictly inside [t+1 .. t+max_hold]):
  - sym_1.5_1.5_h10   : +1.5 ATR / -1.5 ATR, max_hold=10 (breakeven 50.0%)
  - swing_2.0_1.5_h15 : +2.0 ATR / -1.5 ATR, max_hold=15 (breakeven 42.9%)
  - asym_1.5_2.0_h10  : +1.5 ATR / -2.0 ATR, max_hold=10 (breakeven 57.1%)
  - asym_1.0_2.0_h10  : +1.0 ATR / -2.0 ATR, max_hold=10 (breakeven 66.7%)

Every barrier result explicitly reports profit factor, expected R-multiple,
expected net return (10 bps round-trip cost), theoretical no-timeout breakeven
hit rate, Balanced Accuracy, ROC-AUC, exact binomial p-values (vs 50%, vs
unfiltered primary base rate, and vs breakeven hit rate), per-fold breakdown,
and strictly non-overlapping exit-bar cooldown trade metrics.

Strict anti-leakage guarantees:
  - Chronological expanding walk-forward with mandatory horizon purging via
    src.advanced_targets.make_purged_walkforward_splits (horizon = max_hold).
  - RobustScaler, RSI(2) threshold, label-uniqueness weights, ensemble blend
    weights, balanced threshold, and selective conviction cutoffs (70%, 50%,
    35% coverage) are fitted strictly on train/val inside each fold.
  - Runtime prefix-invariance perturbation check proves zero look-ahead (<= t)
    for build_causal_barrier_features across OHLCV (AAPL) and close-only (SPY).

Outputs:
  - StockSentinel_FYP/results/breakthrough_70_barrier.json (allow_nan=False)
"""

from __future__ import annotations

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
os.environ.setdefault("MPLCONFIGDIR", str(MPL_CACHE))
os.environ.setdefault("KERAS_HOME", str(MPL_CACHE / "keras"))
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import pandas as pd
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
from src.candlestick_rules import _causal_atr, _lwma, compute_candlestick_features

DAILY_CSV = ROOT / "raw_data" / "prices" / "AAPL_ohlcv_extended.csv"
OUT_JSON = ROOT / "results" / "breakthrough_70_barrier.json"

TICKERS: tuple[str, ...] = ("AAPL", "SPY", "QQQ")
PRIMARY_SIGNALS: tuple[str, ...] = (
    "lwma_env_pullback",
    "secular_uptrend_pullback",
    "sr_sbr_rbs_tl_reaction",
)
BARRIER_CONFIGS: tuple[dict[str, Any], ...] = (
    {"id": "sym_1.5_1.5_h10", "label": "+1.5/-1.5 ATR (H=10)", "tp_atr": 1.5, "sl_atr": 1.5, "max_hold": 10},
    {"id": "swing_2.0_1.5_h15", "label": "+2.0/-1.5 ATR (H=15)", "tp_atr": 2.0, "sl_atr": 1.5, "max_hold": 15},
    {"id": "asym_1.5_2.0_h10", "label": "+1.5/-2.0 ATR (H=10)", "tp_atr": 1.5, "sl_atr": 2.0, "max_hold": 10},
    {"id": "asym_1.0_2.0_h10", "label": "+1.0/-2.0 ATR (H=10)", "tp_atr": 1.0, "sl_atr": 2.0, "max_hold": 10},
)
COVERAGE_LEVELS: tuple[int, ...] = (100, 70, 50, 35)
RSI2_CANDIDATES: tuple[float, ...] = (10.0, 15.0, 20.0, 25.0, 30.0)
ROUND_TRIP_COST_FRAC = 0.0010  # 10 bps equity round-trip friction
PF_FINITE_CAP = 99.99

INITIAL_TRAIN_VAL = 900
TEST_STEP = 285
VAL_RATIO = 0.22
MAX_FOLDS = 7


# =============================================================================
# 1. Numeric & Statistical Helpers (finite-safe)
# =============================================================================

def _safe_float(v: float | int | None, ndigits: int = 4) -> float | None:
    if v is None:
        return None
    fv = float(v)
    if not math.isfinite(fv):
        return None
    return round(fv, ndigits)


def _binom_p_greater(k: int, n: int, p0: float) -> float:
    if n <= 0:
        return 1.0
    p_clamped = min(max(float(p0), 1e-6), 1.0 - 1e-6)
    return float(stats.binomtest(int(k), int(n), p=p_clamped, alternative="greater").pvalue)


def _sanitize_json(obj: Any) -> Any:
    """Recursively replace NaN/Inf floats with None before allow_nan=False dump."""
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        fv = float(obj)
        return fv if math.isfinite(fv) else None
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    return obj


def _causal_rsi(close: pd.Series, period: int = 2) -> pd.Series:
    """Strictly causal Wilder RSI using only bars <= t."""
    delta = close.diff().fillna(0.0)
    gain = delta.clip(lower=0.0)
    loss = (-delta.clip(upper=0.0))
    alpha = 1.0 / float(max(1, period))
    avg_gain = gain.ewm(alpha=alpha, adjust=False, min_periods=1).mean()
    avg_loss = loss.ewm(alpha=alpha, adjust=False, min_periods=1).mean()
    rs = avg_gain / avg_loss.clip(lower=1e-12)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    flat_mask = (avg_gain <= 1e-12) & (avg_loss <= 1e-12)
    rsi = rsi.where(~flat_mask, 50.0)
    return rsi.clip(0.0, 100.0)


def _profit_factor(values: np.ndarray) -> tuple[float, bool]:
    """Compute finite-safe profit factor; returns (pf, zero_loss_flag)."""
    if len(values) == 0:
        return 0.0, False
    pos = float(np.sum(values[values > 0.0]))
    neg = float(np.abs(np.sum(values[values < 0.0])))
    if neg <= 1e-12:
        if pos > 0.0:
            return PF_FINITE_CAP, True
        return 0.0, False
    return min(pos / neg, PF_FINITE_CAP), False


# =============================================================================
# 2. Strictly Causal Close-Only Detectors (SPY / QQQ — zero synthetic OHLC)
# =============================================================================

def _detect_close_only_lwma_pullback(close: np.ndarray, atr_close: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Strictly causal close-only Bollinger(20,2) + LWMA(5/10) + EMA(50) pullback
    re-entry detector for tickers where only closing prices exist (SPY, QQQ).
    """
    n = len(close)
    sig = np.zeros(n, dtype=np.float64)
    bias_arr = np.zeros(n, dtype=np.float64)
    if n == 0:
        return sig, bias_arr

    cs = pd.Series(close)
    bb_mid = cs.rolling(20, min_periods=1).mean().to_numpy(dtype=np.float64)
    ema50 = cs.ewm(span=50, adjust=False, min_periods=1).mean().to_numpy(dtype=np.float64)
    lwma5 = _lwma(close, 5)
    lwma10 = _lwma(close, 10)

    active_bias = 0.0
    last_trigger_bar = -999
    reentry_window = 10

    for t in range(1, n):
        ct = close[t]
        cprev = close[t - 1]
        mid_t = bb_mid[t]
        mid_prev = bb_mid[t - 1]
        if not (np.isfinite(ct) and np.isfinite(mid_t) and np.isfinite(lwma5[t]) and np.isfinite(lwma10[t])):
            continue

        lo_ma = min(lwma5[t], lwma10[t])
        hi_ma = max(lwma5[t], lwma10[t])
        pad = 0.15 * max(atr_close[t], ct * 1e-4)

        # Mid-envelope directional cross updates active bias strictly causally
        if cprev <= mid_prev and ct > mid_t and ct > hi_ma:
            active_bias = 1.0 if ct >= ema50[t] else 0.75
            last_trigger_bar = t
        elif cprev >= mid_prev and ct < mid_t and ct < lo_ma:
            active_bias = -1.0 if ct <= ema50[t] else -0.75
            last_trigger_bar = t
        elif (t - last_trigger_bar) > reentry_window:
            active_bias = 0.0

        bias_arr[t] = active_bias

        if (t - last_trigger_bar) <= reentry_window and t > last_trigger_bar:
            if active_bias > 0.0 and (ct <= hi_ma + pad) and (ct >= lo_ma - pad) and (ct >= cprev) and (ct >= ema50[t] * 0.995):
                sig[t] = active_bias
            elif active_bias < 0.0 and (ct >= lo_ma - pad) and (ct <= hi_ma + pad) and (ct <= cprev) and (ct <= ema50[t] * 1.005):
                sig[t] = active_bias

    return sig, bias_arr


def _detect_close_only_sr_structure(
    close: np.ndarray,
    pivot_k: int = 3,
    tol_pct: float = 0.0055,
    max_zones: int = 8,
    lookback_bars: int = 90,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Strictly causal close-only pivot Support / Resistance / RBS / SBR / Trendline
    reaction detector. Pivots at p = t - k are confirmed ONLY at bar t using
    [p - k .. t] and enter the active pool strictly for bars >= t + 1.
    """
    n = len(close)
    vote = np.zeros(n, dtype=np.float64)
    score = np.zeros(n, dtype=np.float64)
    if n == 0:
        return vote, score

    k = max(1, int(pivot_k))
    tol = max(1e-5, float(tol_pct))
    zones: list[dict[str, Any]] = []
    pivot_highs: list[tuple[int, float]] = []
    pivot_lows: list[tuple[int, float]] = []

    for t in range(n):
        ct = close[t]
        if not (np.isfinite(ct) and ct > 0.0):
            continue
        bull_react = t > 0 and ct > close[t - 1]
        bear_react = t > 0 and ct < close[t - 1]

        # Step 1: Test bar t strictly against prior confirmed zones (<= t - 1)
        sup_hit = False
        res_hit = False
        rbs_hit = False
        sbr_hit = False
        for z in zones:
            if not z["alive"] or (t - z["last_bar"]) > lookback_bars:
                continue
            lvl = z["level"]
            role = z["role"]
            if role == "support":
                if (lvl * (1.0 - 1.2 * tol) <= ct <= lvl * (1.0 + tol)) and bull_react:
                    sup_hit = True
            elif role == "rbs":
                if (t > z["flipped_bar"]) and (lvl * (1.0 - 1.2 * tol) <= ct <= lvl * (1.0 + tol)) and bull_react:
                    rbs_hit = True
            elif role == "resistance":
                if (lvl * (1.0 - tol) <= ct <= lvl * (1.0 + 1.2 * tol)) and bear_react:
                    res_hit = True
            elif role == "sbr":
                if (t > z["flipped_bar"]) and (lvl * (1.0 - tol) <= ct <= lvl * (1.0 + 1.2 * tol)) and bear_react:
                    sbr_hit = True

        # Step 2: Rising / falling confirmed pivot trendlines (confirmed <= t - 1)
        tl_bull = False
        tl_bear = False
        if len(pivot_lows) >= 2:
            for j in range(len(pivot_lows) - 1, 0, -1):
                p2, v2 = pivot_lows[j]
                if (t - p2) < 2 or (t - p2) > lookback_bars:
                    continue
                found = False
                for i in range(j - 1, -1, -1):
                    p1, v1 = pivot_lows[i]
                    if (t - p1) > lookback_bars:
                        break
                    if (p2 - p1) >= (k + 1) and v2 > v1:
                        slope = (v2 - v1) / float(p2 - p1)
                        if 0.0 < (slope / max(v2, 1e-8)) <= 0.025:
                            tl_sup = v2 + slope * float(t - p2)
                            if (tl_sup * (1.0 - 1.2 * tol) <= ct <= tl_sup * (1.0 + tol)) and bull_react:
                                tl_bull = True
                            found = True
                            break
                if found:
                    break

        if len(pivot_highs) >= 2:
            for j in range(len(pivot_highs) - 1, 0, -1):
                p2, v2 = pivot_highs[j]
                if (t - p2) < 2 or (t - p2) > lookback_bars:
                    continue
                found = False
                for i in range(j - 1, -1, -1):
                    p1, v1 = pivot_highs[i]
                    if (t - p1) > lookback_bars:
                        break
                    if (p2 - p1) >= (k + 1) and v2 < v1:
                        slope = (v2 - v1) / float(p2 - p1)
                        if 0.0 < (-slope / max(v2, 1e-8)) <= 0.025:
                            tl_res = v2 + slope * float(t - p2)
                            if (tl_res * (1.0 - tol) <= ct <= tl_res * (1.0 + 1.2 * tol)) and bear_react:
                                tl_bear = True
                            found = True
                            break
                if found:
                    break

        bar_vote = (
            (1.0 if sup_hit else 0.0)
            + (1.0 if rbs_hit else 0.0)
            + (1.0 if tl_bull else 0.0)
            - (1.0 if res_hit else 0.0)
            - (1.0 if sbr_hit else 0.0)
            - (1.0 if tl_bear else 0.0)
        )
        vote[t] = bar_vote
        score[t] = float(np.clip(bar_vote / 3.0, -1.0, 1.0))

        # Step 3: Update role flips using close[t] (effective strictly >= t + 1)
        for z in zones:
            if not z["alive"]:
                continue
            lvl = z["level"]
            if z["role"] == "resistance" and ct > lvl * (1.0 + 0.8 * tol):
                z["role"] = "rbs"
                z["flipped_bar"] = t
                z["last_bar"] = t
            elif z["role"] == "support" and ct < lvl * (1.0 - 0.8 * tol):
                z["role"] = "sbr"
                z["flipped_bar"] = t
                z["last_bar"] = t
            elif z["role"] == "rbs" and ct < lvl * (1.0 - 1.8 * tol):
                z["alive"] = False
            elif z["role"] == "sbr" and ct > lvl * (1.0 + 1.8 * tol):
                z["alive"] = False

        # Step 4: Confirm candidate pivot p = t - k using strictly [t - 2k .. t]
        p = t - k
        if p >= k:
            win = close[p - k : t + 1]
            if np.all(np.isfinite(win)):
                pv = close[p]
                if pv >= float(np.max(win)) and pv > float(np.min(win)):
                    pivot_highs.append((p, float(pv)))
                    pivot_highs = pivot_highs[-16:]
                    zones.append({"level": float(pv), "role": "resistance", "alive": True, "last_bar": t, "flipped_bar": -1})
                elif pv <= float(np.min(win)) and pv < float(np.max(win)):
                    pivot_lows.append((p, float(pv)))
                    pivot_lows = pivot_lows[-16:]
                    zones.append({"level": float(pv), "role": "support", "alive": True, "last_bar": t, "flipped_bar": -1})

        if len(zones) > max_zones * 2:
            zones = [z for z in zones if z["alive"] and (t - z["last_bar"]) <= lookback_bars][-max_zones:]

    return vote, score


# =============================================================================
# 3. Public Strictly Causal Feature Builder (prefix-invariance contract)
# =============================================================================

BASE_META_FEATURE_COLS: list[str] = [
    "atr_pct",
    "rv_5",
    "rv_20",
    "rv_ratio_5_20",
    "bb_width_20",
    "bb_pos_20",
    "dist_ema20_atr",
    "dist_ema50_atr",
    "dist_sma200_atr",
    "close_gt_sma200",
    "ret_1d",
    "ret_3d",
    "ret_5d",
    "ret_20d",
    "rsi_2",
    "rsi_14",
    "roc_z20",
    "vix_level",
    "vix_chg_5d",
    "vix_chg_20d",
    "vix_rv_ratio",
    "spy_ret_5d",
    "spy_ret_20d",
    "qqq_ret_5d",
    "qqq_ret_20d",
    "rel_str_spy_20d",
    "rel_str_qqq_20d",
    "tnx_chg_5d",
    "env_score",
    "sr_structural_score",
]

OHLC_EXTRA_META_COLS: list[str] = [
    "range_atr_ratio",
    "vol_ratio_20",
    "body_ratio",
    "close_pos_in_range",
    "pa_score",
    "w1_env_bias",
    "mn_env_bias",
]


def build_causal_barrier_features(df: pd.DataFrame, ticker: str = "AAPL") -> pd.DataFrame:
    """
    Build strictly causal (<= t) primary signals and meta-labeling context features.

    Parameters
    ----------
    df : DataFrame
        Schema matching raw_data/prices/AAPL_ohlcv_extended.csv:
        Date, Open, High, Low, Close, Volume, SPY_Close, QQQ_Close, VIX_Close, TNX_Close.
    ticker : {"AAPL", "SPY", "QQQ"}
        AAPL uses full OHLCV via src.candlestick_rules.compute_candlestick_features.
        SPY and QQQ use honest close-only volatility, LWMA(5/10), and SR/SBR/RBS/TL signals.
    """
    tkr = ticker.upper().strip()
    if tkr not in TICKERS:
        raise ValueError(f"Unsupported ticker '{ticker}'; expected one of {TICKERS}")

    eps = 1e-8
    is_ohlc = tkr == "AAPL"
    if is_ohlc:
        c = df["Close"].astype(float)
        o = df["Open"].astype(float)
        h = df["High"].astype(float)
        l = df["Low"].astype(float)
        v = df["Volume"].astype(float)
        atr = pd.Series(
            _causal_atr(h.to_numpy(dtype=np.float64), l.to_numpy(dtype=np.float64), c.to_numpy(dtype=np.float64), period=14),
            index=df.index,
        )
        cf = compute_candlestick_features(df[["Open", "High", "Low", "Close", "Volume"]].copy())
        lwma_env_sig = cf["env_pullback_reentry_sig"].to_numpy(dtype=np.float64)
        sr_vote = (
            cf["sr_support_bounce"]
            + cf["sr_resist_reject"]
            + cf["sbr_rbs_flip_sig"]
            + cf["trendline_sig"]
        ).to_numpy(dtype=np.float64)
        env_score = cf["env_score"].to_numpy(dtype=np.float64)
        sr_score = cf["sr_structural_score"].to_numpy(dtype=np.float64)
        range_atr_ratio = ((h - l) / atr.clip(lower=eps)).clip(0.0, 10.0)
        vol_sma20 = v.rolling(20, min_periods=1).mean().clip(lower=eps)
        vol_ratio_20 = (v / vol_sma20).clip(0.0, 10.0)
        body_ratio = cf["body_ratio"]
        close_pos_in_range = cf["close_pos_in_range"]
        pa_score = cf["pa_score"]
        w1_env_bias = cf["w1_env_bias"]
        mn_env_bias = cf["mn_env_bias"]
    else:
        col_name = f"{tkr}_Close"
        c = df[col_name].astype(float)
        c_np = c.to_numpy(dtype=np.float64)
        tr_close = c.diff().abs().fillna(0.0)
        atr = tr_close.rolling(14, min_periods=1).mean().clip(lower=eps)
        lwma_env_sig, _ = _detect_close_only_lwma_pullback(c_np, atr.to_numpy(dtype=np.float64))
        sr_vote, sr_score = _detect_close_only_sr_structure(c_np, pivot_k=3, tol_pct=0.0055)
        env_score = lwma_env_sig.copy()

    # Common strictly causal price/volatility/trend context
    atr_safe = atr.clip(lower=eps)
    c_safe = c.clip(lower=eps)
    log_ret = np.log(c_safe / c_safe.shift(1).bfill().clip(lower=eps)).fillna(0.0)
    rv_5 = log_ret.rolling(5, min_periods=2).std().fillna(0.0) * math.sqrt(252.0)
    rv_20 = log_ret.rolling(20, min_periods=5).std().fillna(0.0) * math.sqrt(252.0)
    rv_ratio_5_20 = (rv_5 / rv_20.clip(lower=1e-4)).clip(0.0, 5.0)

    sma20 = c.rolling(20, min_periods=1).mean()
    std20 = c.rolling(20, min_periods=1).std().fillna(0.0)
    bb_width_20 = ((4.0 * std20) / sma20.clip(lower=eps)).clip(0.0, 1.0)
    bb_pos_20 = ((c - (sma20 - 2.0 * std20)) / (4.0 * std20).clip(lower=eps)).clip(-1.0, 2.0)

    ema20 = c.ewm(span=20, adjust=False, min_periods=1).mean()
    ema50 = c.ewm(span=50, adjust=False, min_periods=1).mean()
    sma200 = c.rolling(200, min_periods=200).mean()
    sma200_filled = sma200.fillna(c.expanding(min_periods=1).mean())

    dist_ema20_atr = ((c - ema20) / atr_safe).clip(-10.0, 10.0)
    dist_ema50_atr = ((c - ema50) / atr_safe).clip(-15.0, 15.0)
    dist_sma200_atr = ((c - sma200_filled) / atr_safe).clip(-25.0, 25.0)
    close_gt_sma200 = ((c > sma200) & sma200.notna()).astype(np.float64)

    ret_1d = c.pct_change(1).fillna(0.0).clip(-0.30, 0.30)
    ret_3d = c.pct_change(3).fillna(0.0).clip(-0.40, 0.40)
    ret_5d = c.pct_change(5).fillna(0.0).clip(-0.50, 0.50)
    ret_20d = c.pct_change(20).fillna(0.0).clip(-0.60, 0.60)
    rsi_2 = _causal_rsi(c, period=2)
    rsi_14 = _causal_rsi(c, period=14)
    ret_mean20 = log_ret.rolling(20, min_periods=5).mean().fillna(0.0)
    ret_std20 = log_ret.rolling(20, min_periods=5).std().fillna(0.0).clip(lower=1e-5)
    roc_z20 = ((log_ret - ret_mean20) / ret_std20).clip(-6.0, 6.0)

    # Macro / cross-asset context (all strictly <= t)
    vix = df["VIX_Close"].astype(float).clip(lower=eps)
    vix_chg_5d = vix.pct_change(5).fillna(0.0).clip(-1.0, 2.0)
    vix_chg_20d = vix.pct_change(20).fillna(0.0).clip(-1.0, 3.0)
    vix_rv_ratio = ((vix / 100.0) / rv_20.clip(lower=0.05)).clip(0.0, 6.0)

    spy_c = df["SPY_Close"].astype(float).clip(lower=eps)
    qqq_c = df["QQQ_Close"].astype(float).clip(lower=eps)
    tnx = df["TNX_Close"].astype(float)
    spy_ret_5d = spy_c.pct_change(5).fillna(0.0).clip(-0.40, 0.40)
    spy_ret_20d = spy_c.pct_change(20).fillna(0.0).clip(-0.50, 0.50)
    qqq_ret_5d = qqq_c.pct_change(5).fillna(0.0).clip(-0.40, 0.40)
    qqq_ret_20d = qqq_c.pct_change(20).fillna(0.0).clip(-0.50, 0.50)
    rel_str_spy_20d = (ret_20d - spy_ret_20d).clip(-0.50, 0.50)
    rel_str_qqq_20d = (ret_20d - qqq_ret_20d).clip(-0.50, 0.50)
    tnx_chg_5d = tnx.diff(5).fillna(0.0).clip(-1.5, 1.5)

    out_dict: dict[str, Any] = {
        "ticker_close": c.to_numpy(dtype=np.float64),
        "atr_14": atr_safe.to_numpy(dtype=np.float64),
        "atr_pct": (atr_safe / c_safe).clip(0.0, 0.25).to_numpy(dtype=np.float64),
        "rv_5": rv_5.to_numpy(dtype=np.float64),
        "rv_20": rv_20.to_numpy(dtype=np.float64),
        "rv_ratio_5_20": rv_ratio_5_20.to_numpy(dtype=np.float64),
        "bb_width_20": bb_width_20.to_numpy(dtype=np.float64),
        "bb_pos_20": bb_pos_20.to_numpy(dtype=np.float64),
        "dist_ema20_atr": dist_ema20_atr.to_numpy(dtype=np.float64),
        "dist_ema50_atr": dist_ema50_atr.to_numpy(dtype=np.float64),
        "dist_sma200_atr": dist_sma200_atr.to_numpy(dtype=np.float64),
        "close_gt_sma200": close_gt_sma200.to_numpy(dtype=np.float64),
        "ret_1d": ret_1d.to_numpy(dtype=np.float64),
        "ret_3d": ret_3d.to_numpy(dtype=np.float64),
        "ret_5d": ret_5d.to_numpy(dtype=np.float64),
        "ret_20d": ret_20d.to_numpy(dtype=np.float64),
        "rsi_2": rsi_2.to_numpy(dtype=np.float64),
        "rsi_14": rsi_14.to_numpy(dtype=np.float64),
        "roc_z20": roc_z20.to_numpy(dtype=np.float64),
        "vix_level": vix.to_numpy(dtype=np.float64),
        "vix_chg_5d": vix_chg_5d.to_numpy(dtype=np.float64),
        "vix_chg_20d": vix_chg_20d.to_numpy(dtype=np.float64),
        "vix_rv_ratio": vix_rv_ratio.to_numpy(dtype=np.float64),
        "spy_ret_5d": spy_ret_5d.to_numpy(dtype=np.float64),
        "spy_ret_20d": spy_ret_20d.to_numpy(dtype=np.float64),
        "qqq_ret_5d": qqq_ret_5d.to_numpy(dtype=np.float64),
        "qqq_ret_20d": qqq_ret_20d.to_numpy(dtype=np.float64),
        "rel_str_spy_20d": rel_str_spy_20d.to_numpy(dtype=np.float64),
        "rel_str_qqq_20d": rel_str_qqq_20d.to_numpy(dtype=np.float64),
        "tnx_chg_5d": tnx_chg_5d.to_numpy(dtype=np.float64),
        "env_score": env_score,
        "sr_structural_score": sr_score,
        "lwma_env_pullback_sig": lwma_env_sig,
        "sr_sbr_rbs_tl_sig": sr_vote,
        "sma200_ready": sma200.notna().astype(np.float64).to_numpy(dtype=np.float64),
    }

    if is_ohlc:
        out_dict.update(
            {
                "range_atr_ratio": range_atr_ratio.to_numpy(dtype=np.float64),
                "vol_ratio_20": vol_ratio_20.to_numpy(dtype=np.float64),
                "body_ratio": body_ratio.to_numpy(dtype=np.float64),
                "close_pos_in_range": close_pos_in_range.to_numpy(dtype=np.float64),
                "pa_score": pa_score.to_numpy(dtype=np.float64),
                "w1_env_bias": w1_env_bias.to_numpy(dtype=np.float64),
                "mn_env_bias": mn_env_bias.to_numpy(dtype=np.float64),
            }
        )

    out_df = pd.DataFrame(out_dict, index=df.index)
    out_df = out_df.replace([np.inf, -np.inf], 0.0).fillna(0.0)
    return out_df


# =============================================================================
# 4. Triple-Barrier Forward Labeler & Uniqueness Weighting
# =============================================================================

def compute_triple_barrier_labels(
    df: pd.DataFrame,
    close: np.ndarray,
    atr: np.ndarray,
    sides: np.ndarray,
    tp_atr: float,
    sl_atr: float,
    max_hold: int,
    use_ohlc_intrabar: bool,
) -> dict[str, np.ndarray]:
    """
    Strictly forward Triple-Barrier labeling inside [t+1 .. t+max_hold].

    Labels:
      y = 1 : upper profit-take barrier hit strictly before lower stop and timeout
      y = 0 : lower stop-loss hit first, same-bar tie (conservative stop-first),
              or vertical max_hold timeout reached without touching upper barrier.
    """
    n = len(close)
    y = np.zeros(n, dtype=int)
    valid = np.zeros(n, dtype=bool)
    exit_bar = np.arange(n, dtype=int)
    ret_r = np.zeros(n, dtype=np.float64)
    ret_pct = np.zeros(n, dtype=np.float64)
    outcome_code = np.full(n, -1, dtype=int)  # 1=upper, 0=lower, 2=timeout

    if use_ohlc_intrabar:
        high = df["High"].to_numpy(dtype=np.float64)
        low = df["Low"].to_numpy(dtype=np.float64)
    else:
        high = close
        low = close

    r_win = float(tp_atr) / float(sl_atr)

    for t in range(n - max_hold):
        s = float(sides[t])
        if s == 0.0:
            continue
        sign_s = 1.0 if s > 0.0 else -1.0
        p0 = float(close[t])
        atr_t = float(atr[t])
        if not (math.isfinite(p0) and p0 > 0.0 and math.isfinite(atr_t) and atr_t > 1e-8):
            continue

        tp_dist = float(tp_atr) * atr_t
        sl_dist = float(sl_atr) * atr_t
        valid[t] = True

        resolved = False
        for k in range(1, max_hold + 1):
            tk = t + k
            if use_ohlc_intrabar:
                if sign_s > 0.0:
                    fav = high[tk] - p0
                    adv = p0 - low[tk]
                else:
                    fav = p0 - low[tk]
                    adv = high[tk] - p0
            else:
                mv = sign_s * (close[tk] - p0)
                fav = mv
                adv = -mv

            # Conservative stop-first tie-breaker if both barriers touch same bar
            if adv >= sl_dist:
                y[t] = 0
                exit_bar[t] = tk
                ret_r[t] = -1.0
                ret_pct[t] = -sl_dist / p0
                outcome_code[t] = 0
                resolved = True
                break
            if fav >= tp_dist:
                y[t] = 1
                exit_bar[t] = tk
                ret_r[t] = r_win
                ret_pct[t] = tp_dist / p0
                outcome_code[t] = 1
                resolved = True
                break

        if not resolved:
            tk = t + max_hold
            raw_move = sign_s * (close[tk] - p0)
            y[t] = 0
            exit_bar[t] = tk
            ret_r[t] = raw_move / sl_dist
            ret_pct[t] = raw_move / p0
            outcome_code[t] = 2

    return {
        "y": y,
        "valid": valid,
        "exit_bar": exit_bar,
        "ret_r": ret_r,
        "ret_pct": ret_pct,
        "outcome_code": outcome_code,
    }


def _compute_uniqueness_weights(event_indices: np.ndarray, exit_bars: np.ndarray, n_rows: int) -> np.ndarray:
    """López de Prado average label uniqueness weights, computed strictly inside train."""
    m = len(event_indices)
    if m == 0:
        return np.ones(0, dtype=np.float64)
    concurrency = np.zeros(n_rows, dtype=np.float64)
    for t, ex in zip(event_indices, exit_bars):
        lo = int(t)
        hi = min(int(ex), n_rows - 1)
        concurrency[lo : hi + 1] += 1.0
    weights = np.ones(m, dtype=np.float64)
    for i, (t, ex) in enumerate(zip(event_indices, exit_bars)):
        lo = int(t)
        hi = min(int(ex), n_rows - 1)
        seg = concurrency[lo : hi + 1]
        weights[i] = float(np.mean(1.0 / np.maximum(seg, 1.0)))
    mean_w = float(np.mean(weights))
    if mean_w > 1e-12:
        weights /= mean_w
    return weights


def _select_rsi2_threshold_train_only(
    feat_df: pd.DataFrame,
    labels: dict[str, np.ndarray],
    train_idx: np.ndarray,
) -> float:
    """Select RSI(2) oversold threshold strictly on train_idx maximizing mean R (min N=35)."""
    gt_sma = feat_df["close_gt_sma200"].to_numpy(dtype=np.float64) > 0.5
    rsi2 = feat_df["rsi_2"].to_numpy(dtype=np.float64)
    valid = labels["valid"]
    ret_r = labels["ret_r"]

    best_thr = 20.0
    best_score = -1e9
    for thr in RSI2_CANDIDATES:
        mask = gt_sma[train_idx] & (rsi2[train_idx] < thr) & valid[train_idx]
        n_ev = int(np.sum(mask))
        if n_ev < 35:
            continue
        r_vals = ret_r[train_idx][mask]
        score = float(np.mean(r_vals))
        # Tiny tie-break favoring canonical RSI(2) < 20
        score_adj = score - 0.001 * abs(thr - 20.0)
        if score_adj > best_score:
            best_score = score_adj
            best_thr = float(thr)
    return best_thr


# =============================================================================
# 5. Evaluation Helpers (Full Purged + Strictly Non-Overlapping Cooldown)
# =============================================================================

def _non_overlapping_positions(
    event_bars: np.ndarray,
    exit_bars: np.ndarray,
    accepted_mask: np.ndarray,
) -> np.ndarray:
    """Return positional indices of accepted trades obeying strict exit-bar cooldown."""
    keep: list[int] = []
    last_exit = -1
    for pos in np.where(accepted_mask)[0]:
        t = int(event_bars[pos])
        if t > last_exit:
            keep.append(int(pos))
            last_exit = int(exit_bars[pos])
    return np.asarray(keep, dtype=int)


def _summarize_trade_subset(
    pos_idx: np.ndarray,
    y_true: np.ndarray,
    ret_r: np.ndarray,
    ret_pct: np.ndarray,
    outcome_code: np.ndarray,
    event_bars: np.ndarray,
    exit_bars: np.ndarray,
    base_hit_rate: float,
    breakeven_hit_rate: float,
    side_arr: np.ndarray | None = None,
) -> dict[str, Any]:
    n = int(len(pos_idx))
    if n == 0:
        return {
            "N_Trades": 0,
            "Upper_Hits": 0,
            "HitRate_pct": 0.0,
            "Realized_WinRate_pct": 0.0,
            "Stop_Rate_pct": 0.0,
            "Timeout_Rate_pct": 0.0,
            "Avg_Hold_Bars": 0.0,
            "Profit_Factor_R": 0.0,
            "Profit_Factor_Pct": 0.0,
            "Zero_Loss_Flag": False,
            "Expected_R": 0.0,
            "Total_R": 0.0,
            "Expected_Ret_pct": 0.0,
            "Expected_Ret_Net_10bps_pct": 0.0,
            "Cum_Ret_Net_10bps_sum_pct": 0.0,
            "HitRate_Edge_vs_Base_pp": 0.0,
            "HitRate_Edge_vs_Breakeven_pp": 0.0,
            "Binom_p_vs_50": 1.0,
            "Binom_p_vs_base": 1.0,
            "Binom_p_vs_breakeven": 1.0,
        }

    ys = y_true[pos_idx]
    rs = ret_r[pos_idx]
    ps = ret_pct[pos_idx]
    oc = outcome_code[pos_idx]
    holds = np.maximum(exit_bars[pos_idx] - event_bars[pos_idx], 1)

    hits = int(np.sum(ys == 1))
    hit_rate = 100.0 * hits / n
    realized_wr = 100.0 * float(np.mean(rs > 0.0))
    stop_rate = 100.0 * float(np.mean(oc == 0))
    timeout_rate = 100.0 * float(np.mean(oc == 2))
    pf_r, zero_loss = _profit_factor(rs)
    pf_p, _ = _profit_factor(ps)
    exp_r = float(np.mean(rs))
    tot_r = float(np.sum(rs))
    exp_ret_pct = 100.0 * float(np.mean(ps))
    net_ret_pct = (ps - ROUND_TRIP_COST_FRAC) * 100.0

    out: dict[str, Any] = {
        "N_Trades": n,
        "Upper_Hits": hits,
        "HitRate_pct": round(hit_rate, 2),
        "Realized_WinRate_pct": round(realized_wr, 2),
        "Stop_Rate_pct": round(stop_rate, 2),
        "Timeout_Rate_pct": round(timeout_rate, 2),
        "Avg_Hold_Bars": round(float(np.mean(holds)), 2),
        "Profit_Factor_R": round(pf_r, 3),
        "Profit_Factor_Pct": round(pf_p, 3),
        "Zero_Loss_Flag": bool(zero_loss),
        "Expected_R": round(exp_r, 4),
        "Total_R": round(tot_r, 2),
        "Expected_Ret_pct": round(exp_ret_pct, 4),
        "Expected_Ret_Net_10bps_pct": round(float(np.mean(net_ret_pct)), 4),
        "Cum_Ret_Net_10bps_sum_pct": round(float(np.sum(net_ret_pct)), 2),
        "HitRate_Edge_vs_Base_pp": round(hit_rate - 100.0 * base_hit_rate, 2),
        "HitRate_Edge_vs_Breakeven_pp": round(hit_rate - 100.0 * breakeven_hit_rate, 2),
        "Binom_p_vs_50": _safe_float(_binom_p_greater(hits, n, 0.50), 6),
        "Binom_p_vs_base": _safe_float(_binom_p_greater(hits, n, base_hit_rate), 6),
        "Binom_p_vs_breakeven": _safe_float(_binom_p_greater(hits, n, breakeven_hit_rate), 6),
    }

    if side_arr is not None:
        sd = side_arr[pos_idx]
        n_long = int(np.sum(sd > 0.0))
        n_short = int(np.sum(sd < 0.0))
        out["N_Long"] = n_long
        out["N_Short"] = n_short
        out["Long_HitRate_pct"] = round(100.0 * float(np.mean(ys[sd > 0.0] == 1)), 2) if n_long > 0 else None
        out["Short_HitRate_pct"] = round(100.0 * float(np.mean(ys[sd < 0.0] == 1)), 2) if n_short > 0 else None

    return out


def _eval_classifier_on_all_signals(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, Any]:
    n = int(len(y_true))
    if n == 0:
        return {
            "N_Signals": 0,
            "Acc_pct": 0.0,
            "BalAcc_pct": 0.0,
            "ROC_AUC": None,
            "MCC": 0.0,
            "Actual_Upper_Rate_pct": 0.0,
            "Majority_Rate_pct": 0.0,
            "Binom_p_vs_50": 1.0,
            "Binom_p_vs_Majority": 1.0,
        }
    correct = int(np.sum(y_true == y_pred))
    pos_rate = float(np.mean(y_true))
    maj_rate = max(pos_rate, 1.0 - pos_rate)
    if len(np.unique(y_true)) == 2:
        bal = 100.0 * float(balanced_accuracy_score(y_true, y_pred))
        auc = _safe_float(float(roc_auc_score(y_true, y_prob)), 4)
        mcc = _safe_float(float(matthews_corrcoef(y_true, y_pred)), 4) or 0.0
    else:
        bal = 50.0
        auc = None
        mcc = 0.0
    return {
        "N_Signals": n,
        "Acc_pct": round(100.0 * correct / n, 2),
        "BalAcc_pct": round(bal, 2),
        "ROC_AUC": auc,
        "MCC": mcc,
        "Actual_Upper_Rate_pct": round(100.0 * pos_rate, 2),
        "Majority_Rate_pct": round(100.0 * maj_rate, 2),
        "Binom_p_vs_50": _safe_float(_binom_p_greater(correct, n, 0.50), 6),
        "Binom_p_vs_Majority": _safe_float(_binom_p_greater(correct, n, maj_rate), 6),
    }


def _calibrate_bal_threshold(y_val: np.ndarray, p_val: np.ndarray) -> float:
    if len(np.unique(y_val)) < 2:
        return 0.50
    best_t = 0.50
    best_score = -1.0
    for t in np.linspace(0.20, 0.80, 61):
        pred = (p_val >= t).astype(int)
        bal = float(balanced_accuracy_score(y_val, pred))
        score = bal - 0.004 * abs(t - 0.50)
        if score > best_score:
            best_score = score
            best_t = float(t)
    return round(best_t, 4)


def _select_blend_weight_val(y_val: np.ndarray, p_lr: np.ndarray, p_hgb: np.ndarray) -> float:
    if len(np.unique(y_val)) < 2:
        return 0.50
    best_w = 0.50
    best_auc = -1.0
    for w_lr in (0.0, 0.25, 0.50, 0.75, 1.0):
        blend = w_lr * p_lr + (1.0 - w_lr) * p_hgb
        auc = float(roc_auc_score(y_val, blend))
        score = auc - 0.001 * abs(w_lr - 0.50)
        if score > best_auc:
            best_auc = score
            best_w = w_lr
    return float(best_w)


# =============================================================================
# 6. Core Walk-Forward Meta-Labeling Experiment Runner
# =============================================================================

def _fit_fold_meta_models(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    w_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    X_te: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Fit RobustScaler, Logistic L2, HistGB, and val-weighted Soft Blend strictly on train/val."""
    base_rate = float(np.mean(y_tr)) if len(y_tr) > 0 else 0.5
    if len(y_tr) < 25 or len(np.unique(y_tr)) < 2:
        p_va_const = np.full(len(X_va), base_rate, dtype=np.float64)
        p_te_const = np.full(len(X_te), base_rate, dtype=np.float64)
        return p_va_const, p_va_const, p_va_const, p_te_const, p_te_const, p_te_const, 0.50

    scaler = RobustScaler()
    X_tr_s = np.clip(scaler.fit_transform(X_tr), -8.0, 8.0)
    X_va_s = np.clip(scaler.transform(X_va), -8.0, 8.0) if len(X_va) > 0 else np.empty((0, X_tr.shape[1]))
    X_te_s = np.clip(scaler.transform(X_te), -8.0, 8.0) if len(X_te) > 0 else np.empty((0, X_tr.shape[1]))

    lr = LogisticRegression(C=0.25, max_iter=1000, random_state=42)
    lr.fit(X_tr_s, y_tr, sample_weight=w_tr)
    p_lr_va = lr.predict_proba(X_va_s)[:, 1] if len(X_va_s) > 0 else np.empty(0)
    p_lr_te = lr.predict_proba(X_te_s)[:, 1] if len(X_te_s) > 0 else np.empty(0)

    msl = max(5, min(18, len(y_tr) // 9))
    hgb = HistGradientBoostingClassifier(
        max_depth=3,
        max_iter=70,
        learning_rate=0.05,
        min_samples_leaf=msl,
        l2_regularization=2.5,
        random_state=42,
    )
    hgb.fit(X_tr_s, y_tr, sample_weight=w_tr)
    p_hgb_va = hgb.predict_proba(X_va_s)[:, 1] if len(X_va_s) > 0 else np.empty(0)
    p_hgb_te = hgb.predict_proba(X_te_s)[:, 1] if len(X_te_s) > 0 else np.empty(0)

    w_lr = _select_blend_weight_val(y_va, p_lr_va, p_hgb_va) if len(y_va) > 0 else 0.50
    p_bl_va = w_lr * p_lr_va + (1.0 - w_lr) * p_hgb_va
    p_bl_te = w_lr * p_lr_te + (1.0 - w_lr) * p_hgb_te

    return p_lr_va, p_hgb_va, p_bl_va, p_lr_te, p_hgb_te, p_bl_te, w_lr


def run_single_experiment(
    df: pd.DataFrame,
    feat_df: pd.DataFrame,
    ticker: str,
    signal_name: str,
    barrier: dict[str, Any],
    feature_cols: list[str],
    use_ohlc_intrabar: bool,
) -> dict[str, Any]:
    n_rows = len(df)
    close = feat_df["ticker_close"].to_numpy(dtype=np.float64)
    atr = feat_df["atr_14"].to_numpy(dtype=np.float64)
    tp_atr = float(barrier["tp_atr"])
    sl_atr = float(barrier["sl_atr"])
    max_hold = int(barrier["max_hold"])
    breakeven_hr = sl_atr / (tp_atr + sl_atr)

    splits = make_purged_walkforward_splits(
        n_rows=n_rows,
        initial_train_val=INITIAL_TRAIN_VAL,
        test_step=TEST_STEP,
        horizon=max_hold,
        val_ratio=VAL_RATIO,
        max_folds=MAX_FOLDS,
    )

    # Precompute labels for non-adaptive signals once; secular_uptrend_pullback is strictly long (+1)
    if signal_name == "lwma_env_pullback":
        raw_sig = feat_df["lwma_env_pullback_sig"].to_numpy(dtype=np.float64)
        base_sides = np.where(raw_sig > 0.0, 1.0, np.where(raw_sig < 0.0, -1.0, 0.0))
        sig_strength = np.abs(raw_sig)
    elif signal_name == "sr_sbr_rbs_tl_reaction":
        raw_sig = feat_df["sr_sbr_rbs_tl_sig"].to_numpy(dtype=np.float64)
        base_sides = np.where(raw_sig > 0.0, 1.0, np.where(raw_sig < 0.0, -1.0, 0.0))
        sig_strength = np.clip(np.abs(raw_sig) / 3.0, 0.0, 1.0)
    elif signal_name == "secular_uptrend_pullback":
        base_sides = np.ones(n_rows, dtype=np.float64)
        sig_strength = np.clip((50.0 - feat_df["rsi_2"].to_numpy(dtype=np.float64)) / 50.0, 0.0, 1.0)
    else:
        raise ValueError(f"Unknown primary signal: {signal_name}")

    labels = compute_triple_barrier_labels(
        df=df,
        close=close,
        atr=atr,
        sides=base_sides,
        tp_atr=tp_atr,
        sl_atr=sl_atr,
        max_hold=max_hold,
        use_ohlc_intrabar=use_ohlc_intrabar,
    )

    X_base = feat_df[feature_cols].to_numpy(dtype=np.float64)
    X_full = np.column_stack([X_base, base_sides, sig_strength])

    gt_sma200 = feat_df["close_gt_sma200"].to_numpy(dtype=np.float64) > 0.5
    rsi2 = feat_df["rsi_2"].to_numpy(dtype=np.float64)

    # Pooled chronological OOS accumulators
    ev_bars_all: list[np.ndarray] = []
    ex_bars_all: list[np.ndarray] = []
    y_all: list[np.ndarray] = []
    r_all: list[np.ndarray] = []
    pct_all: list[np.ndarray] = []
    oc_all: list[np.ndarray] = []
    side_all: list[np.ndarray] = []
    fold_all: list[np.ndarray] = []

    model_keys = ("logistic_l2", "hist_gb", "soft_blend")
    prob_oos: dict[str, list[np.ndarray]] = {k: [] for k in model_keys}
    pred_bal_oos: dict[str, list[np.ndarray]] = {k: [] for k in model_keys}
    gate_oos: dict[str, dict[int, list[np.ndarray]]] = {
        k: {c: [] for c in COVERAGE_LEVELS} for k in model_keys
    }
    fold_meta_log: list[dict[str, Any]] = []

    for sp in splits:
        fold_id = int(sp["fold"])
        tr_idx = sp["train_idx"]
        va_idx = sp["val_idx"]
        te_idx = sp["test_idx"]

        # Hard runtime purge audit
        assert int(tr_idx.max()) + max_hold <= int(va_idx.min())
        assert int(va_idx.max()) + max_hold <= int(te_idx.min())
        assert int(te_idx.max()) + max_hold < n_rows

        rsi2_thr = None
        if signal_name == "secular_uptrend_pullback":
            rsi2_thr = _select_rsi2_threshold_train_only(feat_df, labels, tr_idx)
            active_mask = gt_sma200 & (rsi2 < rsi2_thr) & labels["valid"]
        else:
            active_mask = (base_sides != 0.0) & labels["valid"]

        tr_ev = tr_idx[active_mask[tr_idx]]
        va_ev = va_idx[active_mask[va_idx]]
        te_ev = te_idx[active_mask[te_idx]]

        if len(te_ev) == 0:
            continue

        w_tr = _compute_uniqueness_weights(tr_ev, labels["exit_bar"][tr_ev], n_rows)

        p_lr_va, p_hgb_va, p_bl_va, p_lr_te, p_hgb_te, p_bl_te, w_lr = _fit_fold_meta_models(
            X_tr=X_full[tr_ev],
            y_tr=labels["y"][tr_ev],
            w_tr=w_tr,
            X_va=X_full[va_ev],
            y_va=labels["y"][va_ev],
            X_te=X_full[te_ev],
        )

        va_map = {"logistic_l2": p_lr_va, "hist_gb": p_hgb_va, "soft_blend": p_bl_va}
        te_map = {"logistic_l2": p_lr_te, "hist_gb": p_hgb_te, "soft_blend": p_bl_te}

        ev_bars_all.append(te_ev)
        ex_bars_all.append(labels["exit_bar"][te_ev])
        y_all.append(labels["y"][te_ev])
        r_all.append(labels["ret_r"][te_ev])
        pct_all.append(labels["ret_pct"][te_ev])
        oc_all.append(labels["outcome_code"][te_ev])
        side_all.append(base_sides[te_ev])
        fold_all.append(np.full(len(te_ev), fold_id, dtype=int))

        for mk in model_keys:
            pv = va_map[mk]
            pt = te_map[mk]
            prob_oos[mk].append(pt)
            thr_bal = _calibrate_bal_threshold(labels["y"][va_ev], pv) if len(va_ev) >= 10 else 0.50
            pred_bal_oos[mk].append((pt >= thr_bal).astype(int))
            for cov in COVERAGE_LEVELS:
                if cov == 100:
                    gate_oos[mk][cov].append(np.ones(len(te_ev), dtype=bool))
                else:
                    if len(pv) >= 8:
                        cutoff = float(np.quantile(pv, 1.0 - (float(cov) / 100.0)))
                    else:
                        cutoff = 0.50
                    gate_oos[mk][cov].append(pt >= cutoff)

        fold_meta_log.append(
            {
                "fold": fold_id,
                "train_events": int(len(tr_ev)),
                "val_events": int(len(va_ev)),
                "test_events": int(len(te_ev)),
                "test_start_date": str(df["Date"].iloc[int(te_idx[0])]),
                "test_end_date": str(df["Date"].iloc[int(te_idx[-1])]),
                "rsi2_thr_train_only": rsi2_thr,
                "blend_w_lr_val_only": round(w_lr, 2),
                "base_test_hit_rate_pct": round(100.0 * float(np.mean(labels["y"][te_ev])), 2),
            }
        )

    if not y_all:
        return {"ticker": ticker, "signal": signal_name, "barrier": barrier["id"], "status": "no_events"}

    ev_bars = np.concatenate(ev_bars_all)
    ex_bars = np.concatenate(ex_bars_all)
    y_oos = np.concatenate(y_all)
    r_oos = np.concatenate(r_all)
    pct_oos = np.concatenate(pct_all)
    oc_oos = np.concatenate(oc_all)
    side_oos = np.concatenate(side_all)
    fold_oos = np.concatenate(fold_all)

    # Sort strictly chronologically (already chronological, enforce explicitly)
    order = np.argsort(ev_bars, kind="mergesort")
    ev_bars = ev_bars[order]
    ex_bars = ex_bars[order]
    y_oos = y_oos[order]
    r_oos = r_oos[order]
    pct_oos = pct_oos[order]
    oc_oos = oc_oos[order]
    side_oos = side_oos[order]
    fold_oos = fold_oos[order]

    base_hr = float(np.mean(y_oos))
    all_pos = np.arange(len(y_oos), dtype=int)
    no_ov_base_pos = _non_overlapping_positions(ev_bars, ex_bars, np.ones(len(y_oos), dtype=bool))
    base_no_ov_hr = float(np.mean(y_oos[no_ov_base_pos])) if len(no_ov_base_pos) > 0 else base_hr

    primary_baseline = {
        "all_signals": _summarize_trade_subset(
            all_pos, y_oos, r_oos, pct_oos, oc_oos, ev_bars, ex_bars, base_hr, breakeven_hr, side_oos
        ),
        "non_overlapping": _summarize_trade_subset(
            no_ov_base_pos, y_oos, r_oos, pct_oos, oc_oos, ev_bars, ex_bars, base_no_ov_hr, breakeven_hr, side_oos
        ),
    }

    models_out: dict[str, Any] = {}
    for mk in model_keys:
        p_te = np.concatenate(prob_oos[mk])[order]
        pred_bal = np.concatenate(pred_bal_oos[mk])[order]
        clf_metrics = _eval_classifier_on_all_signals(y_oos, p_te, pred_bal)

        coverage_results: dict[str, Any] = {}
        for cov in COVERAGE_LEVELS:
            mask = np.concatenate(gate_oos[mk][cov])[order]
            pos_all = np.where(mask)[0]
            pos_no_ov = _non_overlapping_positions(ev_bars, ex_bars, mask)

            # Balanced Accuracy of this exact gate on the full primary OOS signal set
            bal_acc_gate = (
                round(100.0 * float(balanced_accuracy_score(y_oos, mask.astype(int))), 2)
                if len(np.unique(y_oos)) == 2
                else 50.0
            )
            realized_cov_pct = round(100.0 * float(np.mean(mask)), 2)

            # Per-fold breakdown for accepted trades (all and non-overlapping)
            per_fold = []
            for fid in sorted(np.unique(fold_oos)):
                f_mask = mask & (fold_oos == fid)
                fn = int(np.sum(f_mask))
                if fn == 0:
                    per_fold.append({"fold": int(fid), "N": 0, "HitRate_pct": None, "Expected_R": None})
                else:
                    per_fold.append(
                        {
                            "fold": int(fid),
                            "N": fn,
                            "HitRate_pct": round(100.0 * float(np.mean(y_oos[f_mask])), 2),
                            "Expected_R": round(float(np.mean(r_oos[f_mask])), 4),
                        }
                    )

            coverage_results[str(cov)] = {
                "target_coverage_pct": int(cov),
                "realized_coverage_pct": realized_cov_pct,
                "Gate_BalAcc_pct": bal_acc_gate,
                "all_signals": _summarize_trade_subset(
                    pos_all, y_oos, r_oos, pct_oos, oc_oos, ev_bars, ex_bars, base_hr, breakeven_hr, side_oos
                ),
                "non_overlapping": _summarize_trade_subset(
                    pos_no_ov, y_oos, r_oos, pct_oos, oc_oos, ev_bars, ex_bars, base_no_ov_hr, breakeven_hr, side_oos
                ),
                "per_fold": per_fold,
            }

        models_out[mk] = {
            "meta_classifier_all_signals": clf_metrics,
            "selective_gating": coverage_results,
        }

    return {
        "ticker": ticker,
        "data_mode": "ohlcv_intrabar" if use_ohlc_intrabar else "close_only",
        "atr_definition": "ohlc_atr14" if use_ohlc_intrabar else "close_to_close_tr14",
        "signal": signal_name,
        "barrier": {
            "id": barrier["id"],
            "label": barrier["label"],
            "tp_atr": tp_atr,
            "sl_atr": sl_atr,
            "max_hold": max_hold,
            "payoff_ratio_tp_sl": round(tp_atr / sl_atr, 4),
            "breakeven_hit_rate_pct": round(100.0 * breakeven_hr, 2),
        },
        "n_folds_evaluated": int(len(fold_meta_log)),
        "fold_meta": fold_meta_log,
        "primary_baseline": primary_baseline,
        "models": models_out,
    }


# =============================================================================
# 7. Runtime Prefix-Invariance Audit (Zero Future Look-Ahead Proof)
# =============================================================================

def verify_prefix_invariance(df: pd.DataFrame, t_cut: int = 1800) -> dict[str, Any]:
    """Mutate future rows (> t_cut) and assert max_abs_diff == 0.0 on rows <= t_cut."""
    results: dict[str, Any] = {}
    df_mut = df.copy()
    price_cols = ["Open", "High", "Low", "Close", "SPY_Close", "QQQ_Close", "VIX_Close", "TNX_Close"]
    for col in price_cols:
        df_mut.loc[t_cut + 1 :, col] = df_mut.loc[t_cut + 1 :, col].astype(float) * 2.0
    df_mut.loc[t_cut + 1 :, "Volume"] = df_mut.loc[t_cut + 1 :, "Volume"].astype(float) * 1.5

    for tkr in ("AAPL", "SPY"):
        f_orig = build_causal_barrier_features(df, ticker=tkr)
        f_mut = build_causal_barrier_features(df_mut, ticker=tkr)
        diff = np.abs(
            f_orig.iloc[: t_cut + 1].to_numpy(dtype=np.float64)
            - f_mut.iloc[: t_cut + 1].to_numpy(dtype=np.float64)
        )
        max_diff = float(np.max(diff))
        assert max_diff == 0.0, f"Look-ahead leak detected for {tkr}: max_abs_diff={max_diff}"
        results[tkr] = {"t_cut": int(t_cut), "n_cols": int(f_orig.shape[1]), "max_abs_diff": max_diff}

    return results


# =============================================================================
# 8. Main Pipeline & Honest 70%+ Registry
# =============================================================================

def _extract_achieved_70_plus(experiments: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """
    Collect EVERY configuration hitting >= 70.0% upper-barrier hit rate (N >= 25),
    explicitly flagging payoff honesty (PF >= 1.2, Expected_R > 0, net 10bps > 0,
    p_vs_base < 0.05, p_vs_breakeven < 0.05, Balanced Accuracy).
    """
    all_70: list[dict[str, Any]] = []
    genuine_70: list[dict[str, Any]] = []

    for exp in experiments:
        if exp.get("status") == "no_events":
            continue
        b = exp["barrier"]
        # Also audit unfiltered primary baseline so honest base-rate wins are visible
        for eval_mode in ("all_signals", "non_overlapping"):
            base_st = exp["primary_baseline"][eval_mode]
            if base_st["N_Trades"] >= 25 and base_st["HitRate_pct"] >= 70.0:
                rec = {
                    "ticker": exp["ticker"],
                    "data_mode": exp["data_mode"],
                    "signal": exp["signal"],
                    "barrier_id": b["id"],
                    "barrier_label": b["label"],
                    "breakeven_hit_rate_pct": b["breakeven_hit_rate_pct"],
                    "model": "primary_unfiltered",
                    "coverage_pct": 100,
                    "realized_coverage_pct": 100.0,
                    "eval_mode": eval_mode,
                    "N_Trades": base_st["N_Trades"],
                    "HitRate_pct": base_st["HitRate_pct"],
                    "Realized_WinRate_pct": base_st["Realized_WinRate_pct"],
                    "Gate_BalAcc_pct": 50.0,
                    "Base_HitRate_pct": base_st["HitRate_pct"],
                    "Profit_Factor_R": base_st["Profit_Factor_R"],
                    "Expected_R": base_st["Expected_R"],
                    "Expected_Ret_Net_10bps_pct": base_st["Expected_Ret_Net_10bps_pct"],
                    "Binom_p_vs_50": base_st["Binom_p_vs_50"],
                    "Binom_p_vs_base": base_st["Binom_p_vs_base"],
                    "Binom_p_vs_breakeven": base_st["Binom_p_vs_breakeven"],
                    "pf_ge_1_2": bool(base_st["Profit_Factor_R"] >= 1.2),
                    "positive_expected_r": bool(base_st["Expected_R"] > 0.0),
                    "positive_net_10bps": bool(base_st["Expected_Ret_Net_10bps_pct"] > 0.0),
                    "p_vs_base_lt_0_05": False,
                    "p_vs_breakeven_lt_0_05": bool((base_st["Binom_p_vs_breakeven"] or 1.0) < 0.05),
                    "genuine_meta_edge_70_plus": False,
                    "honesty_note": "unfiltered_primary_baseline",
                }
                all_70.append(rec)

        for mk, mdata in exp["models"].items():
            clf_auc = mdata["meta_classifier_all_signals"]["ROC_AUC"]
            for cov_str, cdata in mdata["selective_gating"].items():
                cov = int(cov_str)
                if cov == 100:
                    continue
                for eval_mode in ("all_signals", "non_overlapping"):
                    st = cdata[eval_mode]
                    min_n = 25 if eval_mode == "non_overlapping" else 30
                    if st["N_Trades"] < min_n or st["HitRate_pct"] < 70.0:
                        continue
                    base_st = exp["primary_baseline"][eval_mode]
                    pf_ok = bool(st["Profit_Factor_R"] >= 1.2)
                    exp_r_ok = bool(st["Expected_R"] > 0.0)
                    net_ok = bool(st["Expected_Ret_Net_10bps_pct"] > 0.0)
                    p_base_ok = bool((st["Binom_p_vs_base"] or 1.0) < 0.05)
                    p_be_ok = bool((st["Binom_p_vs_breakeven"] or 1.0) < 0.05)
                    genuine = bool(pf_ok and exp_r_ok and p_base_ok and p_be_ok)

                    if not pf_ok or not exp_r_ok:
                        note = "raw_hit_rate_masking_weak_payoff_or_timeout_drag"
                    elif not p_base_ok:
                        note = "hit_rate_not_significantly_above_primary_base_rate"
                    elif not p_be_ok:
                        note = "not_significantly_above_asymmetric_breakeven"
                    else:
                        note = "verified_genuine_edge_above_base_and_breakeven"

                    rec = {
                        "ticker": exp["ticker"],
                        "data_mode": exp["data_mode"],
                        "signal": exp["signal"],
                        "barrier_id": b["id"],
                        "barrier_label": b["label"],
                        "breakeven_hit_rate_pct": b["breakeven_hit_rate_pct"],
                        "model": mk,
                        "meta_roc_auc_all": clf_auc,
                        "coverage_pct": cov,
                        "realized_coverage_pct": cdata["realized_coverage_pct"],
                        "eval_mode": eval_mode,
                        "N_Trades": st["N_Trades"],
                        "HitRate_pct": st["HitRate_pct"],
                        "Realized_WinRate_pct": st["Realized_WinRate_pct"],
                        "Gate_BalAcc_pct": cdata["Gate_BalAcc_pct"],
                        "Base_HitRate_pct": base_st["HitRate_pct"],
                        "Profit_Factor_R": st["Profit_Factor_R"],
                        "Expected_R": st["Expected_R"],
                        "Expected_Ret_Net_10bps_pct": st["Expected_Ret_Net_10bps_pct"],
                        "Binom_p_vs_50": st["Binom_p_vs_50"],
                        "Binom_p_vs_base": st["Binom_p_vs_base"],
                        "Binom_p_vs_breakeven": st["Binom_p_vs_breakeven"],
                        "pf_ge_1_2": pf_ok,
                        "positive_expected_r": exp_r_ok,
                        "positive_net_10bps": net_ok,
                        "p_vs_base_lt_0_05": p_base_ok,
                        "p_vs_breakeven_lt_0_05": p_be_ok,
                        "genuine_meta_edge_70_plus": genuine,
                        "honesty_note": note,
                    }
                    all_70.append(rec)
                    if genuine:
                        genuine_70.append(rec)

    all_70.sort(key=lambda r: (r["genuine_meta_edge_70_plus"], r["pf_ge_1_2"], r["Expected_R"], r["HitRate_pct"]), reverse=True)
    genuine_70.sort(key=lambda r: (r["eval_mode"] == "non_overlapping", r["Expected_R"], r["Profit_Factor_R"], r["HitRate_pct"]), reverse=True)
    return all_70, genuine_70


def main() -> None:
    t0 = time.perf_counter()
    df = pd.read_csv(DAILY_CSV)
    assert len(df) == 2927, f"Unexpected AAPL_ohlcv_extended.csv row count: {len(df)}"

    print(f"[triple-barrier] Loaded {DAILY_CSV.name}: shape={df.shape}, {df['Date'].iloc[0]} -> {df['Date'].iloc[-1]}")
    prefix_audit = verify_prefix_invariance(df, t_cut=1800)
    print(f"[triple-barrier] Prefix invariance verified: {prefix_audit}")

    # Build causal features once per ticker
    features_by_ticker: dict[str, pd.DataFrame] = {}
    cols_by_ticker: dict[str, list[str]] = {}
    for tkr in TICKERS:
        fdf = build_causal_barrier_features(df, ticker=tkr)
        features_by_ticker[tkr] = fdf
        if tkr == "AAPL":
            cols_by_ticker[tkr] = BASE_META_FEATURE_COLS + OHLC_EXTRA_META_COLS
        else:
            cols_by_ticker[tkr] = list(BASE_META_FEATURE_COLS)
        print(
            f"[triple-barrier] {tkr} features built ({fdf.shape[1]} cols): "
            f"lwma_env={int((fdf['lwma_env_pullback_sig']!=0).sum())}, "
            f"sr_vote={int((fdf['sr_sbr_rbs_tl_sig']!=0).sum())}, "
            f"gt_sma200_rsi2lt20={int(((fdf['close_gt_sma200']>0.5)&(fdf['rsi_2']<20)).sum())}"
        )

    experiments: list[dict[str, Any]] = []
    for tkr in TICKERS:
        use_ohlc = tkr == "AAPL"
        fdf = features_by_ticker[tkr]
        fcols = cols_by_ticker[tkr]
        for sig_name in PRIMARY_SIGNALS:
            for barrier in BARRIER_CONFIGS:
                res = run_single_experiment(
                    df=df,
                    feat_df=fdf,
                    ticker=tkr,
                    signal_name=sig_name,
                    barrier=barrier,
                    feature_cols=fcols,
                    use_ohlc_intrabar=use_ohlc,
                )
                experiments.append(res)
                if res.get("status") != "no_events":
                    bl = res["models"]["soft_blend"]
                    c50 = bl["selective_gating"]["50"]["non_overlapping"]
                    base_no = res["primary_baseline"]["non_overlapping"]
                    auc = bl["meta_classifier_all_signals"]["ROC_AUC"]
                    print(
                        f"  {tkr:4s} | {sig_name:24s} | {barrier['id']:17s} | "
                        f"AUC={str(auc):>6s} | BaseHR={base_no['HitRate_pct']:5.1f}% (PF={base_no['Profit_Factor_R']:5.2f}, E[R]={base_no['Expected_R']:+.3f}) | "
                        f"Blend@50 no-ov N={c50['N_Trades']:3d} HR={c50['HitRate_pct']:5.1f}% PF={c50['Profit_Factor_R']:5.2f} E[R]={c50['Expected_R']:+.3f}"
                    )

    achieved_70_all, achieved_70_genuine = _extract_achieved_70_plus(experiments)

    # Best symmetric & swing non-overlapping highlights for fast executive reading
    best_sym_swing: list[dict[str, Any]] = []
    for exp in experiments:
        if exp.get("status") == "no_events" or exp["barrier"]["id"] not in ("sym_1.5_1.5_h10", "swing_2.0_1.5_h15"):
            continue
        for mk, mdata in exp["models"].items():
            auc = mdata["meta_classifier_all_signals"]["ROC_AUC"]
            for cov_str in ("70", "50", "35"):
                st = mdata["selective_gating"][cov_str]["non_overlapping"]
                base_st = exp["primary_baseline"]["non_overlapping"]
                if st["N_Trades"] >= 25:
                    best_sym_swing.append(
                        {
                            "ticker": exp["ticker"],
                            "data_mode": exp["data_mode"],
                            "signal": exp["signal"],
                            "barrier_id": exp["barrier"]["id"],
                            "model": mk,
                            "coverage_pct": int(cov_str),
                            "N_Trades": st["N_Trades"],
                            "HitRate_pct": st["HitRate_pct"],
                            "Realized_WinRate_pct": st["Realized_WinRate_pct"],
                            "Gate_BalAcc_pct": mdata["selective_gating"][cov_str]["Gate_BalAcc_pct"],
                            "Base_HitRate_pct": base_st["HitRate_pct"],
                            "Profit_Factor_R": st["Profit_Factor_R"],
                            "Expected_R": st["Expected_R"],
                            "Expected_Ret_Net_10bps_pct": st["Expected_Ret_Net_10bps_pct"],
                            "meta_roc_auc_all": auc,
                            "Binom_p_vs_50": st["Binom_p_vs_50"],
                            "Binom_p_vs_base": st["Binom_p_vs_base"],
                        }
                    )
    best_sym_swing.sort(key=lambda r: (r["Expected_R"], r["Profit_Factor_R"], r["HitRate_pct"]), reverse=True)

    # Best asymmetric risk-reward highlights (evaluated strictly by Expected_R & PF!)
    best_asym_pf: list[dict[str, Any]] = []
    for exp in experiments:
        if exp.get("status") == "no_events" or exp["barrier"]["id"] not in ("asym_1.5_2.0_h10", "asym_1.0_2.0_h10"):
            continue
        for mk, mdata in exp["models"].items():
            auc = mdata["meta_classifier_all_signals"]["ROC_AUC"]
            for cov_str in ("70", "50", "35"):
                st = mdata["selective_gating"][cov_str]["non_overlapping"]
                base_st = exp["primary_baseline"]["non_overlapping"]
                if st["N_Trades"] >= 25:
                    best_asym_pf.append(
                        {
                            "ticker": exp["ticker"],
                            "data_mode": exp["data_mode"],
                            "signal": exp["signal"],
                            "barrier_id": exp["barrier"]["id"],
                            "breakeven_hit_rate_pct": exp["barrier"]["breakeven_hit_rate_pct"],
                            "model": mk,
                            "coverage_pct": int(cov_str),
                            "N_Trades": st["N_Trades"],
                            "HitRate_pct": st["HitRate_pct"],
                            "Gate_BalAcc_pct": mdata["selective_gating"][cov_str]["Gate_BalAcc_pct"],
                            "Base_HitRate_pct": base_st["HitRate_pct"],
                            "Profit_Factor_R": st["Profit_Factor_R"],
                            "Expected_R": st["Expected_R"],
                            "Expected_Ret_Net_10bps_pct": st["Expected_Ret_Net_10bps_pct"],
                            "meta_roc_auc_all": auc,
                            "Binom_p_vs_base": st["Binom_p_vs_base"],
                            "Binom_p_vs_breakeven": st["Binom_p_vs_breakeven"],
                        }
                    )
    best_asym_pf.sort(key=lambda r: (r["Expected_R"], r["Profit_Factor_R"], r["HitRate_pct"]), reverse=True)

    # Best meta-classifier ROC-AUC across all 36 experiments (model discrimination power)
    best_meta_auc: list[dict[str, Any]] = []
    for exp in experiments:
        if exp.get("status") == "no_events":
            continue
        for mk, mdata in exp["models"].items():
            cm = mdata["meta_classifier_all_signals"]
            if cm["ROC_AUC"] is not None:
                best_meta_auc.append(
                    {
                        "ticker": exp["ticker"],
                        "data_mode": exp["data_mode"],
                        "signal": exp["signal"],
                        "barrier_id": exp["barrier"]["id"],
                        "model": mk,
                        "N_Signals": cm["N_Signals"],
                        "ROC_AUC": cm["ROC_AUC"],
                        "BalAcc_pct": cm["BalAcc_pct"],
                        "Acc_pct": cm["Acc_pct"],
                        "Actual_Upper_Rate_pct": cm["Actual_Upper_Rate_pct"],
                        "Binom_p_vs_Majority": cm["Binom_p_vs_Majority"],
                    }
                )
    best_meta_auc.sort(key=lambda r: r["ROC_AUC"], reverse=True)

    elapsed = round(time.perf_counter() - t0, 2)
    payload: dict[str, Any] = {
        "study": "triple_barrier_meta_labeling",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": elapsed,
        "dataset": {
            "path": "raw_data/prices/AAPL_ohlcv_extended.csv",
            "n_rows": int(len(df)),
            "date_start": str(df["Date"].iloc[0]),
            "date_end": str(df["Date"].iloc[-1]),
            "tickers": list(TICKERS),
            "aapl_data_mode": "ohlcv_intrabar",
            "spy_qqq_data_mode": "close_only",
            "spy_qqq_note": (
                "AAPL_ohlcv_extended.csv provides full OHLCV for AAPL and close-only series "
                "for SPY_Close and QQQ_Close. SPY/QQQ use close-to-close TR/ATR(14) and close-checked "
                "barriers with zero fabricated intraday High/Low bars."
            ),
        },
        "protocol": {
            "walkforward": "purged_expanding_chronological",
            "initial_train_val": INITIAL_TRAIN_VAL,
            "test_step": TEST_STEP,
            "val_ratio": VAL_RATIO,
            "max_folds": MAX_FOLDS,
            "purge_rule": "max(train_idx) + max_hold <= min(val_idx) and max(val_idx) + max_hold <= min(test_idx)",
            "sample_weights": "lopez_de_prado_average_label_uniqueness_train_only",
            "barrier_fill_model": "conservative_stop_first_exact_barrier_plus_close_timeout",
            "timeout_label": 0,
            "round_trip_cost_bps": 10.0,
            "coverage_targets_pct": list(COVERAGE_LEVELS),
            "rsi2_candidates_train_only": list(RSI2_CANDIDATES),
        },
        "prefix_invariance_audit": prefix_audit,
        "summary": {
            "n_experiments_run": int(len(experiments)),
            "n_achieved_70_plus_raw": int(len(achieved_70_all)),
            "n_achieved_70_plus_genuine_meta_edge": int(len(achieved_70_genuine)),
            "top_meta_classifier_auc": best_meta_auc[:10],
            "top_sym_and_swing_non_overlapping": best_sym_swing[:10],
            "top_asymmetric_by_expected_r_non_overlapping": best_asym_pf[:10],
        },
        "achieved_70_plus": achieved_70_all,
        "achieved_70_plus_genuine_meta_edge": achieved_70_genuine,
        "experiments": experiments,
    }

    clean_payload = _sanitize_json(payload)
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with OUT_JSON.open("w", encoding="utf-8") as f:
        json.dump(clean_payload, f, indent=2, allow_nan=False)

    print(
        f"[triple-barrier] Done in {elapsed:.1f}s -> {OUT_JSON} | "
        f"raw>=70%={len(achieved_70_all)} | genuine>=70%(PF>=1.2, E[R]>0, p_base<0.05, p_be<0.05)={len(achieved_70_genuine)}"
    )
    if best_meta_auc:
        print("[triple-barrier] Top 5 Meta ROC-AUC:")
        for row in best_meta_auc[:5]:
            print(f"   {row}")
    if best_sym_swing:
        print("[triple-barrier] Top 5 Symmetric/Swing Non-Overlapping by Expected R:")
        for row in best_sym_swing[:5]:
            print(f"   {row}")
    if achieved_70_genuine:
        print("[triple-barrier] Genuine >=70% Meta-Edge Entries:")
        for row in achieved_70_genuine[:10]:
            print(f"   {row}")


if __name__ == "__main__":
    main()
