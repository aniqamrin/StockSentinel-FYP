"""
StockSentinel FYP — Strictly Causal SR / SBR / RBS / Trendline & H4 Engulfing Study
-----------------------------------------------------------------------------------
Self-contained, zero-lookahead empirical pattern study evaluating TradingView-style
price-action structures on AAPL across BOTH:
  - Daily bars (2015-2026, T+1 forward return)
  - Intraday 1H & synthetic rolling 4-bar H4 bars (2024-2026):
      * Next 1H forward return (strictly same-day transitions; excludes overnight gaps)
      * Next H4 forward return (strictly non-overlapping step=4 4-bar windows)

Patterns tested across parameter grid pivot_k in (2, 3, 5) and zone tolerances:
  - Pure Support Bounce (unflipped pivot-low support only)
  - Pure Resistance Rejection (unflipped pivot-high resistance only)
  - RBS (Resistance-Becomes-Support) Flip Bounce
  - SBR (Support-Becomes-Resistance) Flip Rejection
  - Rising / Falling Pivot Trendline Touch
  - Stock-Gap-Aware Engulfing (Daily, 1H, and synthetic H4)
  - High-Confluence Combos (Engulfing + direction-aligned SR / SBR / RBS / Trendline)

Strict Causality Guarantee:
  Every structural zone, flip, trendline, and candle pattern at bar `t` uses ONLY OHLCV
  bars `<= t`. A pivot at `p = t - k` is confirmed ONLY at bar `t` using `[t-2k .. t]`
  and is NEVER used to evaluate bar `t` itself (only bars `>= t + 1`). A runtime
  prefix-invariance check verifies bit-for-bit zero leakage before writing results.

Outputs:
  - StockSentinel_FYP/results/sr_pattern_study.json  (allow_nan=False)
  - StockSentinel_FYP/results/sr_pattern_study.png   (300 DPI 2-panel publication chart)
"""

from __future__ import annotations

import json
import math
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# Ensure headless matplotlib cache inside StockSentinel_FYP/.mpl_cache
ROOT = Path(__file__).resolve().parent.parent
MPL_CACHE = ROOT / ".mpl_cache"
MPL_CACHE.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MPL_CACHE))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
from scipy.stats import binomtest

DAILY_CSV = ROOT / "raw_data" / "prices" / "AAPL_ohlcv_extended.csv"
H1_CSV = ROOT / "raw_data" / "prices" / "AAPL_1h_730d.csv"
OUT_JSON = ROOT / "results" / "sr_pattern_study.json"
OUT_PNG = ROOT / "results" / "sr_pattern_study.png"

PIVOT_K_GRID: tuple[int, ...] = (2, 3, 5)
DAILY_TOL_GRID: tuple[float, ...] = (0.0035, 0.0060, 0.0100)
INTRADAY_TOL_GRID: tuple[float, ...] = (0.0020, 0.0035, 0.0060)

CANONICAL_DAILY_K = 3
CANONICAL_DAILY_TOL = 0.0060
CANONICAL_INTRADAY_K = 3
CANONICAL_INTRADAY_TOL = 0.0035


# =============================================================================
# 1. Strictly Causal Pattern & Structure Detectors (100% Self-Contained)
# =============================================================================

def detect_gap_aware_engulfing(
    open_p: np.ndarray,
    high_p: np.ndarray,
    low_p: np.ndarray,
    close_p: np.ndarray,
    prev_open: np.ndarray | None = None,
    prev_high: np.ndarray | None = None,
    prev_low: np.ndarray | None = None,
    prev_close: np.ndarray | None = None,
) -> np.ndarray:
    """
    Strictly causal stock-gap-aware Bullish (+1) and Bearish (-1) Engulfing detector.

    Bullish (+1):
      - Prev bar bearish (prev_close < prev_open)
      - Curr bar bullish (close > open)
      - Curr close engulfs prev open (close > prev_open)
      - Curr low or open reaches/wraps prev close ((low <= prev_close) or (open <= prev_close))

    Bearish (-1): exact symmetric definition.
    """
    o = np.asarray(open_p, dtype=np.float64)
    h = np.asarray(high_p, dtype=np.float64)
    l = np.asarray(low_p, dtype=np.float64)
    c = np.asarray(close_p, dtype=np.float64)

    if prev_open is None or prev_high is None or prev_low is None or prev_close is None:
        po = np.empty_like(o)
        ph = np.empty_like(h)
        pl = np.empty_like(l)
        pc = np.empty_like(c)
        po[0] = ph[0] = pl[0] = pc[0] = np.nan
        if len(o) > 1:
            po[1:] = o[:-1]
            ph[1:] = h[:-1]
            pl[1:] = l[:-1]
            pc[1:] = c[:-1]
    else:
        po = np.asarray(prev_open, dtype=np.float64)
        ph = np.asarray(prev_high, dtype=np.float64)
        pl = np.asarray(prev_low, dtype=np.float64)
        pc = np.asarray(prev_close, dtype=np.float64)

    valid = (
        np.isfinite(o) & np.isfinite(h) & np.isfinite(l) & np.isfinite(c)
        & np.isfinite(po) & np.isfinite(ph) & np.isfinite(pl) & np.isfinite(pc)
    )

    bull = valid & (pc < po) & (c > o) & (c > po) & ((l <= pc) | (o <= pc))
    bear = valid & (pc > po) & (c < o) & (c < po) & ((h >= pc) | (o >= pc))

    sig = np.zeros(len(c), dtype=np.float64)
    sig[bull] = 1.0
    sig[bear] = -1.0
    return sig


def detect_causal_sr_structure(
    df: pd.DataFrame,
    pivot_k: int = 3,
    tol_pct: float = 0.0060,
    max_zones: int = 8,
    lookback_bars: int = 90,
) -> dict[str, np.ndarray]:
    """
    Strictly causal pivot-confirmed structural detector separating:
      - pure_support_sig    : +1 on bounce at unflipped Support zone
      - pure_resist_sig     : -1 on rejection at unflipped Resistance zone
      - rbs_bounce_sig      : +1 on retest & hold of Resistance-Becomes-Support flip zone
      - sbr_reject_sig      : -1 on retest & rejection of Support-Becomes-Resistance flip zone
      - trendline_rising    : +1 on bounce off rising confirmed pivot-low trendline
      - trendline_falling   : -1 on rejection at falling confirmed pivot-high trendline
      - trendline_sig       : combined (+1 / -1, 0 if conflicting)
      - any_sr_struct_sig   : combined directional structural signal (+1 / -1, 0 if conflicting)

    Causality proof:
      At bar `t`:
        1. Bar `t` is evaluated ONLY against zones/pivots confirmed on bars `<= t - 1`.
        2. Zone breakout flips (resistance -> rbs, support -> sbr) update using `Close[t]`,
           taking effect strictly on bars `>= t + 1` (`t > flipped_bar`).
        3. Candidate pivot at `p = t - k` is confirmed ONLY when bars `[p - k .. t]`
           are complete, and added to the active pool for bars `>= t + 1`.
      Zero bars `> t` are ever accessed.
    """
    n = len(df)
    k = max(1, int(pivot_k))
    tol = max(1e-5, float(tol_pct))

    pure_support_sig = np.zeros(n, dtype=np.float64)
    pure_resist_sig = np.zeros(n, dtype=np.float64)
    rbs_bounce_sig = np.zeros(n, dtype=np.float64)
    sbr_reject_sig = np.zeros(n, dtype=np.float64)
    trendline_rising = np.zeros(n, dtype=np.float64)
    trendline_falling = np.zeros(n, dtype=np.float64)
    trendline_sig = np.zeros(n, dtype=np.float64)
    any_sr_struct_sig = np.zeros(n, dtype=np.float64)

    if n == 0:
        return {
            "pure_support_sig": pure_support_sig,
            "pure_resist_sig": pure_resist_sig,
            "rbs_bounce_sig": rbs_bounce_sig,
            "sbr_reject_sig": sbr_reject_sig,
            "trendline_rising": trendline_rising,
            "trendline_falling": trendline_falling,
            "trendline_sig": trendline_sig,
            "any_sr_struct_sig": any_sr_struct_sig,
        }

    o = df["Open"].to_numpy(dtype=np.float64)
    h = df["High"].to_numpy(dtype=np.float64)
    l = df["Low"].to_numpy(dtype=np.float64)
    c = df["Close"].to_numpy(dtype=np.float64)

    zones: list[dict[str, Any]] = []
    pivot_highs: list[tuple[int, float]] = []
    pivot_lows: list[tuple[int, float]] = []

    for t in range(n):
        ot, ht, lt, ct = o[t], h[t], l[t], c[t]
        if not (np.isfinite(ot) and np.isfinite(ht) and np.isfinite(lt) and np.isfinite(ct) and ct > 0.0):
            continue

        rng = max(ht - lt, 1e-8)
        cpos = (ct - lt) / rng
        bull_react = (ct > ot and cpos >= 0.50) or (cpos >= 0.65)
        bear_react = (ct < ot and cpos <= 0.50) or (cpos <= 0.35)

        # ------------------------------------------------------------------
        # Step 1: Evaluate bar t against strictly prior confirmed zones (<= t-1)
        # ------------------------------------------------------------------
        pure_sup_hit = False
        pure_res_hit = False
        rbs_hit = False
        sbr_hit = False

        for z in zones:
            if not z["alive"] or (t - z["last_bar"]) > lookback_bars:
                continue
            lvl = z["level"]
            role = z["role"]

            if role == "support":
                if (
                    lt <= lvl * (1.0 + tol)
                    and lt >= lvl * (1.0 - 1.5 * tol)
                    and ct >= lvl * (1.0 - 0.25 * tol)
                    and bull_react
                ):
                    pure_sup_hit = True
            elif role == "rbs":
                if (
                    t > z["flipped_bar"]
                    and lt <= lvl * (1.0 + tol)
                    and lt >= lvl * (1.0 - 1.5 * tol)
                    and ct >= lvl * (1.0 - 0.25 * tol)
                    and bull_react
                ):
                    rbs_hit = True
            elif role == "resistance":
                if (
                    ht >= lvl * (1.0 - tol)
                    and ht <= lvl * (1.0 + 1.5 * tol)
                    and ct <= lvl * (1.0 + 0.25 * tol)
                    and bear_react
                ):
                    pure_res_hit = True
            elif role == "sbr":
                if (
                    t > z["flipped_bar"]
                    and ht >= lvl * (1.0 - tol)
                    and ht <= lvl * (1.0 + 1.5 * tol)
                    and ct <= lvl * (1.0 + 0.25 * tol)
                    and bear_react
                ):
                    sbr_hit = True

        if pure_sup_hit:
            pure_support_sig[t] = 1.0
        if pure_res_hit:
            pure_resist_sig[t] = -1.0
        if rbs_hit:
            rbs_bounce_sig[t] = 1.0
        if sbr_hit:
            sbr_reject_sig[t] = -1.0

        # ------------------------------------------------------------------
        # Step 2: Evaluate causal rising/falling pivot trendlines (confirmed <= t-1)
        # ------------------------------------------------------------------
        tl_bull = False
        tl_bear = False

        if len(pivot_lows) >= 2:
            for j in range(len(pivot_lows) - 1, 0, -1):
                p2, v2 = pivot_lows[j]
                if (t - p2) < 2 or (t - p2) > lookback_bars:
                    continue
                found_pair = False
                for i in range(j - 1, -1, -1):
                    p1, v1 = pivot_lows[i]
                    if (t - p1) > lookback_bars:
                        break
                    if (p2 - p1) >= (k + 1) and v2 > v1:
                        slope = (v2 - v1) / float(p2 - p1)
                        if 0.0 < (slope / max(v2, 1e-8)) <= 0.025:
                            tl_sup = v2 + slope * float(t - p2)
                            if (
                                tl_sup > 0.0
                                and lt <= tl_sup * (1.0 + tol)
                                and lt >= tl_sup * (1.0 - 1.5 * tol)
                                and ct >= tl_sup * (1.0 - 0.25 * tol)
                                and bull_react
                            ):
                                tl_bull = True
                            found_pair = True
                            break
                if found_pair:
                    break

        if len(pivot_highs) >= 2:
            for j in range(len(pivot_highs) - 1, 0, -1):
                p2, v2 = pivot_highs[j]
                if (t - p2) < 2 or (t - p2) > lookback_bars:
                    continue
                found_pair = False
                for i in range(j - 1, -1, -1):
                    p1, v1 = pivot_highs[i]
                    if (t - p1) > lookback_bars:
                        break
                    if (p2 - p1) >= (k + 1) and v2 < v1:
                        slope = (v2 - v1) / float(p2 - p1)
                        if 0.0 < (-slope / max(v2, 1e-8)) <= 0.025:
                            tl_res = v2 + slope * float(t - p2)
                            if (
                                tl_res > 0.0
                                and ht >= tl_res * (1.0 - tol)
                                and ht <= tl_res * (1.0 + 1.5 * tol)
                                and ct <= tl_res * (1.0 + 0.25 * tol)
                                and bear_react
                            ):
                                tl_bear = True
                            found_pair = True
                            break
                if found_pair:
                    break

        if tl_bull:
            trendline_rising[t] = 1.0
        if tl_bear:
            trendline_falling[t] = -1.0
        if tl_bull and not tl_bear:
            trendline_sig[t] = 1.0
        elif tl_bear and not tl_bull:
            trendline_sig[t] = -1.0

        any_bull = pure_sup_hit or rbs_hit or tl_bull
        any_bear = pure_res_hit or sbr_hit or tl_bear
        if any_bull and not any_bear:
            any_sr_struct_sig[t] = 1.0
        elif any_bear and not any_bull:
            any_sr_struct_sig[t] = -1.0

        # ------------------------------------------------------------------
        # Step 3: Update active zones with bar t close (breakout flips: RBS / SBR)
        # ------------------------------------------------------------------
        for z in zones:
            if not z["alive"]:
                continue
            lvl = z["level"]
            role = z["role"]
            if role == "resistance" and ct > lvl * (1.0 + tol):
                z["role"] = "rbs"
                z["flipped_bar"] = t
                z["last_bar"] = t
            elif role == "support" and ct < lvl * (1.0 - tol):
                z["role"] = "sbr"
                z["flipped_bar"] = t
                z["last_bar"] = t
            elif role == "rbs" and ct < lvl * (1.0 - 1.5 * tol):
                z["alive"] = False
            elif role == "sbr" and ct > lvl * (1.0 + 1.5 * tol):
                z["alive"] = False

        zones = [z for z in zones if z["alive"] and (t - z["last_bar"]) <= lookback_bars]

        # ------------------------------------------------------------------
        # Step 4: Strictly causal pivot confirmation at p = t - k using [t-2k..t]
        # ------------------------------------------------------------------
        if t >= 2 * k:
            p = t - k
            win_h = h[p - k : t + 1]
            win_l = l[p - k : t + 1]
            if np.all(np.isfinite(win_h)) and np.all(np.isfinite(win_l)):
                left_h = h[p - k : p]
                right_h = h[p + 1 : t + 1]
                if h[p] >= np.max(left_h) and h[p] > np.max(right_h):
                    ph_val = float(h[p])
                    pivot_highs.append((p, ph_val))
                    if len(pivot_highs) > 10:
                        pivot_highs = pivot_highs[-10:]
                    merged = False
                    for z in zones:
                        if z["role"] == "resistance" and abs(z["level"] - ph_val) / max(ph_val, 1e-8) <= tol:
                            z["level"] = 0.5 * (z["level"] + ph_val)
                            z["last_bar"] = t
                            merged = True
                            break
                    if not merged:
                        zones.append(
                            {
                                "level": ph_val,
                                "role": "resistance",
                                "created_bar": p,
                                "confirmed_bar": t,
                                "last_bar": t,
                                "flipped_bar": -1,
                                "alive": True,
                            }
                        )

                left_l = l[p - k : p]
                right_l = l[p + 1 : t + 1]
                if l[p] <= np.min(left_l) and l[p] < np.min(right_l):
                    pl_val = float(l[p])
                    pivot_lows.append((p, pl_val))
                    if len(pivot_lows) > 10:
                        pivot_lows = pivot_lows[-10:]
                    merged = False
                    for z in zones:
                        if z["role"] == "support" and abs(z["level"] - pl_val) / max(pl_val, 1e-8) <= tol:
                            z["level"] = 0.5 * (z["level"] + pl_val)
                            z["last_bar"] = t
                            merged = True
                            break
                    if not merged:
                        zones.append(
                            {
                                "level": pl_val,
                                "role": "support",
                                "created_bar": p,
                                "confirmed_bar": t,
                                "last_bar": t,
                                "flipped_bar": -1,
                                "alive": True,
                            }
                        )

            if len(zones) > max_zones:
                zones = sorted(zones, key=lambda item: item["last_bar"])[-max_zones:]

    return {
        "pure_support_sig": pure_support_sig,
        "pure_resist_sig": pure_resist_sig,
        "rbs_bounce_sig": rbs_bounce_sig,
        "sbr_reject_sig": sbr_reject_sig,
        "trendline_rising": trendline_rising,
        "trendline_falling": trendline_falling,
        "trendline_sig": trendline_sig,
        "any_sr_struct_sig": any_sr_struct_sig,
    }


def build_rolling_h4_engulfing(df_1h: pd.DataFrame) -> tuple[np.ndarray, pd.DataFrame]:
    """
    Build strictly causal rolling 4-bar synthetic H4 candles on 1H bars:
      H4_curr[t] = (Open[t-3], max(High[t-3..t]), min(Low[t-3..t]), Close[t])
      H4_prev[t] = (Open[t-7], max(High[t-7..t-4]), min(Low[t-7..t-4]), Close[t-4])
    Returns:
      - h4_eng_rolling: array aligned to df_1h (zero lookahead)
      - h4_nonoverlap_df: non-overlapping step=4 H4 OHLCV DataFrame (bars [0..3], [4..7], ...)
    """
    o = df_1h["Open"].astype(float)
    h = df_1h["High"].astype(float)
    l = df_1h["Low"].astype(float)
    c = df_1h["Close"].astype(float)
    v = df_1h["Volume"].astype(float) if "Volume" in df_1h.columns else pd.Series(1.0, index=df_1h.index)

    h4_o = o.shift(3)
    h4_h = h.rolling(4, min_periods=4).max()
    h4_l = l.rolling(4, min_periods=4).min()
    h4_c = c
    h4_v = v.rolling(4, min_periods=4).sum()

    h4_po = h4_o.shift(4)
    h4_ph = h4_h.shift(4)
    h4_pl = h4_l.shift(4)
    h4_pc = h4_c.shift(4)

    h4_eng_rolling = detect_gap_aware_engulfing(
        h4_o.to_numpy(dtype=np.float64),
        h4_h.to_numpy(dtype=np.float64),
        h4_l.to_numpy(dtype=np.float64),
        h4_c.to_numpy(dtype=np.float64),
        h4_po.to_numpy(dtype=np.float64),
        h4_ph.to_numpy(dtype=np.float64),
        h4_pl.to_numpy(dtype=np.float64),
        h4_pc.to_numpy(dtype=np.float64),
    )

    h4_full = pd.DataFrame(
        {
            "Open": h4_o,
            "High": h4_h,
            "Low": h4_l,
            "Close": h4_c,
            "Volume": h4_v,
            "src_1h_pos": np.arange(len(df_1h), dtype=np.int64),
        },
        index=df_1h.index,
    )
    # Non-overlapping step=4 slice: indices 3, 7, 11, 15, ...
    h4_nonoverlap_df = h4_full.iloc[3::4].copy()
    return h4_eng_rolling, h4_nonoverlap_df


# =============================================================================
# 2. Exact Statistical Evaluator (Zero NaN/Inf)
# =============================================================================

def wilson_ci_95(hits: int, n: int) -> tuple[float, float]:
    """Wilson score 95% confidence interval in percentage points."""
    if n <= 0:
        return 0.0, 0.0
    z = 1.959963984540054
    p = hits / float(n)
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return round(100.0 * max(0.0, center - half), 2), round(100.0 * min(1.0, center + half), 2)


def evaluate_signal(
    signal: np.ndarray,
    fwd_ret: np.ndarray,
    valid_mask: np.ndarray | None = None,
) -> dict[str, Any]:
    """
    Evaluate directional signal (+1 / -1) against forward simple returns.
    Computes exact sample count N, hit rate %, mean/median directional return (bps),
    profit factor (capped cleanly to finite float), Wilson 95% CI, and exact binomial p vs 50%.
    """
    sig = np.asarray(signal, dtype=np.float64)
    ret = np.asarray(fwd_ret, dtype=np.float64)
    mask = (sig != 0.0) & np.isfinite(sig) & np.isfinite(ret)
    if valid_mask is not None:
        mask &= np.asarray(valid_mask, dtype=bool)

    n = int(np.sum(mask))
    if n == 0:
        return {
            "n": 0,
            "hits": 0,
            "hit_rate_pct": 0.0,
            "ci95_low_pct": 0.0,
            "ci95_high_pct": 0.0,
            "mean_fwd_ret_bps": 0.0,
            "median_fwd_ret_bps": 0.0,
            "profit_factor": 0.0,
            "p_vs_50": 1.0,
            "significant_05": False,
        }

    dir_ret = np.sign(sig[mask]) * ret[mask]
    hits = int(np.sum(dir_ret > 0.0))
    hit_rate_pct = 100.0 * hits / float(n)
    mean_bps = 10000.0 * float(np.mean(dir_ret))
    median_bps = 10000.0 * float(np.median(dir_ret))

    gross_profit = float(np.sum(dir_ret[dir_ret > 0.0]))
    gross_loss = float(np.abs(np.sum(dir_ret[dir_ret < 0.0])))
    if gross_loss > 1e-12:
        pf = gross_profit / gross_loss
    elif gross_profit > 1e-12:
        pf = 99.99
    else:
        pf = 0.0
    pf = float(min(pf, 99.99))

    p_val = float(binomtest(hits, n=n, p=0.5, alternative="two-sided").pvalue)
    ci_lo, ci_hi = wilson_ci_95(hits, n)

    return {
        "n": n,
        "hits": hits,
        "hit_rate_pct": round(hit_rate_pct, 2),
        "ci95_low_pct": ci_lo,
        "ci95_high_pct": ci_hi,
        "mean_fwd_ret_bps": round(mean_bps, 2),
        "median_fwd_ret_bps": round(median_bps, 2),
        "profit_factor": round(pf, 3),
        "p_vs_50": round(p_val, 6),
        "significant_05": bool(p_val < 0.05),
    }


def rolling_window_any_dir(arr: np.ndarray, window: int = 4) -> np.ndarray:
    """Strictly causal: checks whether a +1 or -1 signal fired anywhere in [t-window+1 .. t]."""
    s = pd.Series(arr)
    has_pos = s.gt(0.0).rolling(window, min_periods=1).max().to_numpy(dtype=np.float64) > 0.0
    has_neg = s.lt(0.0).rolling(window, min_periods=1).max().to_numpy(dtype=np.float64) > 0.0
    out = np.zeros(len(arr), dtype=np.float64)
    out[has_pos & ~has_neg] = 1.0
    out[has_neg & ~has_pos] = -1.0
    return out


# =============================================================================
# 3. Runtime Causality Verification (Prefix Invariance Proof)
# =============================================================================

def verify_strict_causality(df_daily: pd.DataFrame, df_1h: pd.DataFrame) -> dict[str, Any]:
    """
    Prove zero lookahead by running detectors on a truncated prefix vs full dataset
    and asserting bit-for-bit equality on all overlapping indices.
    """
    d_cut = 1200
    full_d = detect_causal_sr_structure(df_daily, pivot_k=3, tol_pct=0.0060)
    pref_d = detect_causal_sr_structure(df_daily.iloc[:d_cut], pivot_k=3, tol_pct=0.0060)
    for key in full_d:
        if not np.array_equal(full_d[key][:d_cut], pref_d[key]):
            raise AssertionError(f"Causality violation in daily {key}")

    eng_d_full = detect_gap_aware_engulfing(
        df_daily["Open"].to_numpy(), df_daily["High"].to_numpy(),
        df_daily["Low"].to_numpy(), df_daily["Close"].to_numpy(),
    )
    eng_d_pref = detect_gap_aware_engulfing(
        df_daily["Open"].iloc[:d_cut].to_numpy(), df_daily["High"].iloc[:d_cut].to_numpy(),
        df_daily["Low"].iloc[:d_cut].to_numpy(), df_daily["Close"].iloc[:d_cut].to_numpy(),
    )
    if not np.array_equal(eng_d_full[:d_cut], eng_d_pref):
        raise AssertionError("Causality violation in daily engulfing")

    h_cut = 2400
    full_h = detect_causal_sr_structure(df_1h, pivot_k=3, tol_pct=0.0035)
    pref_h = detect_causal_sr_structure(df_1h.iloc[:h_cut], pivot_k=3, tol_pct=0.0035)
    for key in full_h:
        if not np.array_equal(full_h[key][:h_cut], pref_h[key]):
            raise AssertionError(f"Causality violation in 1H {key}")

    h4_eng_full, _ = build_rolling_h4_engulfing(df_1h)
    h4_eng_pref, _ = build_rolling_h4_engulfing(df_1h.iloc[:h_cut])
    if not np.array_equal(h4_eng_full[:h_cut], h4_eng_pref):
        raise AssertionError("Causality violation in rolling H4 engulfing")

    return {
        "verified": True,
        "daily_prefix_checked_bars": d_cut,
        "intraday_1h_prefix_checked_bars": h_cut,
        "max_abs_diff": 0.0,
    }


# =============================================================================
# 4. Run Full Parameter Grid Study (Daily + Intraday 1H / H4)
# =============================================================================

def load_datasets() -> tuple[pd.DataFrame, pd.DataFrame]:
    df_daily = pd.read_csv(DAILY_CSV, parse_dates=["Date"]).sort_values("Date").set_index("Date")
    df_1h = pd.read_csv(H1_CSV, parse_dates=["Datetime"]).sort_values("Datetime").set_index("Datetime")
    for col in ("Open", "High", "Low", "Close", "Volume"):
        df_daily[col] = df_daily[col].astype(np.float64)
        df_1h[col] = df_1h[col].astype(np.float64)
    return df_daily, df_1h


def run_daily_grid(df_daily: pd.DataFrame) -> tuple[dict[str, Any], dict[str, Any]]:
    close = df_daily["Close"].to_numpy(dtype=np.float64)
    fwd_t1 = np.empty_like(close)
    fwd_t1[:-1] = (close[1:] / close[:-1]) - 1.0
    fwd_t1[-1] = np.nan
    valid_t1 = np.isfinite(fwd_t1)

    daily_eng = detect_gap_aware_engulfing(
        df_daily["Open"].to_numpy(),
        df_daily["High"].to_numpy(),
        df_daily["Low"].to_numpy(),
        df_daily["Close"].to_numpy(),
    )

    baseline = {
        "total_bars": int(len(df_daily)),
        "evaluable_bars": int(np.sum(valid_t1)),
        "start_date": str(df_daily.index[0].date()),
        "end_date": str(df_daily.index[-1].date()),
        "up_rate_pct": round(100.0 * float(np.mean(fwd_t1[valid_t1] > 0.0)), 2),
        "mean_t1_ret_bps": round(10000.0 * float(np.mean(fwd_t1[valid_t1])), 2),
    }

    grid_results: dict[str, Any] = {}
    for k in PIVOT_K_GRID:
        for tol in DAILY_TOL_GRID:
            key = f"k{k}_tol{tol * 100:.2f}pct"
            sr = detect_causal_sr_structure(df_daily, pivot_k=k, tol_pct=tol, lookback_bars=90)

            sr_zone_bull = (sr["pure_support_sig"] > 0.0) | (sr["rbs_bounce_sig"] > 0.0)
            sr_zone_bear = (sr["pure_resist_sig"] < 0.0) | (sr["sbr_reject_sig"] < 0.0)
            sr_all_bull = sr_zone_bull | (sr["trendline_rising"] > 0.0)
            sr_all_bear = sr_zone_bear | (sr["trendline_falling"] < 0.0)

            eng_sr_zone = np.zeros(len(df_daily), dtype=np.float64)
            eng_sr_zone[(daily_eng > 0.0) & sr_zone_bull] = 1.0
            eng_sr_zone[(daily_eng < 0.0) & sr_zone_bear] = -1.0

            eng_sr_all = np.zeros(len(df_daily), dtype=np.float64)
            eng_sr_all[(daily_eng > 0.0) & sr_all_bull] = 1.0
            eng_sr_all[(daily_eng < 0.0) & sr_all_bear] = -1.0

            eng_bull_sr = np.where((daily_eng > 0.0) & sr_all_bull, 1.0, 0.0)
            eng_bear_sr = np.where((daily_eng < 0.0) & sr_all_bear, -1.0, 0.0)

            grid_results[key] = {
                "pivot_k": int(k),
                "tol_pct": round(tol * 100.0, 4),
                "patterns": {
                    "pure_support_bounce": evaluate_signal(sr["pure_support_sig"], fwd_t1, valid_t1),
                    "pure_resistance_rejection": evaluate_signal(sr["pure_resist_sig"], fwd_t1, valid_t1),
                    "rbs_bounce": evaluate_signal(sr["rbs_bounce_sig"], fwd_t1, valid_t1),
                    "sbr_rejection": evaluate_signal(sr["sbr_reject_sig"], fwd_t1, valid_t1),
                    "trendline_touch": evaluate_signal(sr["trendline_sig"], fwd_t1, valid_t1),
                    "trendline_rising_bounce": evaluate_signal(sr["trendline_rising"], fwd_t1, valid_t1),
                    "trendline_falling_rejection": evaluate_signal(sr["trendline_falling"], fwd_t1, valid_t1),
                    "daily_engulfing": evaluate_signal(daily_eng, fwd_t1, valid_t1),
                    "daily_engulfing_bull": evaluate_signal(np.where(daily_eng > 0, 1.0, 0.0), fwd_t1, valid_t1),
                    "daily_engulfing_bear": evaluate_signal(np.where(daily_eng < 0, -1.0, 0.0), fwd_t1, valid_t1),
                    "daily_engulfing_plus_sr_rbs_sbr": evaluate_signal(eng_sr_zone, fwd_t1, valid_t1),
                    "daily_engulfing_plus_any_structure": evaluate_signal(eng_sr_all, fwd_t1, valid_t1),
                    "daily_engulfing_bull_plus_structure": evaluate_signal(eng_bull_sr, fwd_t1, valid_t1),
                    "daily_engulfing_bear_plus_structure": evaluate_signal(eng_bear_sr, fwd_t1, valid_t1),
                    "all_sr_structure_combined": evaluate_signal(sr["any_sr_struct_sig"], fwd_t1, valid_t1),
                },
            }

    return baseline, grid_results


def run_intraday_grid(df_1h: pd.DataFrame) -> tuple[dict[str, Any], dict[str, Any]]:
    close_1h = df_1h["Close"].to_numpy(dtype=np.float64)
    fwd_1h = np.empty_like(close_1h)
    fwd_1h[:-1] = (close_1h[1:] / close_1h[:-1]) - 1.0
    fwd_1h[-1] = np.nan

    dates_1h = df_1h.index.date
    same_day_next = np.zeros(len(df_1h), dtype=bool)
    if len(df_1h) > 1:
        same_day_next[:-1] = dates_1h[1:] == dates_1h[:-1]
    valid_1h_sameday = same_day_next & np.isfinite(fwd_1h)

    h1_eng = detect_gap_aware_engulfing(
        df_1h["Open"].to_numpy(),
        df_1h["High"].to_numpy(),
        df_1h["Low"].to_numpy(),
        df_1h["Close"].to_numpy(),
    )

    # Strictly causal rolling 4-bar H4 engulfing + non-overlapping step=4 H4 series
    h4_eng_rolling, h4_nonoverlap_df = build_rolling_h4_engulfing(df_1h)

    # Non-overlapping step=4 forward return: Close[t+4] / Close[t] - 1 on indices 3, 7, 11, ...
    h4_close = h4_nonoverlap_df["Close"].to_numpy(dtype=np.float64)
    fwd_h4 = np.empty_like(h4_close)
    fwd_h4[:-1] = (h4_close[1:] / h4_close[:-1]) - 1.0
    fwd_h4[-1] = np.nan
    valid_h4 = np.isfinite(fwd_h4)

    # H4 engulfing on non-overlapping step=4 H4 bars (identical to h4_eng_rolling[3::4])
    h4_eng_step4 = h4_eng_rolling[3::4]

    baseline = {
        "total_1h_bars": int(len(df_1h)),
        "evaluable_same_day_1h_bars": int(np.sum(valid_1h_sameday)),
        "overnight_1h_transitions_excluded": int(len(df_1h) - 1 - int(np.sum(valid_1h_sameday))),
        "nonoverlap_h4_bars_step4": int(len(h4_nonoverlap_df)),
        "evaluable_h4_step4_bars": int(np.sum(valid_h4)),
        "start_datetime": str(df_1h.index[0]),
        "end_datetime": str(df_1h.index[-1]),
        "same_day_1h_up_rate_pct": round(100.0 * float(np.mean(fwd_1h[valid_1h_sameday] > 0.0)), 2),
        "same_day_1h_mean_ret_bps": round(10000.0 * float(np.mean(fwd_1h[valid_1h_sameday])), 2),
        "h4_step4_up_rate_pct": round(100.0 * float(np.mean(fwd_h4[valid_h4] > 0.0)), 2),
        "h4_step4_mean_ret_bps": round(10000.0 * float(np.mean(fwd_h4[valid_h4])), 2),
    }

    grid_results: dict[str, Any] = {}
    for k in PIVOT_K_GRID:
        for tol in INTRADAY_TOL_GRID:
            key = f"k{k}_tol{tol * 100:.2f}pct"
            sr_1h = detect_causal_sr_structure(df_1h, pivot_k=k, tol_pct=tol, lookback_bars=90)
            sr_h4 = detect_causal_sr_structure(h4_nonoverlap_df, pivot_k=k, tol_pct=tol, lookback_bars=60)

            h1_all_bull = (
                (sr_1h["pure_support_sig"] > 0.0)
                | (sr_1h["rbs_bounce_sig"] > 0.0)
                | (sr_1h["trendline_rising"] > 0.0)
            )
            h1_all_bear = (
                (sr_1h["pure_resist_sig"] < 0.0)
                | (sr_1h["sbr_reject_sig"] < 0.0)
                | (sr_1h["trendline_falling"] < 0.0)
            )

            # Causal 4-bar structural window [t-3..t] matching the H4 candle body span
            h1_win4_bull = pd.Series(h1_all_bull.astype(np.float64)).rolling(4, min_periods=1).max().to_numpy() > 0.0
            h1_win4_bear = pd.Series(h1_all_bear.astype(np.float64)).rolling(4, min_periods=1).max().to_numpy() > 0.0

            # High-confluence 1H Engulfing + 1H SR/SBR/RBS/Trendline -> Next 1H (same-day)
            h1_eng_sr = np.zeros(len(df_1h), dtype=np.float64)
            h1_eng_sr[(h1_eng > 0.0) & h1_all_bull] = 1.0
            h1_eng_sr[(h1_eng < 0.0) & h1_all_bear] = -1.0

            # High-confluence H4 Engulfing + 1H SR/SBR/RBS/Trendline (exact bar t) -> Next 1H
            h4_eng_sr_exact_1h = np.zeros(len(df_1h), dtype=np.float64)
            h4_eng_sr_exact_1h[(h4_eng_rolling > 0.0) & h1_all_bull] = 1.0
            h4_eng_sr_exact_1h[(h4_eng_rolling < 0.0) & h1_all_bear] = -1.0

            # High-confluence H4 Engulfing + 1H SR/SBR/RBS/Trendline (within H4 window [t-3..t]) -> Next 1H
            h4_eng_sr_win4_1h = np.zeros(len(df_1h), dtype=np.float64)
            h4_eng_sr_win4_1h[(h4_eng_rolling > 0.0) & h1_win4_bull] = 1.0
            h4_eng_sr_win4_1h[(h4_eng_rolling < 0.0) & h1_win4_bear] = -1.0

            # Non-overlapping step=4 H4 high-confluence combos -> Next H4
            h4_eng_plus_1h_sr_step4 = h4_eng_sr_win4_1h[3::4]

            h4_bar_bull = (
                (sr_h4["pure_support_sig"] > 0.0)
                | (sr_h4["rbs_bounce_sig"] > 0.0)
                | (sr_h4["trendline_rising"] > 0.0)
            )
            h4_bar_bear = (
                (sr_h4["pure_resist_sig"] < 0.0)
                | (sr_h4["sbr_reject_sig"] < 0.0)
                | (sr_h4["trendline_falling"] < 0.0)
            )
            h4_eng_plus_h4_sr_step4 = np.zeros(len(h4_nonoverlap_df), dtype=np.float64)
            h4_eng_plus_h4_sr_step4[(h4_eng_step4 > 0.0) & h4_bar_bull] = 1.0
            h4_eng_plus_h4_sr_step4[(h4_eng_step4 < 0.0) & h4_bar_bear] = -1.0

            grid_results[key] = {
                "pivot_k": int(k),
                "tol_pct": round(tol * 100.0, 4),
                "next_1h_sameday": {
                    "pure_support_bounce": evaluate_signal(sr_1h["pure_support_sig"], fwd_1h, valid_1h_sameday),
                    "pure_resistance_rejection": evaluate_signal(sr_1h["pure_resist_sig"], fwd_1h, valid_1h_sameday),
                    "rbs_bounce": evaluate_signal(sr_1h["rbs_bounce_sig"], fwd_1h, valid_1h_sameday),
                    "sbr_rejection": evaluate_signal(sr_1h["sbr_reject_sig"], fwd_1h, valid_1h_sameday),
                    "trendline_touch": evaluate_signal(sr_1h["trendline_sig"], fwd_1h, valid_1h_sameday),
                    "trendline_rising_bounce": evaluate_signal(sr_1h["trendline_rising"], fwd_1h, valid_1h_sameday),
                    "trendline_falling_rejection": evaluate_signal(sr_1h["trendline_falling"], fwd_1h, valid_1h_sameday),
                    "h1_engulfing": evaluate_signal(h1_eng, fwd_1h, valid_1h_sameday),
                    "h1_engulfing_plus_sr": evaluate_signal(h1_eng_sr, fwd_1h, valid_1h_sameday),
                    "h4_engulfing_to_next_1h": evaluate_signal(h4_eng_rolling, fwd_1h, valid_1h_sameday),
                    "h4_engulfing_bull_to_next_1h": evaluate_signal(np.where(h4_eng_rolling > 0, 1.0, 0.0), fwd_1h, valid_1h_sameday),
                    "h4_engulfing_bear_to_next_1h": evaluate_signal(np.where(h4_eng_rolling < 0, -1.0, 0.0), fwd_1h, valid_1h_sameday),
                    "h4_engulfing_plus_sr_exact_bar": evaluate_signal(h4_eng_sr_exact_1h, fwd_1h, valid_1h_sameday),
                    "h4_engulfing_plus_sr_h4_window": evaluate_signal(h4_eng_sr_win4_1h, fwd_1h, valid_1h_sameday),
                    "all_1h_sr_structure_combined": evaluate_signal(sr_1h["any_sr_struct_sig"], fwd_1h, valid_1h_sameday),
                },
                "next_h4_nonoverlap_step4": {
                    "h4_engulfing_to_next_h4": evaluate_signal(h4_eng_step4, fwd_h4, valid_h4),
                    "h4_engulfing_bull_to_next_h4": evaluate_signal(np.where(h4_eng_step4 > 0, 1.0, 0.0), fwd_h4, valid_h4),
                    "h4_engulfing_bear_to_next_h4": evaluate_signal(np.where(h4_eng_step4 < 0, -1.0, 0.0), fwd_h4, valid_h4),
                    "h4_pure_support_bounce": evaluate_signal(sr_h4["pure_support_sig"], fwd_h4, valid_h4),
                    "h4_pure_resistance_rejection": evaluate_signal(sr_h4["pure_resist_sig"], fwd_h4, valid_h4),
                    "h4_rbs_bounce": evaluate_signal(sr_h4["rbs_bounce_sig"], fwd_h4, valid_h4),
                    "h4_sbr_rejection": evaluate_signal(sr_h4["sbr_reject_sig"], fwd_h4, valid_h4),
                    "h4_trendline_touch": evaluate_signal(sr_h4["trendline_sig"], fwd_h4, valid_h4),
                    "h4_engulfing_plus_1h_sr": evaluate_signal(h4_eng_plus_1h_sr_step4, fwd_h4, valid_h4),
                    "h4_engulfing_plus_h4_sr": evaluate_signal(h4_eng_plus_h4_sr_step4, fwd_h4, valid_h4),
                    "all_h4_sr_structure_combined": evaluate_signal(sr_h4["any_sr_struct_sig"], fwd_h4, valid_h4),
                },
            }

    return baseline, grid_results


# =============================================================================
# 5. Publication 2-Panel 300 DPI Chart
# =============================================================================

def plot_publication_chart(report: dict[str, Any], out_path: Path) -> None:
    """
    Create crisp 2-panel 300 DPI publication chart:
      Panel A (Left)  : Directional Hit Rates (%) & Sample Count N across Daily + Intraday
                        patterns vs 50% random-walk line (with Wilson 95% CI error bars).
      Panel B (Right) : Parameter sensitivity heatmaps across pivot_k in (2,3,5) & zone tolerance
                        for BOTH Daily Combined SR/SBR/RBS/Trendline and Intraday 1H Combined SR/SBR/RBS/Trendline.
    """
    daily_canon = report["canonical_summary"]["daily"]
    h1_canon = report["canonical_summary"]["intraday_next_1h_sameday"]
    h4_canon = report["canonical_summary"]["intraday_next_h4_step4"]

    # Ordered rows for Panel A (top to bottom)
    rows: list[tuple[str, dict[str, Any], str]] = [
        ("Daily: Pure Support Bounce", daily_canon["pure_support_bounce"], "daily_sr"),
        ("Daily: Pure Resistance Rej.", daily_canon["pure_resistance_rejection"], "daily_sr"),
        ("Daily: RBS Flip Bounce", daily_canon["rbs_bounce"], "daily_sr"),
        ("Daily: SBR Flip Rejection", daily_canon["sbr_rejection"], "daily_sr"),
        ("Daily: Trendline Touch", daily_canon["trendline_touch"], "daily_sr"),
        ("Daily: Engulfing + SR/Flip", daily_canon["daily_engulfing_plus_any_structure"], "daily_conf"),
        ("1H->1H: Pure Support Bounce", h1_canon["pure_support_bounce"], "h1_sr"),
        ("1H->1H: Pure Resistance Rej.", h1_canon["pure_resistance_rejection"], "h1_sr"),
        ("1H->1H: RBS Flip Bounce", h1_canon["rbs_bounce"], "h1_sr"),
        ("1H->1H: SBR Flip Rejection", h1_canon["sbr_rejection"], "h1_sr"),
        ("1H->1H: Trendline Touch", h1_canon["trendline_touch"], "h1_sr"),
        ("H4 Engulfing -> Next 1H", h1_canon["h4_engulfing_to_next_1h"], "h4_mtf"),
        ("H4 Engulfing + 1H SR -> Next 1H", h1_canon["h4_engulfing_plus_sr_exact_bar"], "h4_conf"),
        ("H4 Engulfing -> Next H4 (step=4)", h4_canon["h4_engulfing_to_next_h4"], "h4_mtf"),
        ("H4 Engulfing + SR -> Next H4", h4_canon["h4_engulfing_plus_1h_sr"], "h4_conf"),
    ]

    palette = {
        "daily_sr": "#2563EB",     # Royal blue
        "daily_conf": "#1D4ED8",   # Deep blue
        "h1_sr": "#0D9488",        # Teal
        "h4_mtf": "#D97706",       # Amber
        "h4_conf": "#B45309",      # Deep amber
    }

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.9,
        }
    )

    fig = plt.figure(figsize=(17.2, 9.2), dpi=300, facecolor="white")
    outer = GridSpec(1, 2, figure=fig, width_ratios=[1.48, 1.0], wspace=0.22)

    # ------------------------------------------------------------------
    # Panel A: Hit Rates & N across Daily + Intraday Patterns vs 50%
    # ------------------------------------------------------------------
    ax_a = fig.add_subplot(outer[0, 0])
    ax_a.set_facecolor("white")

    y_pos = np.arange(len(rows))[::-1]
    labels = [r[0] for r in rows]
    hits_pct = [r[1]["hit_rate_pct"] for r in rows]
    ns = [r[1]["n"] for r in rows]
    pvals = [r[1]["p_vs_50"] for r in rows]
    bps = [r[1]["mean_fwd_ret_bps"] for r in rows]
    colors = [palette[r[2]] for r in rows]

    err_lo = [max(0.0, r[1]["hit_rate_pct"] - r[1]["ci95_low_pct"]) for r in rows]
    err_hi = [max(0.0, r[1]["ci95_high_pct"] - r[1]["hit_rate_pct"]) for r in rows]

    ax_a.barh(
        y_pos,
        hits_pct,
        height=0.66,
        color=colors,
        alpha=0.88,
        edgecolor="#0F172A",
        linewidth=0.45,
        zorder=3,
    )
    ax_a.errorbar(
        hits_pct,
        y_pos,
        xerr=[err_lo, err_hi],
        fmt="none",
        ecolor="#334155",
        elinewidth=1.0,
        capsize=2.5,
        alpha=0.75,
        zorder=4,
    )

    # 50% random-walk reference line + subtle daily drift reference
    ax_a.axvline(50.0, color="#DC2626", linestyle="--", linewidth=1.4, zorder=5, label="50.0% Random Walk Null")
    daily_drift = report["daily_baseline"]["up_rate_pct"]
    ax_a.axvline(
        daily_drift,
        color="#64748B",
        linestyle=":",
        linewidth=1.1,
        zorder=2,
        label=f"Daily AAPL Up-Day Drift ({daily_drift:.1f}%)",
    )

    # Subtle separator between Daily (top 6) and Intraday (bottom 9)
    sep_y = y_pos[5] - 0.5
    ax_a.axhline(sep_y, color="#94A3B8", linestyle="-", linewidth=0.9, alpha=0.7)

    # Direct right-hand annotations
    max_bar_right = max(h + e for h, e in zip(hits_pct, err_hi))
    x_limit_right = max(92.0, min(110.0, max_bar_right + 30.0))
    for yp, val, hi_e, n_val, pv, ret_b in zip(y_pos, hits_pct, err_hi, ns, pvals, bps):
        sig_star = " *" if (pv < 0.05 and n_val > 0) else ""
        p_txt = f"p={pv:.3f}" if pv >= 0.001 else "p<0.001"
        txt = f"{val:5.1f}%  (N={n_val}, {ret_b:+.0f}bp, {p_txt}{sig_star})"
        text_x = val + hi_e + 1.0
        ax_a.text(
            text_x,
            yp,
            txt,
            va="center",
            ha="left",
            fontsize=7.9,
            color="#0F172A",
            fontweight="bold" if (pv < 0.05 and n_val >= 20) else "normal",
        )

    ax_a.set_yticks(y_pos)
    ax_a.set_yticklabels(labels, fontsize=8.6, color="#0F172A")
    ax_a.set_xlim(25.0, x_limit_right)
    ax_a.set_ylim(-0.7, len(rows) - 0.25)
    ax_a.set_xlabel("Directional Hit Rate (%) with 95% Wilson CI", fontsize=9.5, fontweight="bold", color="#0F172A")
    ax_a.set_title(
        "Panel A — Strictly Causal AAPL Pattern Hit Rates & Sample Size (N)\n"
        f"(Daily: k={CANONICAL_DAILY_K}, tol={CANONICAL_DAILY_TOL*100:.2f}% | "
        f"Intraday 1H/H4: k={CANONICAL_INTRADAY_K}, tol={CANONICAL_INTRADAY_TOL*100:.2f}%)",
        fontsize=10.3,
        fontweight="bold",
        color="#0F172A",
        pad=10,
    )
    ax_a.grid(axis="x", linestyle="-", alpha=0.25, color="#94A3B8", zorder=0)
    ax_a.spines["top"].set_visible(False)
    ax_a.spines["right"].set_visible(False)

    legend_handles = [
        Patch(facecolor=palette["daily_sr"], edgecolor="#0F172A", linewidth=0.4, label="Daily SR/SBR/RBS/Trendline"),
        Patch(facecolor=palette["daily_conf"], edgecolor="#0F172A", linewidth=0.4, label="Daily High-Confluence"),
        Patch(facecolor=palette["h1_sr"], edgecolor="#0F172A", linewidth=0.4, label="Intraday 1H Structural"),
        Patch(facecolor=palette["h4_mtf"], edgecolor="#0F172A", linewidth=0.4, label="H4 Engulfing MTF"),
        Patch(facecolor=palette["h4_conf"], edgecolor="#0F172A", linewidth=0.4, label="H4 + SR High-Confluence"),
    ]
    h_lines, _ = ax_a.get_legend_handles_labels()
    ax_a.legend(
        handles=h_lines + legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.48, -0.095),
        fontsize=7.6,
        frameon=True,
        facecolor="#F8FAFC",
        edgecolor="#CBD5E1",
        ncol=4,
    )

    # ------------------------------------------------------------------
    # Panel B: Parameter Sensitivity Heatmaps (dedicated colorbar axis)
    # ------------------------------------------------------------------
    b_sub = GridSpecFromSubplotSpec(
        2, 2, subplot_spec=outer[0, 1], width_ratios=[1.0, 0.055], hspace=0.38, wspace=0.08
    )
    ax_b1 = fig.add_subplot(b_sub[0, 0])
    ax_b2 = fig.add_subplot(b_sub[1, 0])
    ax_cbar = fig.add_subplot(b_sub[:, 1])

    daily_mat = np.zeros((len(PIVOT_K_GRID), len(DAILY_TOL_GRID)), dtype=np.float64)
    daily_n = np.zeros((len(PIVOT_K_GRID), len(DAILY_TOL_GRID)), dtype=np.int64)
    daily_p = np.ones((len(PIVOT_K_GRID), len(DAILY_TOL_GRID)), dtype=np.float64)

    for i, k in enumerate(PIVOT_K_GRID):
        for j, tol in enumerate(DAILY_TOL_GRID):
            cell = report["daily_grid"][f"k{k}_tol{tol * 100:.2f}pct"]["patterns"]["all_sr_structure_combined"]
            daily_mat[i, j] = cell["hit_rate_pct"]
            daily_n[i, j] = cell["n"]
            daily_p[i, j] = cell["p_vs_50"]

    h1_mat = np.zeros((len(PIVOT_K_GRID), len(INTRADAY_TOL_GRID)), dtype=np.float64)
    h1_n = np.zeros((len(PIVOT_K_GRID), len(INTRADAY_TOL_GRID)), dtype=np.int64)
    h1_p = np.ones((len(PIVOT_K_GRID), len(INTRADAY_TOL_GRID)), dtype=np.float64)

    for i, k in enumerate(PIVOT_K_GRID):
        for j, tol in enumerate(INTRADAY_TOL_GRID):
            cell = report["intraday_grid"][f"k{k}_tol{tol * 100:.2f}pct"]["next_1h_sameday"]["all_1h_sr_structure_combined"]
            h1_mat[i, j] = cell["hit_rate_pct"]
            h1_n[i, j] = cell["n"]
            h1_p[i, j] = cell["p_vs_50"]

    vmin, vmax = 44.0, 58.0
    cmap = plt.get_cmap("RdYlGn")

    def draw_heatmap(
        ax: plt.Axes,
        mat: np.ndarray,
        n_mat: np.ndarray,
        p_mat: np.ndarray,
        tol_grid: tuple[float, ...],
        title: str,
        canon_k: int,
        canon_tol: float,
    ) -> Any:
        im = ax.imshow(mat, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
        ax.set_xticks(np.arange(len(tol_grid)))
        ax.set_xticklabels([f"{t * 100:.2f}%" for t in tol_grid], fontsize=8.8)
        ax.set_yticks(np.arange(len(PIVOT_K_GRID)))
        ax.set_yticklabels([f"k = {k}" for k in PIVOT_K_GRID], fontsize=8.8)
        ax.set_xlabel("Zone Tolerance (%)", fontsize=8.8, fontweight="bold", color="#0F172A")
        ax.set_ylabel("Pivot Window (k)", fontsize=8.8, fontweight="bold", color="#0F172A")
        ax.set_title(title, fontsize=9.4, fontweight="bold", color="#0F172A", pad=8)

        for i, k in enumerate(PIVOT_K_GRID):
            for j, tol in enumerate(tol_grid):
                val = mat[i, j]
                nv = n_mat[i, j]
                pv = p_mat[i, j]
                star = "*" if pv < 0.05 else ""
                txt_color = "#0F172A" if 46.5 <= val <= 55.5 else "white"
                ax.text(
                    j,
                    i,
                    f"{val:.1f}%{star}\n(N={nv})\np={pv:.3f}",
                    ha="center",
                    va="center",
                    fontsize=8.0,
                    fontweight="bold" if (k == canon_k and abs(tol - canon_tol) < 1e-9) else "normal",
                    color=txt_color,
                )
                if k == canon_k and abs(tol - canon_tol) < 1e-9:
                    rect = plt.Rectangle(
                        (j - 0.48, i - 0.48),
                        0.96,
                        0.96,
                        fill=False,
                        edgecolor="#0F172A",
                        linewidth=2.0,
                    )
                    ax.add_patch(rect)
        return im

    im1 = draw_heatmap(
        ax_b1,
        daily_mat,
        daily_n,
        daily_p,
        DAILY_TOL_GRID,
        "Panel B1 — Daily SR/SBR/RBS/Trendline (T+1)",
        CANONICAL_DAILY_K,
        CANONICAL_DAILY_TOL,
    )
    draw_heatmap(
        ax_b2,
        h1_mat,
        h1_n,
        h1_p,
        INTRADAY_TOL_GRID,
        "Panel B2 — Intraday 1H SR/SBR/RBS/Trendline (Next 1H)",
        CANONICAL_INTRADAY_K,
        CANONICAL_INTRADAY_TOL,
    )

    cbar = fig.colorbar(im1, cax=ax_cbar)
    cbar.set_label("Directional Hit Rate (%) — Dashed Line = 50%", fontsize=8.5, color="#0F172A")
    cbar.ax.axhline(50.0, color="#0F172A", linestyle="--", linewidth=1.2)

    fig.suptitle(
        "StockSentinel FYP — Strictly Causal Empirical Stress-Test of TradingView SR, SBR/RBS, Trendline & H4 Engulfing Rules (AAPL)",
        fontsize=12.0,
        fontweight="bold",
        color="#0F172A",
        y=0.98,
    )
    fig.text(
        0.5,
        0.012,
        "Zero-lookahead pivot confirmation (p = t - k confirmed at bar t; evaluated strictly on bars >= t+1). "
        "Same-day filter applied to Next 1H; non-overlapping step=4 applied to Next H4. Black box = canonical config; * = exact binomial p < 0.05 vs 50%.",
        ha="center",
        fontsize=8.0,
        color="#475569",
    )

    fig.subplots_adjust(left=0.175, right=0.94, top=0.895, bottom=0.145)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, facecolor="white")
    plt.close(fig)


# =============================================================================
# 6. Main Entrypoint
# =============================================================================

def main() -> None:
    df_daily, df_1h = load_datasets()
    causality = verify_strict_causality(df_daily, df_1h)

    daily_baseline, daily_grid = run_daily_grid(df_daily)
    intraday_baseline, intraday_grid = run_intraday_grid(df_1h)

    canon_daily_key = f"k{CANONICAL_DAILY_K}_tol{CANONICAL_DAILY_TOL * 100:.2f}pct"
    canon_intraday_key = f"k{CANONICAL_INTRADAY_K}_tol{CANONICAL_INTRADAY_TOL * 100:.2f}pct"

    # Parameter sensitivity summaries (min/max/mean hit rate across all 9 grid points)
    daily_struct_rates = [v["patterns"]["all_sr_structure_combined"]["hit_rate_pct"] for v in daily_grid.values()]
    h1_struct_rates = [v["next_1h_sameday"]["all_1h_sr_structure_combined"]["hit_rate_pct"] for v in intraday_grid.values()]
    h4_conf_rates = [v["next_h4_nonoverlap_step4"]["h4_engulfing_plus_1h_sr"]["hit_rate_pct"] for v in intraday_grid.values()]

    report: dict[str, Any] = {
        "metadata": {
            "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "ticker": "AAPL",
            "script": "src/sr_pattern_study.py",
            "strictly_causal": True,
            "causality_verification": causality,
            "pivot_k_grid": list(PIVOT_K_GRID),
            "daily_tol_pct_grid": [round(t * 100.0, 4) for t in DAILY_TOL_GRID],
            "intraday_tol_pct_grid": [round(t * 100.0, 4) for t in INTRADAY_TOL_GRID],
            "canonical_daily_config": canon_daily_key,
            "canonical_intraday_config": canon_intraday_key,
        },
        "daily_baseline": daily_baseline,
        "intraday_baseline": intraday_baseline,
        "canonical_summary": {
            "daily": daily_grid[canon_daily_key]["patterns"],
            "intraday_next_1h_sameday": intraday_grid[canon_intraday_key]["next_1h_sameday"],
            "intraday_next_h4_step4": intraday_grid[canon_intraday_key]["next_h4_nonoverlap_step4"],
        },
        "sensitivity_summary": {
            "daily_all_sr_structure_hit_rate_pct": {
                "min": round(min(daily_struct_rates), 2),
                "max": round(max(daily_struct_rates), 2),
                "mean": round(float(np.mean(daily_struct_rates)), 2),
            },
            "intraday_1h_all_sr_structure_hit_rate_pct": {
                "min": round(min(h1_struct_rates), 2),
                "max": round(max(h1_struct_rates), 2),
                "mean": round(float(np.mean(h1_struct_rates)), 2),
            },
            "intraday_h4_engulfing_plus_1h_sr_hit_rate_pct": {
                "min": round(min(h4_conf_rates), 2),
                "max": round(max(h4_conf_rates), 2),
                "mean": round(float(np.mean(h4_conf_rates)), 2),
            },
        },
        "daily_grid": daily_grid,
        "intraday_grid": intraday_grid,
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with OUT_JSON.open("w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, allow_nan=False)

    plot_publication_chart(report, OUT_PNG)

    # Concise terminal readout
    print("=== StockSentinel Strictly Causal SR/SBR/RBS/Trendline & H4 Study (AAPL) ===")
    print(f"Causality prefix check: PASSED (max_abs_diff={causality['max_abs_diff']})")
    print(
        f"Daily baseline (2015-2026): N={daily_baseline['evaluable_bars']}, "
        f"Up={daily_baseline['up_rate_pct']}%, Mean={daily_baseline['mean_t1_ret_bps']:+.2f} bps"
    )
    print(
        f"Intraday 1H same-day: N={intraday_baseline['evaluable_same_day_1h_bars']}, "
        f"Up={intraday_baseline['same_day_1h_up_rate_pct']}%, Mean={intraday_baseline['same_day_1h_mean_ret_bps']:+.2f} bps"
    )
    print(
        f"Intraday H4 step=4:   N={intraday_baseline['evaluable_h4_step4_bars']}, "
        f"Up={intraday_baseline['h4_step4_up_rate_pct']}%, Mean={intraday_baseline['h4_step4_mean_ret_bps']:+.2f} bps"
    )
    print("\n--- Canonical Daily (T+1, k=3, tol=0.60%) ---")
    for name, m in report["canonical_summary"]["daily"].items():
        print(
            f"  {name:38s} | N={m['n']:4d} | Hit={m['hit_rate_pct']:5.2f}% | "
            f"Ret={m['mean_fwd_ret_bps']:+6.2f}bp | PF={m['profit_factor']:5.2f} | p={m['p_vs_50']:.4f}"
        )
    print("\n--- Canonical Intraday 1H -> Next 1H Same-Day (k=3, tol=0.35%) ---")
    for name, m in report["canonical_summary"]["intraday_next_1h_sameday"].items():
        print(
            f"  {name:38s} | N={m['n']:4d} | Hit={m['hit_rate_pct']:5.2f}% | "
            f"Ret={m['mean_fwd_ret_bps']:+6.2f}bp | PF={m['profit_factor']:5.2f} | p={m['p_vs_50']:.4f}"
        )
    print("\n--- Canonical Intraday H4 -> Next H4 Non-Overlapping step=4 (k=3, tol=0.35%) ---")
    for name, m in report["canonical_summary"]["intraday_next_h4_step4"].items():
        print(
            f"  {name:38s} | N={m['n']:4d} | Hit={m['hit_rate_pct']:5.2f}% | "
            f"Ret={m['mean_fwd_ret_bps']:+6.2f}bp | PF={m['profit_factor']:5.2f} | p={m['p_vs_50']:.4f}"
        )
    print(f"\nSaved JSON -> {OUT_JSON}")
    print(f"Saved PNG  -> {OUT_PNG}")


if __name__ == "__main__":
    main()
