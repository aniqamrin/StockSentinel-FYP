"""
StockSentinel v2 — Causal Candlestick, SR/SBR/RBS/Trendline & MTF Rule Engine
-----------------------------------------------------------------------------
Implements strictly causal deterministic price-action pattern & market-structure detectors for:
  - Option A (Daily T+1): stock-gap-aware Engulfing + Hammer/Shooting Star +
    Inside-Bar Breakout + Volume Surge (>= 1.2x SMA20) + EMA20 Trend + BB Zone +
    Causal Support/Resistance, SBR/RBS role-flip zones, and Pivot Trendlines.
  - Option B (Intraday 4H -> 1H & 4H -> H4 MTF): causal rolling 4-bar synthetic H4 candles
    compared against their immediately preceding non-overlapping 4-bar H4 candle,
    plus 1H candlestick context pack, causal SR/SBR/RBS/Trendlines, and same-day vs
    overnight gap separation.

Strict zero-leakage guarantee:
  Every feature at bar `t` uses ONLY OHLCV data from bars `<= t`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_1H_CACHE_PATH = ROOT / "raw_data" / "prices" / "AAPL_1h_730d.csv"

DAILY_RULE_FEATURES: list[str] = [
    "engulfing_sig",
    "engulfing_vol_conf",
    "pinbar_sig",
    "inside_bo_sig",
    "vol_surge",
    "ema20_trend",
    "bb_zone",
    "body_ratio",
    "sr_support_bounce",
    "sr_resist_reject",
    "sbr_rbs_flip_sig",
    "trendline_sig",
]

MTF_RULE_FEATURES: list[str] = [
    "h4_engulfing_sig",
    "h4_pinbar_sig",
    "h4_trend",
    "h1_engulfing_sig",
    "h1_pinbar_sig",
    "h1_inside_bo_sig",
    "h1_vol_surge",
    "h1_bb_zone",
    "h1_body_ratio",
    "mtf_engulfing_align",
    "sr_support_bounce",
    "sr_resist_reject",
    "sbr_rbs_flip_sig",
    "trendline_sig",
]


def detect_engulfing(
    open_p: np.ndarray | pd.Series,
    high_p: np.ndarray | pd.Series,
    low_p: np.ndarray | pd.Series,
    close_p: np.ndarray | pd.Series,
    prev_open: np.ndarray | pd.Series | None = None,
    prev_high: np.ndarray | pd.Series | None = None,
    prev_low: np.ndarray | pd.Series | None = None,
    prev_close: np.ndarray | pd.Series | None = None,
) -> np.ndarray:
    """
    Stock-gap-aware Bullish (+1) and Bearish (-1) Engulfing detector.

    Bullish Engulfing (+1):
      - Previous candle is bearish: Close_prev < Open_prev
      - Current candle is bullish:  Close_curr > Open_curr
      - Current close engulfs previous open: Close_curr > Open_prev
      - Current low or open reaches/wraps previous close:
        (Low_curr <= Close_prev) OR (Open_curr <= Close_prev)

    Bearish Engulfing (-1): exact symmetric definition.
    """
    o = np.asarray(open_p, dtype=np.float64)
    h = np.asarray(high_p, dtype=np.float64)
    l = np.asarray(low_p, dtype=np.float64)
    c = np.asarray(close_p, dtype=np.float64)

    if prev_open is None or prev_high is None or prev_low is None or prev_close is None:
        po = np.roll(o, 1)
        ph = np.roll(h, 1)
        pl = np.roll(l, 1)
        pc = np.roll(c, 1)
        po[0] = np.nan
        ph[0] = np.nan
        pl[0] = np.nan
        pc[0] = np.nan
    else:
        po = np.asarray(prev_open, dtype=np.float64)
        ph = np.asarray(prev_high, dtype=np.float64)
        pl = np.asarray(prev_low, dtype=np.float64)
        pc = np.asarray(prev_close, dtype=np.float64)

    valid = np.isfinite(o) & np.isfinite(h) & np.isfinite(l) & np.isfinite(c)
    valid &= np.isfinite(po) & np.isfinite(ph) & np.isfinite(pl) & np.isfinite(pc)

    prev_bear = pc < po
    curr_bull = c > o
    bull_eng = valid & prev_bear & curr_bull & (c > po) & ((l <= pc) | (o <= pc))

    prev_bull = pc > po
    curr_bear = c < o
    bear_eng = valid & prev_bull & curr_bear & (c < po) & ((h >= pc) | (o >= pc))

    sig = np.zeros(len(c), dtype=np.float64)
    sig[bull_eng] = 1.0
    sig[bear_eng] = -1.0
    return sig


def detect_sr_sbr_rbs_trendlines(
    df: pd.DataFrame,
    pivot_k: int = 3,
    tol_pct: float = 0.006,
    max_zones: int = 6,
    lookback_bars: int = 90,
) -> pd.DataFrame:
    """
    Strictly causal Support, Resistance, SBR (Support-Becomes-Resistance),
    RBS (Resistance-Becomes-Support), and Pivot Trendline detector.

    Causality proof:
      A pivot at bar `p = t - k` (with `k = pivot_k`, default 3) is ONLY confirmed
      at bar `t` using bars `[p - k .. p + k] == [t - 2k .. t]`. At step `t`,
      signals evaluate bar `t` ONLY against zones and pivots confirmed on bars `<= t - 1`,
      and zone flips / newly confirmed pivots use ONLY bars `<= t`. Zero future bars
      `> t` are ever accessed.

    Returns a DataFrame indexed like `df` with:
      - sr_support_bounce   : +1 when price tests & holds near confirmed Support or RBS flip zone
      - sr_resist_reject    : -1 when price tests & rejects near confirmed Resistance or SBR flip zone
      - sbr_rbs_flip_sig    : +1 on RBS retest from above; -1 on SBR retest from below; 0 otherwise
      - trendline_sig       : +1 bouncing off rising pivot-low trendline; -1 rejecting falling pivot-high trendline
      - sr_structural_score : bounded composite structural score in [-1, 1]
      - has_sr_signal       : 1.0 if any SR/SBR/RBS/Trendline signal fired at bar t, else 0.0
      - support_level, resistance_level, rbs_level, sbr_level,
        trendline_sup_level, trendline_res_level : causal active price levels for plotting
    """
    n = len(df)
    k = max(1, int(pivot_k))
    tol = max(1e-5, float(tol_pct))

    sr_support_bounce = np.zeros(n, dtype=np.float64)
    sr_resist_reject = np.zeros(n, dtype=np.float64)
    sbr_rbs_flip_sig = np.zeros(n, dtype=np.float64)
    trendline_sig = np.zeros(n, dtype=np.float64)

    support_level = np.full(n, np.nan, dtype=np.float64)
    resistance_level = np.full(n, np.nan, dtype=np.float64)
    rbs_level = np.full(n, np.nan, dtype=np.float64)
    sbr_level = np.full(n, np.nan, dtype=np.float64)
    trendline_sup_level = np.full(n, np.nan, dtype=np.float64)
    trendline_res_level = np.full(n, np.nan, dtype=np.float64)

    if n == 0:
        return pd.DataFrame(
            {
                "sr_support_bounce": sr_support_bounce,
                "sr_resist_reject": sr_resist_reject,
                "sbr_rbs_flip_sig": sbr_rbs_flip_sig,
                "trendline_sig": trendline_sig,
                "sr_structural_score": np.zeros(0, dtype=np.float64),
                "has_sr_signal": np.zeros(0, dtype=np.float64),
                "support_level": support_level,
                "resistance_level": resistance_level,
                "rbs_level": rbs_level,
                "sbr_level": sbr_level,
                "trendline_sup_level": trendline_sup_level,
                "trendline_res_level": trendline_res_level,
            },
            index=df.index,
        )

    o = df["Open"].astype(float).to_numpy(dtype=np.float64)
    h = df["High"].astype(float).to_numpy(dtype=np.float64)
    l = df["Low"].astype(float).to_numpy(dtype=np.float64)
    c = df["Close"].astype(float).to_numpy(dtype=np.float64)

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
        # 1. Evaluate bar t against strictly prior confirmed zones (<= t-1)
        # ------------------------------------------------------------------
        sup_hit = False
        res_hit = False
        rbs_dist = np.inf
        sbr_dist = np.inf

        for z in zones:
            if not z["alive"] or (t - z["last_bar"]) > lookback_bars:
                continue
            lvl = z["level"]
            role = z["role"]

            if role in ("support", "rbs"):
                # Price dips into support / RBS zone from above and holds
                if (
                    lt <= lvl * (1.0 + tol)
                    and lt >= lvl * (1.0 - 1.5 * tol)
                    and ct >= lvl * (1.0 - 0.25 * tol)
                    and bull_react
                ):
                    sup_hit = True
                    if role == "rbs" and t > z["flipped_bar"]:
                        d = abs(ct - lvl) / max(lvl, 1e-8)
                        if d < rbs_dist:
                            rbs_dist = d
            elif role in ("resistance", "sbr"):
                # Price rallies into resistance / SBR zone from below and rejects
                if (
                    ht >= lvl * (1.0 - tol)
                    and ht <= lvl * (1.0 + 1.5 * tol)
                    and ct <= lvl * (1.0 + 0.25 * tol)
                    and bear_react
                ):
                    res_hit = True
                    if role == "sbr" and t > z["flipped_bar"]:
                        d = abs(ct - lvl) / max(lvl, 1e-8)
                        if d < sbr_dist:
                            sbr_dist = d

        if sup_hit:
            sr_support_bounce[t] = 1.0
        if res_hit:
            sr_resist_reject[t] = -1.0

        rbs_hit = np.isfinite(rbs_dist)
        sbr_hit = np.isfinite(sbr_dist)
        if rbs_hit and not sbr_hit:
            sbr_rbs_flip_sig[t] = 1.0
        elif sbr_hit and not rbs_hit:
            sbr_rbs_flip_sig[t] = -1.0
        elif rbs_hit and sbr_hit:
            sbr_rbs_flip_sig[t] = 1.0 if rbs_dist <= sbr_dist else -1.0

        # ------------------------------------------------------------------
        # 2. Evaluate causal rising/falling pivot trendlines (confirmed <= t-1)
        # ------------------------------------------------------------------
        tl_bull = False
        tl_bear = False

        # Most recent rising pair of confirmed pivot lows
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
                            if tl_sup > 0.0:
                                trendline_sup_level[t] = tl_sup
                                if (
                                    lt <= tl_sup * (1.0 + tol)
                                    and lt >= tl_sup * (1.0 - 1.5 * tol)
                                    and ct >= tl_sup * (1.0 - 0.25 * tol)
                                    and bull_react
                                ):
                                    tl_bull = True
                                found_pair = True
                                break
                if found_pair:
                    break

        # Most recent falling pair of confirmed pivot highs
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
                            if tl_res > 0.0:
                                trendline_res_level[t] = tl_res
                                if (
                                    ht >= tl_res * (1.0 - tol)
                                    and ht <= tl_res * (1.0 + 1.5 * tol)
                                    and ct <= tl_res * (1.0 + 0.25 * tol)
                                    and bear_react
                                ):
                                    tl_bear = True
                                found_pair = True
                                break
                if found_pair:
                    break

        if tl_bull and not tl_bear:
            trendline_sig[t] = 1.0
        elif tl_bear and not tl_bull:
            trendline_sig[t] = -1.0

        # ------------------------------------------------------------------
        # 3. Update active zones with bar t close (breakout flips: RBS / SBR)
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
                z["flips"] += 1
            elif role == "support" and ct < lvl * (1.0 - tol):
                z["role"] = "sbr"
                z["flipped_bar"] = t
                z["last_bar"] = t
                z["flips"] += 1
            elif role == "rbs" and ct < lvl * (1.0 - 1.5 * tol):
                z["alive"] = False
            elif role == "sbr" and ct > lvl * (1.0 + 1.5 * tol):
                z["alive"] = False

        # Prune dead or expired zones
        zones = [z for z in zones if z["alive"] and (t - z["last_bar"]) <= lookback_bars]

        # ------------------------------------------------------------------
        # 4. Strictly causal pivot confirmation at p = t - k using [p-k .. t]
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
                    if len(pivot_highs) > 8:
                        pivot_highs = pivot_highs[-8:]
                    # Merge into nearby resistance zone or add new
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
                                "flips": 0,
                                "alive": True,
                            }
                        )

                left_l = l[p - k : p]
                right_l = l[p + 1 : t + 1]
                if l[p] <= np.min(left_l) and l[p] < np.min(right_l):
                    pl_val = float(l[p])
                    pivot_lows.append((p, pl_val))
                    if len(pivot_lows) > 8:
                        pivot_lows = pivot_lows[-8:]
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
                                "flips": 0,
                                "alive": True,
                            }
                        )

            if len(zones) > max_zones:
                # Keep balanced cap of most recent support/RBS and resistance/SBR zones
                half_cap = max(2, max_zones // 2)
                sup_z = [z for z in zones if z["role"] in ("support", "rbs")][-half_cap:]
                res_z = [z for z in zones if z["role"] in ("resistance", "sbr")][-half_cap:]
                zones = sorted(sup_z + res_z, key=lambda z: z["last_bar"])

        # ------------------------------------------------------------------
        # 5. Record causal active levels at bar t for plotting / diagnostics
        # ------------------------------------------------------------------
        sup_cands = [z["level"] for z in zones if z["role"] in ("support", "rbs") and z["level"] <= ct * (1.0 + 1.5 * tol)]
        res_cands = [z["level"] for z in zones if z["role"] in ("resistance", "sbr") and z["level"] >= ct * (1.0 - 1.5 * tol)]
        rbs_cands = [z["level"] for z in zones if z["role"] == "rbs"]
        sbr_cands = [z["level"] for z in zones if z["role"] == "sbr"]

        if sup_cands:
            support_level[t] = min(sup_cands, key=lambda v: abs(ct - v))
        if res_cands:
            resistance_level[t] = min(res_cands, key=lambda v: abs(ct - v))
        if rbs_cands:
            rbs_level[t] = min(rbs_cands, key=lambda v: abs(ct - v))
        if sbr_cands:
            sbr_level[t] = min(sbr_cands, key=lambda v: abs(ct - v))

    sr_structural_score = np.clip(
        0.35 * sr_support_bounce
        + 0.35 * sr_resist_reject
        + 0.45 * sbr_rbs_flip_sig
        + 0.35 * trendline_sig,
        -1.0,
        1.0,
    )
    has_sr_signal = (
        (sr_support_bounce != 0.0)
        | (sr_resist_reject != 0.0)
        | (sbr_rbs_flip_sig != 0.0)
        | (trendline_sig != 0.0)
    ).astype(np.float64)

    return pd.DataFrame(
        {
            "sr_support_bounce": sr_support_bounce,
            "sr_resist_reject": sr_resist_reject,
            "sbr_rbs_flip_sig": sbr_rbs_flip_sig,
            "trendline_sig": trendline_sig,
            "sr_structural_score": sr_structural_score,
            "has_sr_signal": has_sr_signal,
            "support_level": support_level,
            "resistance_level": resistance_level,
            "rbs_level": rbs_level,
            "sbr_level": sbr_level,
            "trendline_sup_level": trendline_sup_level,
            "trendline_res_level": trendline_res_level,
        },
        index=df.index,
    )


def compute_candlestick_features(
    df: pd.DataFrame,
    prefix: str = "",
    pivot_k: int = 3,
    tol_pct: float = 0.006,
) -> pd.DataFrame:
    """
    Compute strictly causal candle geometry, stock-gap-aware Engulfing, Hammer/Shooting Star,
    Inside-Bar Breakout, Volume Surge (>=1.2x SMA20), EMA20 Trend, BB Zone, and causal
    Support/Resistance/SBR/RBS/Trendline structural signals.
    """
    o = df["Open"].astype(float)
    h = df["High"].astype(float)
    l = df["Low"].astype(float)
    c = df["Close"].astype(float)
    v = df["Volume"].astype(float) if "Volume" in df.columns else pd.Series(1.0, index=df.index)

    eps = 1e-8
    rng = (h - l).clip(lower=eps)
    body = (c - o).abs()
    upper_wick = h - np.maximum(o, c)
    lower_wick = np.minimum(o, c) - l

    body_ratio = (body / rng).clip(0.0, 1.0)
    upper_wick_ratio = (upper_wick / rng).clip(0.0, 1.0)
    lower_wick_ratio = (lower_wick / rng).clip(0.0, 1.0)
    close_pos = ((c - l) / rng).clip(0.0, 1.0)

    ema20 = c.ewm(span=20, adjust=False, min_periods=1).mean()
    ema20_prev = ema20.shift(1).fillna(ema20)
    ret_3 = c.pct_change(3).fillna(0.0)

    sma20 = c.rolling(20, min_periods=1).mean()
    std20 = c.rolling(20, min_periods=1).std().fillna(0.0)
    bb_up = sma20 + 2.0 * std20
    bb_lo = sma20 - 2.0 * std20
    bb_pos = ((c - bb_lo) / (bb_up - bb_lo).clip(lower=eps)).clip(-0.5, 1.5)

    vol_sma20 = v.rolling(20, min_periods=1).mean().clip(lower=eps)
    vol_surge = (v >= 1.2 * vol_sma20).astype(np.float64)

    eng = pd.Series(
        detect_engulfing(o.to_numpy(), h.to_numpy(), l.to_numpy(), c.to_numpy()),
        index=df.index,
    )

    # Hammer (+1) / Shooting Star (-1) pin bars with prior trend context
    body_safe = body.clip(lower=0.05 * rng)
    prior_down = (c.shift(1) < ema20_prev) | (ret_3.shift(1) < 0.0)
    prior_up = (c.shift(1) > ema20_prev) | (ret_3.shift(1) > 0.0)
    hammer = (
        (lower_wick >= 2.0 * body_safe)
        & (upper_wick <= 0.6 * body_safe)
        & (close_pos >= 0.55)
        & prior_down
    )
    shooting_star = (
        (upper_wick >= 2.0 * body_safe)
        & (lower_wick <= 0.6 * body_safe)
        & (close_pos <= 0.45)
        & prior_up
    )
    pinbar = pd.Series(0.0, index=df.index)
    pinbar[hammer] = 1.0
    pinbar[shooting_star] = -1.0

    # Inside-bar breakout: bar t-1 inside bar t-2, bar t closes outside bar t-2 range
    h_prev1, l_prev1 = h.shift(1), l.shift(1)
    h_prev2, l_prev2 = h.shift(2), l.shift(2)
    is_inside_prev = (h_prev1 <= h_prev2) & (l_prev1 >= l_prev2)
    inside_bo = pd.Series(0.0, index=df.index)
    inside_bo[is_inside_prev & (c > h_prev2)] = 1.0
    inside_bo[is_inside_prev & (c < l_prev2)] = -1.0

    ema20_trend = np.where(c >= ema20, 1.0, -1.0)
    bb_zone = pd.Series(0.0, index=df.index)
    bb_zone[bb_pos <= 0.25] = 1.0
    bb_zone[bb_pos >= 0.75] = -1.0

    eng_vol_conf = eng * (0.5 + 0.5 * vol_surge)
    eng_trend_conf = eng * np.where(eng == ema20_trend, 1.0, 0.5)

    sr_df = detect_sr_sbr_rbs_trendlines(df, pivot_k=pivot_k, tol_pct=tol_pct)
    sr_sup = sr_df["sr_support_bounce"]
    sr_res = sr_df["sr_resist_reject"]
    sbr_rbs = sr_df["sbr_rbs_flip_sig"]
    tl_sig = sr_df["trendline_sig"]
    sr_score = sr_df["sr_structural_score"]
    has_sr = sr_df["has_sr_signal"]

    pattern_score_raw = (
        0.45 * eng_vol_conf
        + 0.20 * pinbar
        + 0.15 * inside_bo
        + 0.30 * sr_score
    ).clip(-1.0, 1.0)
    has_pattern = (
        (eng != 0.0) | (pinbar != 0.0) | (inside_bo != 0.0) | (has_sr > 0.0)
    ).astype(np.float64)

    out = pd.DataFrame(
        {
            f"{prefix}body_ratio": body_ratio,
            f"{prefix}upper_wick_ratio": upper_wick_ratio,
            f"{prefix}lower_wick_ratio": lower_wick_ratio,
            f"{prefix}close_pos_in_range": close_pos,
            f"{prefix}engulfing_sig": eng,
            f"{prefix}pinbar_sig": pinbar,
            f"{prefix}inside_bo_sig": inside_bo,
            f"{prefix}vol_surge": vol_surge,
            f"{prefix}ema20_trend": ema20_trend,
            f"{prefix}bb_zone": bb_zone,
            f"{prefix}engulfing_vol_conf": eng_vol_conf,
            f"{prefix}engulfing_trend_conf": eng_trend_conf,
            f"{prefix}sr_support_bounce": sr_sup,
            f"{prefix}sr_resist_reject": sr_res,
            f"{prefix}sbr_rbs_flip_sig": sbr_rbs,
            f"{prefix}trendline_sig": tl_sig,
            f"{prefix}sr_structural_score": sr_score,
            f"{prefix}has_sr_signal": has_sr,
            f"{prefix}support_level": sr_df["support_level"],
            f"{prefix}resistance_level": sr_df["resistance_level"],
            f"{prefix}rbs_level": sr_df["rbs_level"],
            f"{prefix}sbr_level": sr_df["sbr_level"],
            f"{prefix}trendline_sup_level": sr_df["trendline_sup_level"],
            f"{prefix}trendline_res_level": sr_df["trendline_res_level"],
            f"{prefix}pattern_score_raw": pattern_score_raw,
            f"{prefix}has_pattern": has_pattern,
        },
        index=df.index,
    )
    return out


def compute_intraday_1h_base_indicators(df_1h: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Compute 12 strictly causal stationary dimensionless features on 1H bars."""
    o = df_1h["Open"].astype(float)
    h = df_1h["High"].astype(float)
    l = df_1h["Low"].astype(float)
    c = df_1h["Close"].astype(float)
    v = df_1h["Volume"].astype(float).clip(lower=1.0)
    eps = 1e-8

    lr1 = np.log(c / c.shift(1).clip(lower=eps))
    lr4 = np.log(c / c.shift(4).clip(lower=eps))
    lr14 = np.log(c / c.shift(14).clip(lower=eps))

    hl_range = (h - l) / c.clip(lower=eps)
    co_return = (c - o) / o.clip(lower=eps)

    sma10 = c.rolling(10).mean()
    sma20 = c.rolling(20).mean()
    sma50 = c.rolling(50).mean()
    dist_sma10 = (c / sma10.clip(lower=eps)) - 1.0
    dist_sma20 = (c / sma20.clip(lower=eps)) - 1.0
    dist_sma50 = (c / sma50.clip(lower=eps)) - 1.0

    ema12 = c.ewm(span=12, adjust=False).mean()
    ema26 = c.ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    macd_sig = macd.ewm(span=9, adjust=False).mean()
    macd_diff_pct = (macd - macd_sig) / c.clip(lower=eps)

    delta = c.diff()
    gain = delta.clip(lower=0.0).ewm(alpha=1.0 / 14.0, min_periods=14, adjust=False).mean()
    loss = (-delta.clip(upper=0.0)).ewm(alpha=1.0 / 14.0, min_periods=14, adjust=False).mean()
    rs = gain / loss.replace(0.0, np.nan)
    rsi_14 = (100.0 - (100.0 / (1.0 + rs))).fillna(50.0) / 100.0

    std20 = c.rolling(20).std().fillna(0.0)
    bb_up = sma20 + 2.0 * std20
    bb_lo = sma20 - 2.0 * std20
    bb_pct = ((c - bb_lo) / (bb_up - bb_lo).clip(lower=eps)).clip(-0.5, 1.5)

    vol_sma20 = v.rolling(20).mean().clip(lower=eps)
    vol_ratio = np.log1p(v / vol_sma20)

    cols = [
        "h1_ret_1",
        "h1_ret_4",
        "h1_ret_14",
        "h1_hl_range",
        "h1_co_return",
        "h1_dist_sma10",
        "h1_dist_sma20",
        "h1_dist_sma50",
        "h1_macd_diff_pct",
        "h1_rsi_14",
        "h1_bb_pct",
        "h1_vol_ratio",
    ]
    out = pd.DataFrame(
        {
            "h1_ret_1": lr1,
            "h1_ret_4": lr4,
            "h1_ret_14": lr14,
            "h1_hl_range": hl_range,
            "h1_co_return": co_return,
            "h1_dist_sma10": dist_sma10,
            "h1_dist_sma20": dist_sma20,
            "h1_dist_sma50": dist_sma50,
            "h1_macd_diff_pct": macd_diff_pct,
            "h1_rsi_14": rsi_14,
            "h1_bb_pct": bb_pct,
            "h1_vol_ratio": vol_ratio,
        },
        index=df_1h.index,
    )
    return out, cols


def compute_intraday_mtf_features(df_1h: pd.DataFrame) -> tuple[pd.DataFrame, list[str], list[str]]:
    """
    Build strictly causal rolling 4-bar synthetic H4 candles aligned at every completed 1H bar:
      - H4_curr[t]: Open=Open[t-3], High=max(High[t-3..t]), Low=min(Low[t-3..t]), Close=Close[t]
      - H4_prev[t]: Open=Open[t-7], High=max(High[t-7..t-4]), Low=min(Low[t-7..t-4]), Close=Close[t-4]

    Also computes 1H candlestick context pack and `is_same_day_next` flag separating pure
    same-day next-1H transitions from overnight (15:30 -> 09:30) gaps.
    """
    raw = df_1h.sort_index().copy()
    o = raw["Open"].astype(float)
    h = raw["High"].astype(float)
    l = raw["Low"].astype(float)
    c = raw["Close"].astype(float)
    v = raw["Volume"].astype(float)

    # Causal rolling 4-bar synthetic H4 candles (non-overlapping curr vs prev)
    h4_o = o.shift(3)
    h4_h = h.rolling(4, min_periods=4).max()
    h4_l = l.rolling(4, min_periods=4).min()
    h4_c = c
    h4_v = v.rolling(4, min_periods=4).sum()

    h4_po = h4_o.shift(4)
    h4_ph = h4_h.shift(4)
    h4_pl = h4_l.shift(4)
    h4_pc = h4_c.shift(4)

    h4_eng = pd.Series(
        detect_engulfing(
            h4_o.to_numpy(),
            h4_h.to_numpy(),
            h4_l.to_numpy(),
            h4_c.to_numpy(),
            h4_po.to_numpy(),
            h4_ph.to_numpy(),
            h4_pl.to_numpy(),
            h4_pc.to_numpy(),
        ),
        index=raw.index,
    )

    eps = 1e-8
    h4_rng = (h4_h - h4_l).clip(lower=eps)
    h4_body = (h4_c - h4_o).abs()
    h4_upper = h4_h - np.maximum(h4_o, h4_c)
    h4_lower = np.minimum(h4_o, h4_c) - h4_l
    h4_cpos = ((h4_c - h4_l) / h4_rng).clip(0.0, 1.0)
    h4_body_safe = h4_body.clip(lower=0.05 * h4_rng)

    ema20_1h = c.ewm(span=20, adjust=False, min_periods=1).mean()
    h4_trend = pd.Series(np.where(h4_c >= ema20_1h, 1.0, -1.0), index=raw.index)
    h4_prior_dn = h4_pc < ema20_1h.shift(4).fillna(ema20_1h)
    h4_prior_up = h4_pc > ema20_1h.shift(4).fillna(ema20_1h)

    h4_pinbar = pd.Series(0.0, index=raw.index)
    h4_pinbar[
        (h4_lower >= 2.0 * h4_body_safe)
        & (h4_upper <= 0.6 * h4_body_safe)
        & (h4_cpos >= 0.55)
        & h4_prior_dn
    ] = 1.0
    h4_pinbar[
        (h4_upper >= 2.0 * h4_body_safe)
        & (h4_lower <= 0.6 * h4_body_safe)
        & (h4_cpos <= 0.45)
        & h4_prior_up
    ] = -1.0

    h1_rules = compute_candlestick_features(raw, prefix="h1_", pivot_k=3, tol_pct=0.0035)
    h1_base, base_cols = compute_intraday_1h_base_indicators(raw)

    sr_sup = h1_rules["h1_sr_support_bounce"]
    sr_res = h1_rules["h1_sr_resist_reject"]
    sbr_rbs = h1_rules["h1_sbr_rbs_flip_sig"]
    tl_sig = h1_rules["h1_trendline_sig"]
    sr_score = h1_rules["h1_sr_structural_score"]
    has_sr = h1_rules["h1_has_sr_signal"]

    mtf_eng_align = (
        h4_eng
        + 0.50 * h1_rules["h1_engulfing_sig"]
        + 0.25 * h1_rules["h1_pinbar_sig"]
        + 0.20 * h1_rules["h1_inside_bo_sig"]
        + 0.35 * sr_score
    ).clip(-1.5, 1.5)

    has_mtf_pattern = (
        (h4_eng != 0.0)
        | (h4_pinbar != 0.0)
        | (h1_rules["h1_engulfing_sig"] != 0.0)
        | (h1_rules["h1_pinbar_sig"] != 0.0)
        | (h1_rules["h1_inside_bo_sig"] != 0.0)
        | (has_sr > 0.0)
    ).astype(np.float64)

    bar_dates = pd.Series(pd.DatetimeIndex(raw.index).date, index=raw.index)
    is_same_day_next = (bar_dates.shift(-1) == bar_dates).fillna(False).astype(int)

    out = raw[["Open", "High", "Low", "Close", "Volume"]].copy()
    out = out.join(h1_base, how="left").join(h1_rules, how="left")
    out["h4_open"] = h4_o
    out["h4_high"] = h4_h
    out["h4_low"] = h4_l
    out["h4_close"] = h4_c
    out["h4_volume"] = h4_v
    out["h4_engulfing_sig"] = h4_eng
    out["h4_pinbar_sig"] = h4_pinbar
    out["h4_trend"] = h4_trend
    out["sr_support_bounce"] = sr_sup
    out["sr_resist_reject"] = sr_res
    out["sbr_rbs_flip_sig"] = sbr_rbs
    out["trendline_sig"] = tl_sig
    out["sr_structural_score"] = sr_score
    out["has_sr_signal"] = has_sr
    out["support_level"] = h1_rules["h1_support_level"]
    out["resistance_level"] = h1_rules["h1_resistance_level"]
    out["rbs_level"] = h1_rules["h1_rbs_level"]
    out["sbr_level"] = h1_rules["h1_sbr_level"]
    out["trendline_sup_level"] = h1_rules["h1_trendline_sup_level"]
    out["trendline_res_level"] = h1_rules["h1_trendline_res_level"]
    out["mtf_engulfing_align"] = mtf_eng_align
    out["has_mtf_pattern"] = has_mtf_pattern
    out["is_same_day_next"] = is_same_day_next

    need = base_cols + MTF_RULE_FEATURES + ["h4_open", "h4_high", "h4_low", "h4_close"]
    out = out.replace([np.inf, -np.inf], np.nan).dropna(subset=need).copy()
    return out, base_cols, list(MTF_RULE_FEATURES)


def describe_latest_pattern(rule_df: pd.DataFrame, mode: str = "daily") -> dict[str, Any]:
    """Return human-readable summary of the latest bar's detected candlestick/MTF pattern."""
    if rule_df is None or len(rule_df) == 0:
        return {"has_pattern": False, "label": "NO DATA", "color": "#888888", "score": 0.0, "details": []}

    row = rule_df.iloc[-1]
    tags: list[str] = []
    score = 0.0

    if mode == "mtf":
        h4e = float(row.get("h4_engulfing_sig", 0.0))
        h4p = float(row.get("h4_pinbar_sig", 0.0))
        h1e = float(row.get("h1_engulfing_sig", 0.0))
        h1p = float(row.get("h1_pinbar_sig", 0.0))
        h1i = float(row.get("h1_inside_bo_sig", 0.0))
        vs = float(row.get("h1_vol_surge", 0.0))
        sr_sup = float(row.get("sr_support_bounce", row.get("h1_sr_support_bounce", 0.0)))
        sr_res = float(row.get("sr_resist_reject", row.get("h1_sr_resist_reject", 0.0)))
        sbr_rbs = float(row.get("sbr_rbs_flip_sig", row.get("h1_sbr_rbs_flip_sig", 0.0)))
        tl = float(row.get("trendline_sig", row.get("h1_trendline_sig", 0.0)))
        score = float(row.get("mtf_engulfing_align", 0.0))
        if h4e > 0:
            tags.append("H4 BULLISH ENGULFING")
        elif h4e < 0:
            tags.append("H4 BEARISH ENGULFING")
        if h4p > 0:
            tags.append("H4 HAMMER")
        elif h4p < 0:
            tags.append("H4 SHOOTING STAR")
        if h1e > 0:
            tags.append("1H BULL ENGULF")
        elif h1e < 0:
            tags.append("1H BEAR ENGULF")
        if h1p > 0:
            tags.append("1H HAMMER")
        elif h1p < 0:
            tags.append("1H SHOOTING STAR")
        if h1i > 0:
            tags.append("1H INSIDE-BAR BO+")
        elif h1i < 0:
            tags.append("1H INSIDE-BAR BO-")
        if sbr_rbs > 0:
            tags.append("RBS SUPPORT FLIP")
        elif sbr_rbs < 0:
            tags.append("SBR RESISTANCE FLIP")
        if sr_sup > 0 and sbr_rbs <= 0:
            tags.append("SUPPORT BOUNCE")
        if sr_res < 0 and sbr_rbs >= 0:
            tags.append("RESISTANCE REJECT")
        if tl > 0:
            tags.append("RISING TRENDLINE")
        elif tl < 0:
            tags.append("FALLING TRENDLINE")
        if tags and vs >= 1.0:
            tags.append("VOL SURGE")
    else:
        eng = float(row.get("engulfing_sig", 0.0))
        pin = float(row.get("pinbar_sig", 0.0))
        ins = float(row.get("inside_bo_sig", 0.0))
        vs = float(row.get("vol_surge", 0.0))
        bb = float(row.get("bb_zone", 0.0))
        sr_sup = float(row.get("sr_support_bounce", 0.0))
        sr_res = float(row.get("sr_resist_reject", 0.0))
        sbr_rbs = float(row.get("sbr_rbs_flip_sig", 0.0))
        tl = float(row.get("trendline_sig", 0.0))
        score = float(row.get("pattern_score_raw", 0.0))
        if eng > 0:
            tags.append("BULLISH ENGULFING")
        elif eng < 0:
            tags.append("BEARISH ENGULFING")
        if pin > 0:
            tags.append("HAMMER PIN BAR")
        elif pin < 0:
            tags.append("SHOOTING STAR")
        if ins > 0:
            tags.append("INSIDE-BAR BREAKOUT+")
        elif ins < 0:
            tags.append("INSIDE-BAR BREAKOUT-")
        if sbr_rbs > 0:
            tags.append("RBS SUPPORT FLIP")
        elif sbr_rbs < 0:
            tags.append("SBR RESISTANCE FLIP")
        if sr_sup > 0 and sbr_rbs <= 0:
            tags.append("SUPPORT BOUNCE")
        if sr_res < 0 and sbr_rbs >= 0:
            tags.append("RESISTANCE REJECT")
        if tl > 0:
            tags.append("RISING TRENDLINE")
        elif tl < 0:
            tags.append("FALLING TRENDLINE")
        if tags and vs >= 1.0:
            tags.append("VOL SURGE")
        if tags and bb > 0:
            tags.append("BB SUPPORT")
        elif tags and bb < 0:
            tags.append("BB RESIST")

    has_pat = bool(
        float(row.get("has_mtf_pattern" if mode == "mtf" else "has_pattern", 0.0)) > 0.0
    )
    if not has_pat or not tags:
        return {
            "has_pattern": False,
            "label": "NONE (BASELINE LSTM FALLBACK)",
            "color": "#00bfff",
            "score": 0.0,
            "details": [],
        }
    color = "#00e676" if score > 0 else ("#ff3333" if score < 0 else "#ffd600")
    return {
        "has_pattern": True,
        "label": " + ".join(tags),
        "color": color,
        "score": round(score, 3),
        "details": tags,
    }


def fetch_intraday_1h_ohlcv(
    ticker: str = "AAPL",
    period: str = "730d",
    cache_path: Path | str | None = DEFAULT_1H_CACHE_PATH,
    force_refresh: bool = False,
) -> dict[str, Any]:
    """
    Fetch regular-session (09:30-16:00 ET) 1H OHLCV bars via yfinance (up to 730d).
    Caches cleanly to `AAPL_1h_730d.csv` and falls back gracefully to cache if offline.
    """
    cpath = Path(cache_path) if cache_path is not None else DEFAULT_1H_CACHE_PATH
    if not force_refresh and cpath.exists():
        try:
            cached = pd.read_csv(cpath, index_col=0, parse_dates=True)
            cached = cached[["Open", "High", "Low", "Close", "Volume"]].astype(float).dropna().sort_index()
            if len(cached) >= 200:
                return {
                    "df": cached,
                    "source": "cache",
                    "is_live": False,
                    "n_bars": int(len(cached)),
                    "date_min": str(cached.index.min()),
                    "date_max": str(cached.index.max()),
                    "error": None,
                }
        except Exception:
            pass

    err_msg = None
    try:
        import yfinance as yf

        raw = yf.download(
            ticker,
            period=period,
            interval="1h",
            prepost=False,
            auto_adjust=True,
            progress=False,
        )
        if raw is not None and len(raw) > 0:
            if isinstance(raw.columns, pd.MultiIndex):
                raw.columns = [c[0] for c in raw.columns]
            df = raw[["Open", "High", "Low", "Close", "Volume"]].astype(float).dropna().copy()
            idx = pd.DatetimeIndex(df.index)
            if idx.tz is not None:
                idx = idx.tz_convert("America/New_York").tz_localize(None)
            df.index = idx
            df.index.name = "Datetime"
            # Keep strictly regular US session bars (09:30 <= t < 16:00 ET)
            mins = df.index.hour * 60 + df.index.minute
            df = df[(mins >= 9 * 60 + 30) & (mins < 16 * 60)].sort_index()
            df = df[~df.index.duplicated(keep="last")]
            df = df[(df["High"] >= df["Low"]) & (df["Close"] > 0) & (df["Open"] > 0)]
            if len(df) >= 200:
                cpath.parent.mkdir(parents=True, exist_ok=True)
                df.to_csv(cpath)
                return {
                    "df": df,
                    "source": "yfinance",
                    "is_live": True,
                    "n_bars": int(len(df)),
                    "date_min": str(df.index.min()),
                    "date_max": str(df.index.max()),
                    "error": None,
                }
        err_msg = "yfinance returned empty/short 1h dataframe"
    except Exception as exc:
        err_msg = str(exc)

    if cpath.exists():
        try:
            cached = pd.read_csv(cpath, index_col=0, parse_dates=True)
            cached = cached[["Open", "High", "Low", "Close", "Volume"]].astype(float).dropna().sort_index()
            return {
                "df": cached,
                "source": "cache_fallback",
                "is_live": False,
                "n_bars": int(len(cached)),
                "date_min": str(cached.index.min()),
                "date_max": str(cached.index.max()),
                "error": err_msg,
            }
        except Exception:
            pass

    return {
        "df": pd.DataFrame(columns=["Open", "High", "Low", "Close", "Volume"]),
        "source": "unavailable",
        "is_live": False,
        "n_bars": 0,
        "date_min": None,
        "date_max": None,
        "error": err_msg,
    }
