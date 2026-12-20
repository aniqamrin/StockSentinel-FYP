"""
StockSentinel — Causal Candlestick, Volatility-Envelope Channel, Price Action & MTF Rule Engine
----------------------------------------------------------------------------------
Implements strictly causal deterministic price-action, Bollinger–LWMA Volatility-Envelope
& Dynamic Channel, and market-structure detectors for:
  - Option A (Daily T+1): stock-gap-aware Engulfing + Hammer/Shooting Star +
    Inside-Bar Breakout + Volume Surge (>= 1.2x SMA20) + EMA20 Trend + BB Zone +
    Causal Support/Resistance, SBR/RBS role-flip zones, Pivot Trendlines +
    Bollinger–LWMA Volatility-Envelope Framework (BB(20,2), LWMA 5/10 High/Low, EMA 50,
    Overextension, Mean-Reversion Checkpoint, Momentum Depletion, Mid-Envelope Cross,
    Outer-Band Breakout, Pullback Re-Entry, Weekly/Monthly Cascaded MTF Alignment) +
    Price Action (Fair Value Gaps, BOS/CHoCH, Liquidity Sweeps).
  - Option B (Intraday 4H -> 1H & 4H -> H4 MTF): causal rolling 4-bar synthetic H4
    candles, non-overlapping phase-strided H4 Envelope, 1H Envelope + Price Action + SR/SBR/RBS/
    Trendlines, and same-day vs overnight gap separation.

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
    "env_pullback_reentry_sig",
    "env_mid_cross_sig",
    "env_band_breakout_sig",
    "env_momentum_depletion_sig",
    "env_overextension_sig",
    "env_ema50_regime",
    "w1_env_bias",
    "mn_env_bias",
    "env_mtf_align_sig",
    "fvg_fill_sig",
    "bos_choch_sig",
    "liq_sweep_sig",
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
    "h4_env_pullback_reentry_sig",
    "h4_env_mid_cross_sig",
    "h4_env_band_breakout_sig",
    "h4_env_ema50_regime",
    "h1_env_pullback_reentry_sig",
    "h1_env_momentum_depletion_sig",
    "h1_env_overextension_sig",
    "h4_h1_env_mtf_align",
    "h1_fvg_fill_sig",
    "h1_bos_choch_sig",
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


def _lwma(arr_or_series: np.ndarray | pd.Series, period: int) -> np.ndarray:
    """Strictly causal Linear Weighted Moving Average (LWMA) matching MT4/TradingView."""
    x = np.asarray(arr_or_series, dtype=np.float64)
    n = len(x)
    p = max(1, int(period))
    out = np.full(n, np.nan, dtype=np.float64)
    if n == 0:
        return out
    weights = np.arange(1, p + 1, dtype=np.float64)
    for t in range(n):
        w_len = min(t + 1, p)
        seg = x[t - w_len + 1 : t + 1]
        if np.all(np.isfinite(seg)):
            w = weights[:w_len]
            out[t] = float(np.dot(seg, w) / np.sum(w))
    return out


def _causal_atr(h: np.ndarray, l: np.ndarray, c: np.ndarray, period: int = 14) -> np.ndarray:
    """Strictly causal ATR(period) using rolling mean of True Range."""
    n = len(c)
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    pc = np.roll(c, 1)
    pc[0] = c[0]
    tr = np.maximum(h - l, np.maximum(np.abs(h - pc), np.abs(l - pc)))
    return pd.Series(tr).rolling(max(1, int(period)), min_periods=1).mean().to_numpy(dtype=np.float64)


def compute_envelope_channel_features(
    df: pd.DataFrame,
    prefix: str = "",
    atr_window: int = 14,
    reentry_window: int = 10,
) -> pd.DataFrame:
    """
    Strictly causal Bollinger–LWMA Volatility-Envelope & Dynamic Channel lifecycle detector.

    Indicators (100% causal, bars <= t only):
      - Bollinger Bands (20, 2, ddof=0): bb_top, bb_mid, bb_low, bb_width, bb_expanding, bb_flat
      - LWMA 5/10 High & Low: ma5_high, ma10_high, ma5_low, ma10_low
      - EMA 50 macro regime filter & confluence: ema50, env_ema50_regime

    Lifecycle setups:
      - env_overextension_sig      (-1, 0, +1): LWMA(5) High/Low outside BB(20,2) + rejection
      - env_mean_reversion_hit     (-1, 0, +1): reversion checkpoint to opposite LWMA or Mid BB
      - env_momentum_depletion_sig (-1, 0, +1): failed outer-band retest post-overextension
      - env_mid_cross_sig          (-1, 0, +1): directional close across Mid BB + LWMA(5/10)
      - env_band_breakout_sig      (-1, 0, +1): momentum close outside outer BB while expanding
      - env_pullback_reentry_sig   ([-1, +1]) : pullback to LWMA(5/10) Low (Long) / High (Short)
    """
    n = len(df)
    if n == 0:
        cols = [
            "bb_top", "bb_mid", "bb_low", "bb_width", "bb_expanding", "bb_flat",
            "ma5_high", "ma10_high", "ma5_low", "ma10_low", "ema50", "env_ema50_regime",
            "env_overextension_sig", "env_mean_reversion_hit", "env_momentum_depletion_sig", "env_mid_cross_sig",
            "env_band_breakout_sig", "env_pullback_reentry_sig", "env_active_bias", "env_score", "has_env_signal",
        ]
        return pd.DataFrame({f"{prefix}{col}": np.zeros(0, dtype=np.float64) for col in cols}, index=df.index)

    o = df["Open"].astype(float).to_numpy(dtype=np.float64)
    h = df["High"].astype(float).to_numpy(dtype=np.float64)
    l = df["Low"].astype(float).to_numpy(dtype=np.float64)
    c = df["Close"].astype(float).to_numpy(dtype=np.float64)
    eps = 1e-8

    c_ser = pd.Series(c)
    bb_mid = c_ser.rolling(20, min_periods=1).mean().to_numpy(dtype=np.float64)
    bb_std = c_ser.rolling(20, min_periods=1).std(ddof=0).fillna(0.0).to_numpy(dtype=np.float64)
    bb_top = bb_mid + 2.0 * bb_std
    bb_low = bb_mid - 2.0 * bb_std
    bb_width = (bb_top - bb_low) / np.maximum(bb_mid, eps)

    bbw_ser = pd.Series(bb_width)
    bbw_sma10 = bbw_ser.rolling(10, min_periods=1).mean().to_numpy(dtype=np.float64)
    bbw_sma20 = bbw_ser.rolling(20, min_periods=1).mean().to_numpy(dtype=np.float64)
    bbw_prev = np.roll(bb_width, 1)
    bbw_prev[0] = bb_width[0]
    atr14 = _causal_atr(h, l, c, period=atr_window)
    mid_prev3 = pd.Series(bb_mid).shift(3).bfill().to_numpy(dtype=np.float64)

    bb_expanding = ((bb_width > bbw_prev) & (bb_width > bbw_sma10)).astype(np.float64)
    bb_flat = ((bb_width <= 1.05 * bbw_sma20) & (np.abs(bb_mid - mid_prev3) <= 0.35 * np.maximum(atr14, eps))).astype(np.float64)

    ma5_high = _lwma(h, 5)
    ma10_high = _lwma(h, 10)
    ma5_low = _lwma(l, 5)
    ma10_low = _lwma(l, 10)
    ema50 = c_ser.ewm(span=50, adjust=False, min_periods=1).mean().to_numpy(dtype=np.float64)

    env_ema50_regime = np.zeros(n, dtype=np.float64)
    env_ema50_regime[(c > ema50) & (bb_mid >= ema50)] = 1.0
    env_ema50_regime[(c < ema50) & (bb_mid <= ema50)] = -1.0

    env_overextension_sig = np.zeros(n, dtype=np.float64)
    env_mean_reversion_hit = np.zeros(n, dtype=np.float64)
    env_momentum_depletion_sig = np.zeros(n, dtype=np.float64)
    env_mid_cross_sig = np.zeros(n, dtype=np.float64)
    env_band_breakout_sig = np.zeros(n, dtype=np.float64)
    env_pullback_reentry_sig = np.zeros(n, dtype=np.float64)
    env_active_bias = np.zeros(n, dtype=np.float64)

    # Strictly causal state trackers
    last_ma_out_top = -999
    last_ma_out_low = -999
    ext_sell_bar = -999
    ext_sell_body_hi = np.nan
    ext_sell_tpw = False
    ext_buy_bar = -999
    ext_buy_body_lo = np.nan
    ext_buy_tpw = False

    active_bias = 0
    bias_strength = 0.0
    bias_bar = -999

    for t in range(n):
        ot, ht, lt, ct = o[t], h[t], l[t], c[t]
        if not (np.isfinite(ot) and np.isfinite(ht) and np.isfinite(lt) and np.isfinite(ct) and ct > 0.0):
            continue
        if t < 5:
            continue

        tau = 0.20 * max(atr14[t], eps)
        rng = max(ht - lt, eps)
        cpos = (ct - lt) / rng
        bull_react = (ct > ot and cpos >= 0.50) or (cpos >= 0.65)
        bear_react = (ct < ot and cpos <= 0.50) or (cpos <= 0.35)

        m5h, m10h = ma5_high[t], ma10_high[t]
        m5l, m10l = ma5_low[t], ma10_low[t]
        top_t, mid_t, low_t = bb_top[t], bb_mid[t], bb_low[t]
        e50_t = ema50[t]

        # 1. Track MA5 poking outside Outer BB
        if m5h > top_t:
            last_ma_out_top = t
            body_hi = max(ot, ct)
            if ext_sell_bar < t - 3 or not np.isfinite(ext_sell_body_hi):
                ext_sell_body_hi = body_hi
            else:
                ext_sell_body_hi = max(ext_sell_body_hi, body_hi)
        if m5l < low_t:
            last_ma_out_low = t
            body_lo = min(ot, ct)
            if ext_buy_bar < t - 3 or not np.isfinite(ext_buy_body_lo):
                ext_buy_body_lo = body_lo
            else:
                ext_buy_body_lo = min(ext_buy_body_lo, body_lo)

        # 2. Volatility-Band Overextension (rejection/retest after LWMA5 excursion)
        ext_sell_now = False
        if 0 <= (t - last_ma_out_top) <= 3:
            if (ct < top_t and ct < ot) or (
                ext_sell_bar >= t - 2 and ht >= m5h - tau and ct < top_t and bear_react
            ):
                ext_sell_now = True
                if ext_sell_bar < t - 3:
                    ext_sell_tpw = False
                ext_sell_bar = t
                if not np.isfinite(ext_sell_body_hi):
                    ext_sell_body_hi = max(ot, ct)

        ext_buy_now = False
        if 0 <= (t - last_ma_out_low) <= 3:
            if (ct > low_t and ct > ot) or (
                ext_buy_bar >= t - 2 and lt <= m5l + tau and ct > low_t and bull_react
            ):
                ext_buy_now = True
                if ext_buy_bar < t - 3:
                    ext_buy_tpw = False
                ext_buy_bar = t
                if not np.isfinite(ext_buy_body_lo):
                    ext_buy_body_lo = min(ot, ct)

        if ext_buy_now and not ext_sell_now:
            env_overextension_sig[t] = 1.0
        elif ext_sell_now and not ext_buy_now:
            env_overextension_sig[t] = -1.0

        # 3. Mean-Reversion Pullback Checkpoint (opposite LWMA5/10 or Mid BB)
        if 1 <= (t - ext_sell_bar) <= 8 and not ext_sell_tpw:
            if lt <= max(m5l, m10l, mid_t) + tau:
                ext_sell_tpw = True
                env_mean_reversion_hit[t] = -1.0
        if 1 <= (t - ext_buy_bar) <= 8 and not ext_buy_tpw:
            if ht >= min(m5h, m10h, mid_t) - tau:
                ext_buy_tpw = True
                env_mean_reversion_hit[t] = 1.0

        # 4. Outer-Band Momentum Breakout (close outside BB(20,2) with expanding bandwidth)
        band_bo_bull = (ct > top_t) and (ct > ot) and (bb_width[t] >= bbw_prev[t])
        band_bo_bear = (ct < low_t) and (ct < ot) and (bb_width[t] >= bbw_prev[t])
        if band_bo_bull:
            env_band_breakout_sig[t] = 1.0
            ext_sell_bar = -999
            ext_sell_tpw = False
        elif band_bo_bear:
            env_band_breakout_sig[t] = -1.0
            ext_buy_bar = -999
            ext_buy_tpw = False

        # 5. Mid-Envelope Directional Cross (close across Mid BB + LWMA5/10)
        mid_cross_bull = (
            (ct > ot)
            and (ct > mid_t)
            and (ct > m5h)
            and (ct > m10h)
            and ((ot <= mid_t) or (c[t - 1] <= bb_mid[t - 1]))
        )
        mid_cross_bear = (
            (ct < ot)
            and (ct < mid_t)
            and (ct < m5l)
            and (ct < m10l)
            and ((ot >= mid_t) or (c[t - 1] >= bb_mid[t - 1]))
        )
        if mid_cross_bull:
            env_mid_cross_sig[t] = 1.0
        elif mid_cross_bear:
            env_mid_cross_sig[t] = -1.0

        # 6. Post-Extension Momentum Depletion (fails to close outside outer BB)
        dep_sell = (
            ext_sell_tpw
            and 2 <= (t - ext_sell_bar) <= 12
            and not band_bo_bull
            and ht >= max(m5h, m10h) - tau
            and ct < top_t
            and max(ot, ct) <= ext_sell_body_hi + 0.15 * tau
            and bear_react
        )
        dep_buy = (
            ext_buy_tpw
            and 2 <= (t - ext_buy_bar) <= 12
            and not band_bo_bear
            and lt <= min(m5l, m10l) + tau
            and ct > low_t
            and min(ot, ct) >= ext_buy_body_lo - 0.15 * tau
            and bull_react
        )
        if dep_buy and not dep_sell:
            env_momentum_depletion_sig[t] = 1.0
        elif dep_sell and not dep_buy:
            env_momentum_depletion_sig[t] = -1.0

        # 7. Dynamic Channel Pullback Re-Entry (LWMA5/10 zone post-cross/breakout)
        bars_since = t - bias_bar
        if active_bias == 1 and 1 <= bars_since <= reentry_window and not (mid_cross_bear or band_bo_bear):
            z_hi = max(m5l, m10l)
            z_lo = min(m5l, m10l)
            if (
                lt <= z_hi + tau
                and ct >= min(z_lo, mid_t) - 0.5 * tau
                and ct >= mid_t - 0.5 * tau
                and bull_react
            ):
                zl_bonus = (abs(z_lo - e50_t) <= 1.2 * max(atr14[t], eps)) and (ct >= e50_t)
                env_pullback_reentry_sig[t] = 1.0 if zl_bonus else bias_strength
        elif active_bias == -1 and 1 <= bars_since <= reentry_window and not (mid_cross_bull or band_bo_bull):
            z_lo = min(m5h, m10h)
            z_hi = max(m5h, m10h)
            if (
                ht >= z_lo - tau
                and ct <= max(z_hi, mid_t) + 0.5 * tau
                and ct <= mid_t + 0.5 * tau
                and bear_react
            ):
                zl_bonus = (abs(z_hi - e50_t) <= 1.2 * max(atr14[t], eps)) and (ct <= e50_t)
                env_pullback_reentry_sig[t] = -1.0 if zl_bonus else -bias_strength

        # Update causal active_bias after evaluating bar t's pullback re-entry
        if band_bo_bull:
            active_bias, bias_strength, bias_bar = 1, 0.90, t
        elif mid_cross_bull:
            active_bias, bias_strength, bias_bar = 1, 0.75, t
        elif band_bo_bear:
            active_bias, bias_strength, bias_bar = -1, 0.90, t
        elif mid_cross_bear:
            active_bias, bias_strength, bias_bar = -1, 0.75, t
        elif (t - bias_bar) > reentry_window:
            active_bias, bias_strength = 0, 0.0

        env_active_bias[t] = float(active_bias) if active_bias != 0 else env_ema50_regime[t]

    env_score = np.clip(
        0.45 * env_pullback_reentry_sig
        + 0.25 * env_band_breakout_sig
        + 0.25 * env_mid_cross_sig
        + 0.18 * env_momentum_depletion_sig
        + 0.12 * env_overextension_sig,
        -1.0,
        1.0,
    )
    has_env_signal = (
        (env_pullback_reentry_sig != 0.0)
        | (env_mid_cross_sig != 0.0)
        | (env_band_breakout_sig != 0.0)
        | (env_momentum_depletion_sig != 0.0)
        | (env_overextension_sig != 0.0)
    ).astype(np.float64)

    return pd.DataFrame(
        {
            f"{prefix}bb_top": bb_top,
            f"{prefix}bb_mid": bb_mid,
            f"{prefix}bb_low": bb_low,
            f"{prefix}bb_width": bb_width,
            f"{prefix}bb_expanding": bb_expanding,
            f"{prefix}bb_flat": bb_flat,
            f"{prefix}ma5_high": ma5_high,
            f"{prefix}ma10_high": ma10_high,
            f"{prefix}ma5_low": ma5_low,
            f"{prefix}ma10_low": ma10_low,
            f"{prefix}ema50": ema50,
            f"{prefix}env_ema50_regime": env_ema50_regime,
            f"{prefix}env_overextension_sig": env_overextension_sig,
            f"{prefix}env_mean_reversion_hit": env_mean_reversion_hit,
            f"{prefix}env_momentum_depletion_sig": env_momentum_depletion_sig,
            f"{prefix}env_mid_cross_sig": env_mid_cross_sig,
            f"{prefix}env_band_breakout_sig": env_band_breakout_sig,
            f"{prefix}env_pullback_reentry_sig": env_pullback_reentry_sig,
            f"{prefix}env_active_bias": env_active_bias,
            f"{prefix}env_score": env_score,
            f"{prefix}has_env_signal": has_env_signal,
        },
        index=df.index,
    )


def compute_strided_htf_envelope(
    df: pd.DataFrame,
    stride: int,
    prefix: str,
    reentry_window: int = 8,
) -> pd.DataFrame:
    """
    Strictly causal, zero-lookahead synthetic Higher-Timeframe (HTF) Volatility-Envelope via
    phase-interleaved non-overlapping sub-series:
      - stride=4  -> synthetic H4 on 1H bars
      - stride=5  -> synthetic Weekly (W1) on Daily bars
      - stride=21 -> synthetic Monthly (MN) on Daily bars
    """
    n = len(df)
    s = max(1, int(stride))
    keep_cols = [
        "env_ema50_regime",
        "env_pullback_reentry_sig",
        "env_mid_cross_sig",
        "env_band_breakout_sig",
        "env_momentum_depletion_sig",
        "env_overextension_sig",
        "env_active_bias",
    ]
    out_arrs = {f"{prefix}{col}": np.zeros(n, dtype=np.float64) for col in keep_cols}
    if n < s:
        return pd.DataFrame(out_arrs, index=df.index)

    o = df["Open"].astype(float)
    h = df["High"].astype(float)
    l = df["Low"].astype(float)
    c = df["Close"].astype(float)

    syn_o = o.shift(s - 1).bfill()
    syn_h = h.rolling(s, min_periods=1).max()
    syn_l = l.rolling(s, min_periods=1).min()
    syn_c = c

    syn_df = pd.DataFrame(
        {"Open": syn_o, "High": syn_h, "Low": syn_l, "Close": syn_c},
        index=df.index,
    )

    for phase in range(s):
        idx = np.arange(phase, n, s, dtype=int)
        if len(idx) == 0:
            continue
        sub = syn_df.iloc[idx]
        sub_env = compute_envelope_channel_features(sub, prefix="", atr_window=14, reentry_window=reentry_window)
        for col in keep_cols:
            out_arrs[f"{prefix}{col}"][idx] = sub_env[col].to_numpy(dtype=np.float64)

    return pd.DataFrame(out_arrs, index=df.index)


def detect_price_action_structure(
    df: pd.DataFrame,
    pivot_k: int = 3,
    fvg_ttl: int = 40,
    sweep_lookback: int = 60,
) -> pd.DataFrame:
    """
    Strictly causal Price Action structure engine (zero lookahead, bars <= t only):
      1. fvg_fill_sig   (-1, 0, +1): Fair Value Gap (3-candle imbalance) mitigation bounce
      2. bos_choch_sig  (-1, -0.75, 0, +0.75, +1): Break of Structure / Change of Character
      3. liq_sweep_sig  (-1, 0, +1): Liquidity Sweep / Stop Hunt wick reclaiming prior swing
      4. pa_score       ([-1, +1]): composite bounded price-action score
      5. has_pa_signal  (0 or 1): strict sparse mask for actionable PA setups
    """
    n = len(df)
    fvg_fill_sig = np.zeros(n, dtype=np.float64)
    bos_choch_sig = np.zeros(n, dtype=np.float64)
    liq_sweep_sig = np.zeros(n, dtype=np.float64)

    if n == 0:
        return pd.DataFrame(
            {
                "fvg_fill_sig": fvg_fill_sig,
                "bos_choch_sig": bos_choch_sig,
                "liq_sweep_sig": liq_sweep_sig,
                "pa_score": np.zeros(0, dtype=np.float64),
                "has_pa_signal": np.zeros(0, dtype=np.float64),
            },
            index=df.index,
        )

    o = df["Open"].astype(float).to_numpy(dtype=np.float64)
    h = df["High"].astype(float).to_numpy(dtype=np.float64)
    l = df["Low"].astype(float).to_numpy(dtype=np.float64)
    c = df["Close"].astype(float).to_numpy(dtype=np.float64)
    atr14 = _causal_atr(h, l, c, period=14)
    k = max(1, int(pivot_k))
    eps = 1e-8

    active_fvgs: list[dict[str, Any]] = []
    pivot_highs: list[tuple[int, float]] = []
    pivot_lows: list[tuple[int, float]] = []
    ms_trend = 0
    last_sh_val = np.nan
    last_sh_broken = False
    last_sl_val = np.nan
    last_sl_broken = False

    for t in range(n):
        ot, ht, lt, ct = o[t], h[t], l[t], c[t]
        if not (np.isfinite(ot) and np.isfinite(ht) and np.isfinite(lt) and np.isfinite(ct) and ct > 0.0):
            continue

        rng = max(ht - lt, eps)
        cpos = (ct - lt) / rng
        upper_wick = ht - max(ot, ct)
        lower_wick = min(ot, ct) - lt
        bull_react = (ct > ot and cpos >= 0.50) or (cpos >= 0.65)
        bear_react = (ct < ot and cpos <= 0.50) or (cpos <= 0.35)

        # 1. Evaluate active FVGs created on bars <= t-1
        fvg_bull = False
        fvg_bear = False
        next_fvgs: list[dict[str, Any]] = []
        for g in active_fvgs:
            if (t - g["bar"]) > fvg_ttl:
                continue
            if g["dir"] == 1:
                if ct < g["lo"]:
                    continue
                if lt <= g["hi"] and ct >= g["lo"] and bull_react:
                    fvg_bull = True
                    continue
                next_fvgs.append(g)
            else:
                if ct > g["hi"]:
                    continue
                if ht >= g["lo"] and ct <= g["hi"] and bear_react:
                    fvg_bear = True
                    continue
                next_fvgs.append(g)
        active_fvgs = next_fvgs
        if fvg_bull and not fvg_bear:
            fvg_fill_sig[t] = 1.0
        elif fvg_bear and not fvg_bull:
            fvg_fill_sig[t] = -1.0

        # 2. Evaluate BOS / CHoCH against strictly prior confirmed swings (<= t-1)
        if np.isfinite(last_sh_val) and not last_sh_broken and ct > last_sh_val:
            if ms_trend == 1:
                bos_choch_sig[t] = 0.75
            else:
                bos_choch_sig[t] = 1.0
                ms_trend = 1
            last_sh_broken = True
        elif np.isfinite(last_sl_val) and not last_sl_broken and ct < last_sl_val:
            if ms_trend == -1:
                bos_choch_sig[t] = -0.75
            else:
                bos_choch_sig[t] = -1.0
                ms_trend = -1
            last_sl_broken = True

        # 3. Evaluate Liquidity Sweep / Stop Hunt wicks against prior swings (<= t-1)
        bull_sweep = False
        bear_sweep = False
        if lower_wick >= 0.40 * rng and cpos >= 0.55:
            for pb, pv in reversed(pivot_lows):
                if (t - pb) > sweep_lookback:
                    break
                if lt < pv and ct > pv:
                    bull_sweep = True
                    break
        if upper_wick >= 0.40 * rng and cpos <= 0.45:
            for pb, pv in reversed(pivot_highs):
                if (t - pb) > sweep_lookback:
                    break
                if ht > pv and ct < pv:
                    bear_sweep = True
                    break
        if bull_sweep and not bear_sweep:
            liq_sweep_sig[t] = 1.0
        elif bear_sweep and not bull_sweep:
            liq_sweep_sig[t] = -1.0

        # 4. Create new causal FVG at bar t using strictly [t-2, t-1, t]
        if t >= 2:
            min_gap = 0.25 * max(atr14[t], eps)
            if lt > h[t - 2] and (lt - h[t - 2]) >= min_gap and c[t - 1] > o[t - 1]:
                active_fvgs.append({"dir": 1, "lo": float(h[t - 2]), "hi": float(lt), "bar": t})
            elif ht < l[t - 2] and (l[t - 2] - ht) >= min_gap and c[t - 1] < o[t - 1]:
                active_fvgs.append({"dir": -1, "lo": float(ht), "hi": float(l[t - 2]), "bar": t})
            if len(active_fvgs) > 12:
                active_fvgs = active_fvgs[-12:]

        # 5. Strictly causal pivot confirmation at p = t - k using [p-k .. t]
        if t >= 2 * k:
            p = t - k
            win_h = h[p - k : t + 1]
            win_l = l[p - k : t + 1]
            if np.all(np.isfinite(win_h)) and np.all(np.isfinite(win_l)):
                if h[p] >= np.max(h[p - k : p]) and h[p] > np.max(h[p + 1 : t + 1]):
                    ph_val = float(h[p])
                    pivot_highs.append((p, ph_val))
                    if len(pivot_highs) > 10:
                        pivot_highs = pivot_highs[-10:]
                    last_sh_val = ph_val
                    last_sh_broken = False
                if l[p] <= np.min(l[p - k : p]) and l[p] < np.min(l[p + 1 : t + 1]):
                    pl_val = float(l[p])
                    pivot_lows.append((p, pl_val))
                    if len(pivot_lows) > 10:
                        pivot_lows = pivot_lows[-10:]
                    last_sl_val = pl_val
                    last_sl_broken = False

    pa_score = np.clip(0.35 * fvg_fill_sig + 0.35 * bos_choch_sig + 0.35 * liq_sweep_sig, -1.0, 1.0)
    has_pa_signal = (
        (fvg_fill_sig != 0.0) | (bos_choch_sig != 0.0) | (liq_sweep_sig != 0.0)
    ).astype(np.float64)
    return pd.DataFrame(
        {
            "fvg_fill_sig": fvg_fill_sig,
            "bos_choch_sig": bos_choch_sig,
            "liq_sweep_sig": liq_sweep_sig,
            "pa_score": pa_score,
            "has_pa_signal": has_pa_signal,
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

    # Bollinger–LWMA Volatility-Envelope (Daily + causal strided Weekly & Monthly HTF)
    env_df = compute_envelope_channel_features(df, prefix="", atr_window=14, reentry_window=10)
    env_reentry = env_df["env_pullback_reentry_sig"]
    env_cross = env_df["env_mid_cross_sig"]
    env_bo = env_df["env_band_breakout_sig"]
    env_dep = env_df["env_momentum_depletion_sig"]
    env_ovx = env_df["env_overextension_sig"]
    env_e50 = env_df["env_ema50_regime"]
    has_env = env_df["has_env_signal"]

    if prefix == "":
        w1_env = compute_strided_htf_envelope(df, stride=5, prefix="w1_", reentry_window=8)
        mn_env = compute_strided_htf_envelope(df, stride=21, prefix="mn_", reentry_window=6)
        w1_bias = w1_env["w1_env_active_bias"]
        mn_bias = mn_env["mn_env_active_bias"]
        w1_re = w1_env["w1_env_pullback_reentry_sig"]
    else:
        w1_bias = pd.Series(0.0, index=df.index)
        mn_bias = pd.Series(0.0, index=df.index)
        w1_re = pd.Series(0.0, index=df.index)

    # Cascaded Multi-Timeframe Envelope Alignment (MN/W1 -> D1)
    env_mtf_align = pd.Series(0.0, index=df.index)
    ltf_bull_trig = (env_reentry > 0.0) | (env_dep > 0.0) | (env_ovx > 0.0) | (env_cross > 0.0)
    ltf_bear_trig = (env_reentry < 0.0) | (env_dep < 0.0) | (env_ovx < 0.0) | (env_cross < 0.0)
    htf_bull_ctx = ((w1_re > 0.0) | (w1_bias > 0.0)) & (mn_bias >= 0.0)
    htf_bear_ctx = ((w1_re < 0.0) | (w1_bias < 0.0)) & (mn_bias <= 0.0)
    env_mtf_align[htf_bull_ctx & ltf_bull_trig] = 1.0
    env_mtf_align[htf_bear_ctx & ltf_bear_trig] = -1.0

    # Complementary Price Action (FVG, BOS/CHoCH, Liquidity Sweep)
    pa_df = detect_price_action_structure(df, pivot_k=pivot_k)
    fvg_sig = pa_df["fvg_fill_sig"]
    bos_sig = pa_df["bos_choch_sig"]
    liq_sig = pa_df["liq_sweep_sig"]
    pa_score = pa_df["pa_score"]
    has_pa = pa_df["has_pa_signal"]

    pa_agree = eng + pinbar + fvg_sig + liq_sig + sbr_rbs
    env_pa_confl = (
        env_reentry * (1.0 + 0.5 * (np.sign(pa_agree) == np.sign(env_reentry)).astype(np.float64))
    ).clip(-1.0, 1.0)

    pattern_score_raw = (
        0.28 * eng_vol_conf
        + 0.12 * pinbar
        + 0.10 * inside_bo
        + 0.22 * sr_score
        + 0.30 * env_df["env_score"]
        + 0.22 * pa_score
        + 0.18 * env_mtf_align
    ).clip(-1.0, 1.0)
    # CRITICAL ZERO-FALLBACK: trigger ONLY on discrete actionable setups (never always-on trend flags)
    has_pattern = (
        (eng != 0.0)
        | (pinbar != 0.0)
        | (inside_bo != 0.0)
        | (has_sr > 0.0)
        | (has_env > 0.0)
        | (env_mtf_align != 0.0)
        | (has_pa > 0.0)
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
            f"{prefix}bb_top": env_df["bb_top"],
            f"{prefix}bb_mid": env_df["bb_mid"],
            f"{prefix}bb_low": env_df["bb_low"],
            f"{prefix}ma5_high": env_df["ma5_high"],
            f"{prefix}ma10_high": env_df["ma10_high"],
            f"{prefix}ma5_low": env_df["ma5_low"],
            f"{prefix}ma10_low": env_df["ma10_low"],
            f"{prefix}ema50": env_df["ema50"],
            f"{prefix}env_pullback_reentry_sig": env_reentry,
            f"{prefix}env_mid_cross_sig": env_cross,
            f"{prefix}env_band_breakout_sig": env_bo,
            f"{prefix}env_momentum_depletion_sig": env_dep,
            f"{prefix}env_overextension_sig": env_ovx,
            f"{prefix}env_ema50_regime": env_e50,
            f"{prefix}w1_env_bias": w1_bias,
            f"{prefix}mn_env_bias": mn_bias,
            f"{prefix}env_mtf_align_sig": env_mtf_align,
            f"{prefix}env_score": env_df["env_score"],
            f"{prefix}has_env_signal": has_env,
            f"{prefix}fvg_fill_sig": fvg_sig,
            f"{prefix}bos_choch_sig": bos_sig,
            f"{prefix}liq_sweep_sig": liq_sig,
            f"{prefix}pa_score": pa_score,
            f"{prefix}has_pa_signal": has_pa,
            f"{prefix}env_pa_confl": env_pa_confl,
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
    h4_env = compute_strided_htf_envelope(raw, stride=4, prefix="h4_", reentry_window=8)

    sr_sup = h1_rules["h1_sr_support_bounce"]
    sr_res = h1_rules["h1_sr_resist_reject"]
    sbr_rbs = h1_rules["h1_sbr_rbs_flip_sig"]
    tl_sig = h1_rules["h1_trendline_sig"]
    sr_score = h1_rules["h1_sr_structural_score"]
    has_sr = h1_rules["h1_has_sr_signal"]

    h4_env_re = h4_env["h4_env_pullback_reentry_sig"]
    h4_env_cross = h4_env["h4_env_mid_cross_sig"]
    h4_env_bo = h4_env["h4_env_band_breakout_sig"]
    h4_env_e50 = h4_env["h4_env_ema50_regime"]
    h4_env_bias = h4_env["h4_env_active_bias"]

    h1_env_re = h1_rules["h1_env_pullback_reentry_sig"]
    h1_env_dep = h1_rules["h1_env_momentum_depletion_sig"]
    h1_env_ovx = h1_rules["h1_env_overextension_sig"]
    h1_env_cross = h1_rules["h1_env_mid_cross_sig"]
    h1_env_bo = h1_rules["h1_env_band_breakout_sig"]
    h1_pa_score = h1_rules["h1_pa_score"]
    has_h1_pa = h1_rules["h1_has_pa_signal"]

    # Cascaded Multi-Timeframe Envelope Alignment (H4 -> H1)
    h4_h1_code = pd.Series(0.0, index=raw.index)
    h4_bull_ctx = (h4_env_re > 0.0) | (h4_env_bo > 0.0) | (h4_env_cross > 0.0) | (h4_env_bias > 0.0)
    h4_bear_ctx = (h4_env_re < 0.0) | (h4_env_bo < 0.0) | (h4_env_cross < 0.0) | (h4_env_bias < 0.0)
    h1_bull_trig = (h1_env_re > 0.0) | (h1_env_dep > 0.0) | (h1_env_ovx > 0.0) | (h1_env_cross > 0.0)
    h1_bear_trig = (h1_env_re < 0.0) | (h1_env_dep < 0.0) | (h1_env_ovx < 0.0) | (h1_env_cross < 0.0)
    h4_h1_code[h4_bull_ctx & h1_bull_trig] = 1.0
    h4_h1_code[h4_bear_ctx & h1_bear_trig] = -1.0

    mtf_env_score = (
        0.40 * h4_env_re
        + 0.30 * h1_env_re
        + 0.25 * h4_h1_code
        + 0.20 * h4_env_bo
        + 0.20 * h4_env_cross
        + 0.15 * h1_env_dep
    ).clip(-1.0, 1.0)
    has_mtf_env = (
        (h4_env_re != 0.0)
        | (h4_env_cross != 0.0)
        | (h4_env_bo != 0.0)
        | (h1_env_re != 0.0)
        | (h1_env_dep != 0.0)
        | (h1_env_ovx != 0.0)
        | (h1_env_cross != 0.0)
        | (h1_env_bo != 0.0)
        | (h4_h1_code != 0.0)
    ).astype(np.float64)

    mtf_eng_align = (
        0.75 * h4_eng
        + 0.35 * h1_rules["h1_engulfing_sig"]
        + 0.18 * h1_rules["h1_pinbar_sig"]
        + 0.15 * h1_rules["h1_inside_bo_sig"]
        + 0.25 * sr_score
        + 0.40 * mtf_env_score
        + 0.25 * h1_pa_score
    ).clip(-1.5, 1.5)

    # CRITICAL ZERO-FALLBACK: trigger ONLY on discrete actionable setups
    has_mtf_pattern = (
        (h4_eng != 0.0)
        | (h4_pinbar != 0.0)
        | (h1_rules["h1_engulfing_sig"] != 0.0)
        | (h1_rules["h1_pinbar_sig"] != 0.0)
        | (h1_rules["h1_inside_bo_sig"] != 0.0)
        | (has_sr > 0.0)
        | (has_mtf_env > 0.0)
        | (has_h1_pa > 0.0)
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
    out["bb_top"] = h1_rules["h1_bb_top"]
    out["bb_mid"] = h1_rules["h1_bb_mid"]
    out["bb_low"] = h1_rules["h1_bb_low"]
    out["ma5_high"] = h1_rules["h1_ma5_high"]
    out["ma10_high"] = h1_rules["h1_ma10_high"]
    out["ma5_low"] = h1_rules["h1_ma5_low"]
    out["ma10_low"] = h1_rules["h1_ma10_low"]
    out["ema50"] = h1_rules["h1_ema50"]
    out["h4_env_pullback_reentry_sig"] = h4_env_re
    out["h4_env_mid_cross_sig"] = h4_env_cross
    out["h4_env_band_breakout_sig"] = h4_env_bo
    out["h4_env_ema50_regime"] = h4_env_e50
    out["h4_h1_env_mtf_align"] = h4_h1_code
    out["mtf_env_score"] = mtf_env_score
    out["has_mtf_env"] = has_mtf_env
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
        h4_re = float(row.get("h4_env_pullback_reentry_sig", 0.0))
        h1_re = float(row.get("h1_env_pullback_reentry_sig", 0.0))
        mtf_c = float(row.get("h4_h1_env_mtf_align", 0.0))
        h4_csm = float(row.get("h4_env_band_breakout_sig", 0.0))
        h4_csak = float(row.get("h4_env_mid_cross_sig", 0.0))
        h1_fvg = float(row.get("h1_fvg_fill_sig", 0.0))
        h1_bos = float(row.get("h1_bos_choch_sig", 0.0))
        h1_liq = float(row.get("h1_liq_sweep_sig", 0.0))
        if h4_re > 0:
            tags.append("H4 LWMA(5/10) BULL CHANNEL RE-ENTRY")
        elif h4_re < 0:
            tags.append("H4 LWMA(5/10) BEAR CHANNEL RE-ENTRY")
        if h1_re > 0:
            tags.append("1H LWMA(5/10) BULL CHANNEL RE-ENTRY")
        elif h1_re < 0:
            tags.append("1H LWMA(5/10) BEAR CHANNEL RE-ENTRY")
        if mtf_c > 0:
            tags.append("CASCADED MTF ENVELOPE ALIGN (BULL)")
        elif mtf_c < 0:
            tags.append("CASCADED MTF ENVELOPE ALIGN (BEAR)")
        if h4_csm > 0:
            tags.append("H4 OUTER-BAND MOMENTUM BREAKOUT+")
        elif h4_csm < 0:
            tags.append("H4 OUTER-BAND MOMENTUM BREAKOUT-")
        if h4_csak > 0:
            tags.append("H4 MID-ENVELOPE BULL CROSS")
        elif h4_csak < 0:
            tags.append("H4 MID-ENVELOPE BEAR CROSS")
        if h1_fvg > 0:
            tags.append("1H BULL FVG FILL")
        elif h1_fvg < 0:
            tags.append("1H BEAR FVG FILL")
        if h1_bos >= 1.0:
            tags.append("1H BULL CHoCH")
        elif h1_bos > 0:
            tags.append("1H BULL BOS")
        elif h1_bos <= -1.0:
            tags.append("1H BEAR CHoCH")
        elif h1_bos < 0:
            tags.append("1H BEAR BOS")
        if h1_liq > 0:
            tags.append("1H BULL LIQ SWEEP")
        elif h1_liq < 0:
            tags.append("1H BEAR LIQ SWEEP")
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
        b_re = float(row.get("env_pullback_reentry_sig", 0.0))
        b_cross = float(row.get("env_mid_cross_sig", 0.0))
        b_bo = float(row.get("env_band_breakout_sig", 0.0))
        b_dep = float(row.get("env_momentum_depletion_sig", 0.0))
        b_ext = float(row.get("env_overextension_sig", 0.0))
        b_mtf = float(row.get("env_mtf_align_sig", 0.0))
        p_fvg = float(row.get("fvg_fill_sig", 0.0))
        p_bos = float(row.get("bos_choch_sig", 0.0))
        p_liq = float(row.get("liq_sweep_sig", 0.0))
        if b_re > 0:
            tags.append("LWMA(5/10) BULL CHANNEL RE-ENTRY")
        elif b_re < 0:
            tags.append("LWMA(5/10) BEAR CHANNEL RE-ENTRY")
        if b_cross > 0:
            tags.append("MID-ENVELOPE BULL CROSS")
        elif b_cross < 0:
            tags.append("MID-ENVELOPE BEAR CROSS")
        if b_bo > 0:
            tags.append("OUTER-BAND MOMENTUM BREAKOUT+")
        elif b_bo < 0:
            tags.append("OUTER-BAND MOMENTUM BREAKOUT-")
        if b_dep > 0:
            tags.append("POST-EXTENSION MOMENTUM DEPLETION+")
        elif b_dep < 0:
            tags.append("POST-EXTENSION MOMENTUM DEPLETION-")
        if b_ext > 0:
            tags.append("VOLATILITY-BAND OVEREXTENSION (BULL)")
        elif b_ext < 0:
            tags.append("VOLATILITY-BAND OVEREXTENSION (BEAR)")
        if b_mtf > 0:
            tags.append("CASCADED MTF ENVELOPE ALIGN (BULL)")
        elif b_mtf < 0:
            tags.append("CASCADED MTF ENVELOPE ALIGN (BEAR)")
        if p_fvg > 0:
            tags.append("BULL FVG FILL")
        elif p_fvg < 0:
            tags.append("BEAR FVG FILL")
        if p_bos >= 1.0:
            tags.append("BULL CHoCH")
        elif p_bos > 0:
            tags.append("BULL BOS")
        elif p_bos <= -1.0:
            tags.append("BEAR CHoCH")
        elif p_bos < 0:
            tags.append("BEAR BOS")
        if p_liq > 0:
            tags.append("BULL LIQ SWEEP")
        elif p_liq < 0:
            tags.append("BEAR LIQ SWEEP")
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
