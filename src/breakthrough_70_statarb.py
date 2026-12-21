"""
StockSentinel — Causal Statistical Arbitrage & Relative-Value Spread Mean-Reversion
----------------------------------------------------------------------------------
Evaluates strictly causal pairs trading / relative-value spread mean-reversion for
AAPL against QQQ and SPY (2015-2026, raw_data/prices/AAPL_ohlcv_extended.csv).

Anti-leakage guarantees:
  1. All rolling OLS hedge ratios (alpha, beta), residual standard deviations,
     z-scores, and meta-filter features use observations <= t exclusively.
     Verified programmatically via prefix-invariance checks inside main().
  2. Chronological expanding walk-forward splits enforce strict target purging
     with horizon = H between train->val and val->test boundaries.
  3. Every RobustScaler, threshold choice, ML classifier (LogisticRegression L2,
     HistGradientBoostingClassifier), and conviction cutoff is fitted strictly on
     train_idx / val_idx inside each fold. Never on test_idx.
  4. Reports BOTH full purged OOS metrics AND strictly non-overlapping cooldown
     trades (min_gap = H), alongside statistical tests vs 50% and vs base rates
     plus a Brownian/random-walk rolling-z-score mechanical reversion diagnostic.

Important target distinction (reported side by side for scientific honesty):
  - z_shrink        : |z[t+H]| < |z[t]|  (prompt Target A; note rolling-window
                      recentering creates a mechanical reversion base rate > 50%
                      even for a driftless random walk, explicitly quantified).
  - signed_spread   : sign(z[t]) * (spread[t+H] - spread[t]) < 0
                      (prompt Target B; still affected if spread uses moving
                      alpha[t+H], beta[t+H]).
  - fixed_hedge_rev : sign(z[t]) * ((y[t+H]-y[t]) - beta[t]*(x[t+H]-x[t])) < 0
                      (tradable constant-hedge-ratio spread P&L entered at close t;
                      random-walk null is exactly 50.0% regardless of |z[t]|).

Outputs:
  - results/breakthrough_70_statarb.json (verified finite JSON, allow_nan=False)
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
from scipy import stats
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, matthews_corrcoef, roc_auc_score
from sklearn.preprocessing import RobustScaler

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "raw_data" / "prices" / "AAPL_ohlcv_extended.csv"
OUT_JSON = ROOT / "results" / "breakthrough_70_statarb.json"

BENCHMARKS = ("QQQ", "SPY")
OLS_WINDOWS = (60, 120)
REL_WINDOWS = (20, 60)
HORIZONS = (3, 5, 10)
THRESHOLDS = (1.5, 2.0)
COST_BPS_RT = 10.0  # Conservative round-trip cost assumption (5 bps/leg x 2)
MIN_IDX = 150       # Warmup >= max(OLS_WINDOWS=120) + beta_stability(20) + buffer
INITIAL_TRAIN_VAL = 1000
TEST_STEP = 250
VAL_RATIO = 0.20
RANDOM_SEED = 42


# ===========================================================================
# Purged Chronological Walk-Forward Split Helper (zero-leakage enforced)
# ===========================================================================
def make_purged_walkforward_splits(
    n_rows: int,
    initial_train_val: int,
    test_step: int,
    horizon: int,
    val_ratio: float = 0.20,
    min_idx: int = 0,
    max_folds: int | None = None,
) -> list[dict[str, Any]]:
    """
    Build expanding chronological walk-forward folds with mandatory target purging.
    Enforces:
      - max(train_idx) + horizon <= min(val_idx)
      - max(val_idx)   + horizon <= min(test_idx)
      - max(test_idx)  + horizon <  n_rows
    """
    if horizon < 1:
        raise ValueError(f"horizon must be >= 1, got {horizon}")
    max_valid_t = n_rows - horizon - 1
    if max_valid_t <= initial_train_val + min_idx:
        raise ValueError(
            f"Not enough rows ({n_rows}) for initial_train_val={initial_train_val}, "
            f"horizon={horizon}, min_idx={min_idx}"
        )

    splits: list[dict[str, Any]] = []
    fold = 1
    cursor = min_idx + initial_train_val
    while cursor <= max_valid_t:
        test_end = min(cursor + test_step - 1, max_valid_t)
        if test_end - cursor + 1 < max(20, horizon):
            break

        total_pre = cursor - min_idx
        val_size = max(60, int(round(total_pre * val_ratio)))
        val_end = cursor - horizon
        val_start = val_end - val_size + 1
        train_end = val_start - horizon

        if train_end - min_idx + 1 < 200 or val_end - val_start + 1 < 40:
            cursor += test_step
            continue

        train_idx = np.arange(min_idx, train_end + 1, dtype=int)
        val_idx = np.arange(val_start, val_end + 1, dtype=int)
        test_idx = np.arange(cursor, test_end + 1, dtype=int)

        assert int(train_idx.max()) + horizon <= int(val_idx.min()), (
            f"Fold {fold} train->val leakage: {train_idx.max()}+{horizon} > {val_idx.min()}"
        )
        assert int(val_idx.max()) + horizon <= int(test_idx.min()), (
            f"Fold {fold} val->test leakage: {val_idx.max()}+{horizon} > {test_idx.min()}"
        )
        assert int(test_idx.max()) + horizon < n_rows, (
            f"Fold {fold} test OOB: {test_idx.max()}+{horizon} >= {n_rows}"
        )

        splits.append(
            {
                "fold": fold,
                "train_idx": train_idx,
                "val_idx": val_idx,
                "test_idx": test_idx,
                "purge_gap": int(horizon),
            }
        )
        fold += 1
        cursor += test_step
        if max_folds is not None and len(splits) >= max_folds:
            break

    return splits


# ===========================================================================
# Numerically Stable Causal Rolling OLS Helper
# ===========================================================================
def _causal_rolling_ols(
    y: np.ndarray,
    x: np.ndarray,
    window: int,
) -> dict[str, np.ndarray]:
    """
    Strictly causal rolling OLS: y_tau ~ alpha_t + beta_t * x_tau
    fitted over tau in [t - window + 1 .. t] for every t >= window - 1.

    Uses centered sliding windows for machine-precision stability and exact
    prefix invariance (zero forward dependencies).
    """
    n = len(y)
    alpha = np.full(n, np.nan, dtype=np.float64)
    beta = np.full(n, np.nan, dtype=np.float64)
    spread = np.full(n, np.nan, dtype=np.float64)
    resid_std = np.full(n, np.nan, dtype=np.float64)
    z_ols = np.full(n, np.nan, dtype=np.float64)
    r2 = np.full(n, np.nan, dtype=np.float64)
    ar1_phi = np.full(n, np.nan, dtype=np.float64)
    half_life = np.full(n, np.nan, dtype=np.float64)

    if n < window:
        return {
            "alpha": alpha,
            "beta": beta,
            "spread": spread,
            "resid_std": resid_std,
            "z_ols": z_ols,
            "r2": r2,
            "ar1_phi": ar1_phi,
            "half_life": half_life,
        }

    yw = sliding_window_view(y, window)  # shape (n - window + 1, window)
    xw = sliding_window_view(x, window)

    ym = yw.mean(axis=1, keepdims=True)
    xm = xw.mean(axis=1, keepdims=True)
    yc = yw - ym
    xc = xw - xm

    sxx = np.sum(xc * xc, axis=1)
    sxy = np.sum(xc * yc, axis=1)
    syy = np.sum(yc * yc, axis=1)

    b = np.where(sxx > 1e-12, sxy / np.maximum(sxx, 1e-12), 1.0)
    a = ym[:, 0] - b * xm[:, 0]

    resid = yc - b[:, None] * xc  # exact centered residuals in-window
    sse = np.sum(resid * resid, axis=1)
    dof = max(window - 2, 1)
    rstd = np.sqrt(np.maximum(sse / dof, 1e-16))
    cur_spread = resid[:, -1]
    z = cur_spread / np.maximum(rstd, 1e-8)
    r2_w = np.where(syy > 1e-12, 1.0 - sse / np.maximum(syy, 1e-12), 0.0)
    r2_w = np.clip(r2_w, 0.0, 1.0)

    # Causal AR(1) mean-reversion diagnostic on in-window residuals:
    # delta_e_tau = c + phi * e_{tau-1}  (negative phi => mean-reverting)
    e_prev = resid[:, :-1]
    e_diff = resid[:, 1:] - e_prev
    ep_c = e_prev - e_prev.mean(axis=1, keepdims=True)
    ed_c = e_diff - e_diff.mean(axis=1, keepdims=True)
    denom = np.sum(ep_c * ep_c, axis=1)
    phi = np.where(denom > 1e-12, np.sum(ep_c * ed_c, axis=1) / np.maximum(denom, 1e-12), 0.0)
    # Ornstein-Uhlenbeck half-life = -log(2) / log(1 + phi) when -1 < phi < 0
    valid_hl = (phi < -1e-4) & (phi > -0.999)
    hl = np.full_like(phi, np.nan)
    hl[valid_hl] = -math.log(2.0) / np.log(1.0 + phi[valid_hl])

    sl = slice(window - 1, n)
    alpha[sl] = a
    beta[sl] = b
    spread[sl] = cur_spread
    resid_std[sl] = rstd
    z_ols[sl] = z
    r2[sl] = r2_w
    ar1_phi[sl] = phi
    half_life[sl] = hl

    return {
        "alpha": alpha,
        "beta": beta,
        "spread": spread,
        "resid_std": resid_std,
        "z_ols": z_ols,
        "r2": r2,
        "ar1_phi": ar1_phi,
        "half_life": half_life,
    }


def _safe_float(v: float | None, ndigits: int = 4) -> float | None:
    if v is None:
        return None
    fv = float(v)
    if not math.isfinite(fv):
        return None
    return round(fv, ndigits)


def _binom_p_greater(k: int, n: int, p0: float) -> float:
    if n <= 0:
        return 1.0
    p0_c = min(max(float(p0), 1e-6), 1.0 - 1e-6)
    return float(stats.binomtest(int(k), int(n), p=p0_c, alternative="greater").pvalue)


# ===========================================================================
# Public Causal Feature Builder (for prefix-invariance verification)
# ===========================================================================
def build_causal_statarb_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Construct strictly causal statistical arbitrage features for AAPL vs QQQ/SPY.
    Every value at row t depends exclusively on rows [0 .. t].

    Produces for each benchmark b in {QQQ, SPY}:
      - OLS rolling hedge ratios & residual z-scores for W in {60, 120}:
          alpha_{b}_{W}, beta_{b}_{W}, spread_ols_{b}_{W}, resid_std_{b}_{W},
          z_ols_{b}_{W}, r2_ols_{b}_{W}, ar1_phi_{b}_{W}, half_life_{b}_{W},
          beta_stability_{b}_{W} (20D causal rolling std of beta),
          d_z_ols_{b}_{W}_1d, rv_ratio_ols_{b}_{W} (5D/20D hedged-ret RV ratio)
      - Relative-value / relative-return z-scores for W in {20, 60}:
          spread_lr_{b} (log(AAPL) - log(b), 1:1 relative price spread),
          z_spread_{b}_{W} (rolling W-day z-score of log(AAPL/b)),
          z_relret_{b}_{W} (W-day cumulative relative log-return / (sqrt(W)*RV_W)),
          d_z_spread_{b}_{W}_1d, rv_ratio_rel_{b} (5D/20D relative-return RV ratio)
      - Common causal market-volatility features:
          vix_level, vix_chg_5d, aapl_rv_5, aapl_rv_20, aapl_rv_ratio, tnx_chg_5d
    """
    required = ["Close", "QQQ_Close", "SPY_Close", "VIX_Close"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    close = df["Close"].to_numpy(dtype=np.float64)
    log_aapl = np.log(np.maximum(close, 1e-8))
    vix = df["VIX_Close"].to_numpy(dtype=np.float64)
    log_vix = np.log(np.maximum(vix, 1e-8))

    out: dict[str, Any] = {}
    if "Date" in df.columns:
        out["Date"] = df["Date"].values

    out["log_aapl"] = log_aapl

    r_aapl = pd.Series(log_aapl).diff()
    aapl_rv_5 = r_aapl.rolling(5, min_periods=5).std(ddof=1)
    aapl_rv_20 = r_aapl.rolling(20, min_periods=20).std(ddof=1)
    aapl_rv_ratio = (aapl_rv_5 / aapl_rv_20.clip(lower=1e-8)).to_numpy(dtype=np.float64)

    vix_chg_5d = np.full(len(df), np.nan, dtype=np.float64)
    if len(df) > 5:
        vix_chg_5d[5:] = log_vix[5:] - log_vix[:-5]

    out["vix_level"] = vix
    out["vix_chg_5d"] = vix_chg_5d
    out["aapl_rv_5"] = aapl_rv_5.to_numpy(dtype=np.float64)
    out["aapl_rv_20"] = aapl_rv_20.to_numpy(dtype=np.float64)
    out["aapl_rv_ratio"] = aapl_rv_ratio

    if "TNX_Close" in df.columns:
        tnx = df["TNX_Close"].to_numpy(dtype=np.float64)
        tnx_chg_5d = np.full(len(df), np.nan, dtype=np.float64)
        if len(df) > 5:
            tnx_chg_5d[5:] = tnx[5:] - tnx[:-5]
        out["tnx_chg_5d"] = tnx_chg_5d

    for bench in BENCHMARKS:
        b_key = bench.lower()
        b_close = df[f"{bench}_Close"].to_numpy(dtype=np.float64)
        log_b = np.log(np.maximum(b_close, 1e-8))
        out[f"log_{b_key}"] = log_b

        r_b = pd.Series(log_b).diff()
        rel_r_1d = r_aapl - r_b
        rel_rv_5 = rel_r_1d.rolling(5, min_periods=5).std(ddof=1)
        rel_rv_20 = rel_r_1d.rolling(20, min_periods=20).std(ddof=1)
        rel_rv_ratio = (rel_rv_5 / rel_rv_20.clip(lower=1e-8)).to_numpy(dtype=np.float64)
        out[f"rv_ratio_rel_{b_key}"] = rel_rv_ratio

        # 1:1 relative price spread: log(AAPL) - log(bench)
        lr_spread = pd.Series(log_aapl - log_b)
        out[f"spread_lr_{b_key}"] = lr_spread.to_numpy(dtype=np.float64)

        for rw in REL_WINDOWS:
            lr_mean = lr_spread.rolling(rw, min_periods=rw).mean()
            lr_std = lr_spread.rolling(rw, min_periods=rw).std(ddof=1)
            z_lr = ((lr_spread - lr_mean) / lr_std.clip(lower=1e-8)).to_numpy(dtype=np.float64)
            out[f"z_spread_{b_key}_{rw}"] = z_lr
            d_z_lr = np.full(len(df), np.nan, dtype=np.float64)
            if len(df) > 1:
                d_z_lr[1:] = z_lr[1:] - z_lr[:-1]
            out[f"d_z_spread_{b_key}_{rw}_1d"] = d_z_lr

            # Cumulative W-day relative return scaled by rolling W-day volatility
            cum_rel = lr_spread.diff(rw)
            rel_vol_rw = rel_r_1d.rolling(rw, min_periods=rw).std(ddof=1)
            z_relret = (
                cum_rel / (math.sqrt(rw) * rel_vol_rw.clip(lower=1e-8))
            ).to_numpy(dtype=np.float64)
            out[f"z_relret_{b_key}_{rw}"] = z_relret
            d_z_rr = np.full(len(df), np.nan, dtype=np.float64)
            if len(df) > 1:
                d_z_rr[1:] = z_relret[1:] - z_relret[:-1]
            out[f"d_z_relret_{b_key}_{rw}_1d"] = d_z_rr

        # Rolling causal OLS hedge ratio & residual z-score
        for w in OLS_WINDOWS:
            ols = _causal_rolling_ols(log_aapl, log_b, window=w)
            out[f"alpha_{b_key}_{w}"] = ols["alpha"]
            out[f"beta_{b_key}_{w}"] = ols["beta"]
            out[f"spread_ols_{b_key}_{w}"] = ols["spread"]
            out[f"resid_std_{b_key}_{w}"] = ols["resid_std"]
            out[f"z_ols_{b_key}_{w}"] = ols["z_ols"]
            out[f"r2_ols_{b_key}_{w}"] = ols["r2"]
            out[f"ar1_phi_{b_key}_{w}"] = ols["ar1_phi"]
            out[f"half_life_{b_key}_{w}"] = ols["half_life"]

            beta_s = pd.Series(ols["beta"])
            out[f"beta_stability_{b_key}_{w}"] = beta_s.rolling(20, min_periods=20).std(ddof=1).to_numpy(dtype=np.float64)

            # Causal lagged-beta hedged daily return RV ratio (5D / 20D)
            beta_lag = beta_s.shift(1)
            hedged_r_1d = r_aapl - beta_lag * r_b
            hrv_5 = hedged_r_1d.rolling(5, min_periods=5).std(ddof=1)
            hrv_20 = hedged_r_1d.rolling(20, min_periods=20).std(ddof=1)
            out[f"rv_ratio_ols_{b_key}_{w}"] = (hrv_5 / hrv_20.clip(lower=1e-8)).to_numpy(dtype=np.float64)

            z_arr = ols["z_ols"]
            d_z = np.full(len(df), np.nan, dtype=np.float64)
            if len(df) > 1:
                d_z[1:] = z_arr[1:] - z_arr[:-1]
            out[f"d_z_ols_{b_key}_{w}_1d"] = d_z

    return pd.DataFrame(out, index=df.index)


def verify_prefix_invariance(df: pd.DataFrame, cutoffs: tuple[int, ...] = (400, 900, 1500, 2200, 2700)) -> dict[str, Any]:
    """Assert exact causal prefix invariance of build_causal_statarb_features."""
    full_feats = build_causal_statarb_features(df)
    num_cols = [c for c in full_feats.columns if c != "Date"]
    max_diff = 0.0
    worst_col = ""
    worst_cutoff = -1
    nan_mismatches = 0

    for T in cutoffs:
        if T >= len(df):
            continue
        sub_feats = build_causal_statarb_features(df.iloc[: T + 1].copy())
        for c in num_cols:
            v_full = float(full_feats[c].iloc[T])
            v_sub = float(sub_feats[c].iloc[T])
            if math.isnan(v_full) or math.isnan(v_sub):
                if math.isnan(v_full) != math.isnan(v_sub):
                    nan_mismatches += 1
                continue
            diff = abs(v_full - v_sub)
            if diff > max_diff:
                max_diff = diff
                worst_col = c
                worst_cutoff = T

    assert nan_mismatches == 0, f"Prefix-invariance NaN mismatch count={nan_mismatches}"
    assert max_diff < 1e-10, (
        f"Prefix-invariance violated: col={worst_col} at T={worst_cutoff}, diff={max_diff:.3e}"
    )
    return {
        "passed": True,
        "cutoffs_checked": [int(t) for t in cutoffs if t < len(df)],
        "num_feature_cols_checked": len(num_cols),
        "max_abs_diff": float(f"{max_diff:.3e}"),
        "worst_col": worst_col,
        "nan_mismatches": int(nan_mismatches),
    }


# ===========================================================================
# Random-Walk Null Calibration (quantifies mechanical rolling-z reversion)
# ===========================================================================
def estimate_random_walk_null_reversion(
    horizons: tuple[int, ...] = HORIZONS,
    thresholds: tuple[float, ...] = THRESHOLDS,
    n_paths: int = 8,
    path_len: int = 2927,
    seed: int = RANDOM_SEED,
) -> dict[str, Any]:
    """
    Simulate independent driftless Gaussian random walks for log(AAPL) and log(bench)
    to measure the mechanical baseline reversion rate of rolling-OLS z-scores and
    rolling log-ratio z-scores under a pure zero-predictability EMH null.
    """
    rng = np.random.default_rng(seed)
    acc: dict[str, dict[str, list[float]]] = {}
    for spec_name in ("ols_60", "ols_120", "z_spread_20", "z_spread_60"):
        for thr in thresholds:
            for H in horizons:
                for tgt in ("z_shrink", "signed_spread_rev", "fixed_hedge_rev"):
                    key = f"{spec_name}_thr{thr}_H{H}_{tgt}"
                    acc[key] = {"hits": [], "n": []}

    for _ in range(n_paths):
        # Independent random walks (daily vol matched roughly to AAPL ~1.8%, QQQ ~1.3%, rho ~0.75)
        z1 = rng.normal(0.0, 1.0, path_len)
        z2 = rng.normal(0.0, 1.0, path_len)
        r_b = 0.013 * z1
        r_a = 0.018 * (0.75 * z1 + math.sqrt(1.0 - 0.75**2) * z2)
        log_a = np.cumsum(r_a)
        log_b = np.cumsum(r_b)
        lr_s = pd.Series(log_a - log_b)

        for spec_name in ("ols_60", "ols_120", "z_spread_20", "z_spread_60"):
            if spec_name.startswith("ols_"):
                w = int(spec_name.split("_")[1])
                ols = _causal_rolling_ols(log_a, log_b, w)
                z_arr = ols["z_ols"]
                sp_arr = ols["spread"]
                b_arr = ols["beta"]
            else:
                w = int(spec_name.split("_")[2])
                mu = lr_s.rolling(w, min_periods=w).mean()
                sd = lr_s.rolling(w, min_periods=w).std(ddof=1).clip(lower=1e-8)
                z_arr = ((lr_s - mu) / sd).to_numpy(dtype=np.float64)
                sp_arr = (lr_s - mu).to_numpy(dtype=np.float64)
                b_arr = np.ones(path_len, dtype=np.float64)

            for H in horizons:
                idx = np.arange(MIN_IDX, path_len - H)
                zt = z_arr[idx]
                zf = z_arr[idx + H]
                sgn = np.sign(zt)
                y_zs = (np.abs(zf) < np.abs(zt)).astype(int)
                y_ss = ((sgn * (sp_arr[idx + H] - sp_arr[idx])) < 0.0).astype(int)
                y_fh = ((sgn * ((log_a[idx + H] - log_a[idx]) - b_arr[idx] * (log_b[idx + H] - log_b[idx]))) < 0.0).astype(int)
                for thr in thresholds:
                    mask = np.abs(zt) >= thr
                    n_m = int(mask.sum())
                    if n_m == 0:
                        continue
                    for tgt, y_arr in (("z_shrink", y_zs), ("signed_spread_rev", y_ss), ("fixed_hedge_rev", y_fh)):
                        key = f"{spec_name}_thr{thr}_H{H}_{tgt}"
                        acc[key]["hits"].append(float(y_arr[mask].sum()))
                        acc[key]["n"].append(float(n_m))

    out: dict[str, Any] = {}
    for key, vals in acc.items():
        tot_n = sum(vals["n"])
        tot_h = sum(vals["hits"])
        out[key] = round(100.0 * tot_h / tot_n, 2) if tot_n > 0 else 50.0
    return {
        "n_paths": n_paths,
        "path_len": path_len,
        "rho_sim": 0.75,
        "null_rates_pct": out,
    }


# ===========================================================================
# Cooldown Non-Overlapping Subsample Helper
# ===========================================================================
def select_cooldown_indices(indices: np.ndarray, min_gap: int) -> np.ndarray:
    """
    Given chronological indices (sorted ascending), retain indices enforcing
    t_next - t_prev >= min_gap (strictly non-overlapping holding periods).
    Returns boolean mask over `indices`.
    """
    n = len(indices)
    mask = np.zeros(n, dtype=bool)
    if n == 0:
        return mask
    last = -10**12
    for k, t in enumerate(indices):
        if int(t) - last >= min_gap:
            mask[k] = True
            last = int(t)
    return mask


# ===========================================================================
# Rule & Economics Evaluation Helpers
# ===========================================================================
def _summarize_rule_trades(
    y_true: np.ndarray,
    pnl_log: np.ndarray,
    uncond_base_rate: float,
    horizon: int,
    rw_null_pct: float | None = None,
) -> dict[str, Any]:
    n = int(len(y_true))
    if n == 0:
        return {
            "N": 0,
            "Acc_pct": 0.0,
            "BalAcc_pct": 50.0,
            "BaseRate_uncond_pct": round(100.0 * uncond_base_rate, 2),
            "RW_Null_pct": rw_null_pct,
            "p_vs_50": 1.0,
            "p_vs_base": 1.0,
            "p_vs_rw_null": 1.0,
            "mean_pnl_bps": 0.0,
            "mean_pnl_net_bps": 0.0,
            "profit_factor": 0.0,
            "t_stat": 0.0,
            "sharpe_ann": 0.0,
        }

    hits = int(np.sum(y_true == 1))
    acc_pct = 100.0 * hits / n
    # For an always-long-reversion rule on triggered subset, conditional TPR=1, TNR=0 => BalAcc=50.0%
    # (Explicitly reported so a high reversion base rate is never misread as discriminative classification skill.)
    p_vs_50 = _binom_p_greater(hits, n, 0.50)
    p_vs_base = _binom_p_greater(hits, n, max(uncond_base_rate, 0.50))
    p_vs_rw = _binom_p_greater(hits, n, (rw_null_pct / 100.0) if rw_null_pct is not None else 0.50)

    pnl_bps = pnl_log * 10000.0
    pnl_net_bps = pnl_bps - COST_BPS_RT
    mean_bps = float(np.mean(pnl_bps))
    mean_net_bps = float(np.mean(pnl_net_bps))
    pos_sum = float(np.sum(pnl_bps[pnl_bps > 0]))
    neg_sum = float(np.abs(np.sum(pnl_bps[pnl_bps < 0])))
    pf = (pos_sum / neg_sum) if neg_sum > 1e-12 else (99.0 if pos_sum > 0 else 0.0)

    std_bps = float(np.std(pnl_bps, ddof=1)) if n > 1 else 0.0
    t_stat = (mean_bps / (std_bps / math.sqrt(n))) if std_bps > 1e-12 else 0.0
    sharpe_ann = (mean_bps / std_bps) * math.sqrt(252.0 / horizon) if std_bps > 1e-12 else 0.0

    return {
        "N": n,
        "hits": hits,
        "Acc_pct": round(acc_pct, 2),
        "BalAcc_pct": 50.0,
        "BaseRate_uncond_pct": round(100.0 * uncond_base_rate, 2),
        "RW_Null_pct": rw_null_pct,
        "p_vs_50": _safe_float(p_vs_50, 6),
        "p_vs_base": _safe_float(p_vs_base, 6),
        "p_vs_rw_null": _safe_float(p_vs_rw, 6),
        "mean_pnl_bps": _safe_float(mean_bps, 2),
        "mean_pnl_net_bps": _safe_float(mean_net_bps, 2),
        "profit_factor": _safe_float(min(pf, 99.0), 3),
        "t_stat": _safe_float(t_stat, 3),
        "sharpe_ann": _safe_float(sharpe_ann, 3),
    }


def _eval_ml_subset(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
    base_rate_pos: float,
    pnl_log: np.ndarray,
) -> dict[str, Any]:
    """
    Evaluate binary ML meta-filter predictions on triggered events.
    Reports standard binary classification accuracy, Balanced Accuracy, ROC-AUC,
    MCC, AND precision of taken trades (where y_pred == 1).
    """
    n = int(len(y_true))
    if n == 0:
        return {
            "N": 0,
            "Acc_pct": 0.0,
            "BalAcc_pct": 50.0,
            "ROC_AUC": None,
            "MCC": 0.0,
            "base_rate_pos_pct": round(100.0 * base_rate_pos, 2),
            "majority_base_pct": round(100.0 * max(base_rate_pos, 1.0 - base_rate_pos), 2),
            "p_vs_50": 1.0,
            "p_vs_base": 1.0,
            "take_N": 0,
            "take_Acc_pct": 0.0,
            "take_p_vs_50": 1.0,
            "take_p_vs_unfiltered": 1.0,
            "take_mean_pnl_bps": 0.0,
            "take_mean_pnl_net_bps": 0.0,
        }

    correct = int(np.sum(y_true == y_pred))
    acc_pct = 100.0 * correct / n
    maj_p = max(base_rate_pos, 1.0 - base_rate_pos)
    p_vs_50 = _binom_p_greater(correct, n, 0.50)
    p_vs_base = _binom_p_greater(correct, n, maj_p)

    if len(np.unique(y_true)) == 2:
        bal_pct = 100.0 * float(balanced_accuracy_score(y_true, y_pred))
        auc = _safe_float(float(roc_auc_score(y_true, y_prob)), 4)
        mcc = _safe_float(float(matthews_corrcoef(y_true, y_pred)), 4) or 0.0
    else:
        bal_pct = 50.0
        auc = None
        mcc = 0.0

    take_mask = y_pred == 1
    take_n = int(np.sum(take_mask))
    if take_n > 0:
        take_hits = int(np.sum(y_true[take_mask] == 1))
        take_acc = 100.0 * take_hits / take_n
        take_p50 = _binom_p_greater(take_hits, take_n, 0.50)
        take_p_unf = _binom_p_greater(take_hits, take_n, base_rate_pos)
        take_pnl = pnl_log[take_mask] * 10000.0
        take_mean_bps = float(np.mean(take_pnl))
        take_mean_net_bps = float(np.mean(take_pnl - COST_BPS_RT))
    else:
        take_acc = 0.0
        take_p50 = 1.0
        take_p_unf = 1.0
        take_mean_bps = 0.0
        take_mean_net_bps = 0.0

    return {
        "N": n,
        "correct": correct,
        "Acc_pct": round(acc_pct, 2),
        "BalAcc_pct": round(bal_pct, 2),
        "ROC_AUC": auc,
        "MCC": mcc,
        "base_rate_pos_pct": round(100.0 * base_rate_pos, 2),
        "majority_base_pct": round(100.0 * maj_p, 2),
        "p_vs_50": _safe_float(p_vs_50, 6),
        "p_vs_base": _safe_float(p_vs_base, 6),
        "take_N": take_n,
        "take_Acc_pct": round(take_acc, 2),
        "take_p_vs_50": _safe_float(take_p50, 6),
        "take_p_vs_unfiltered": _safe_float(take_p_unf, 6),
        "take_mean_pnl_bps": _safe_float(take_mean_bps, 2),
        "take_mean_pnl_net_bps": _safe_float(take_mean_net_bps, 2),
    }


def _eval_selective_gate(
    y_true: np.ndarray,
    selected_mask: np.ndarray,
    base_rate_unfiltered: float,
    pnl_log: np.ndarray,
) -> dict[str, Any]:
    """
    Evaluate a val-frozen probability gate (take trade iff p_test >= val_quantile).
    Reports:
      - filtered win rate (`Acc_pct`) & `N` among taken trades
      - `p_vs_50` and `p_vs_base` (vs unfiltered triggered base rate!)
      - `gate_BalAcc_pct` across ALL triggered events (`selected_mask` vs `y_true`)
      - mean spread P&L (gross & net of 10 bps round-trip cost)
    """
    total_n = int(len(y_true))
    n_sel = int(np.sum(selected_mask))
    if total_n == 0 or n_sel == 0:
        return {
            "N": 0,
            "total_triggered_N": total_n,
            "realized_cov_pct": 0.0,
            "Acc_pct": 0.0,
            "BalAcc_pct": 50.0,
            "gate_BalAcc_pct": 50.0,
            "base_rate_unfiltered_pct": round(100.0 * base_rate_unfiltered, 2),
            "p_vs_50": 1.0,
            "p_vs_base": 1.0,
            "mean_pnl_bps": 0.0,
            "mean_pnl_net_bps": 0.0,
        }

    hits = int(np.sum(y_true[selected_mask] == 1))
    acc_pct = 100.0 * hits / n_sel
    p_vs_50 = _binom_p_greater(hits, n_sel, 0.50)
    p_vs_base = _binom_p_greater(hits, n_sel, max(base_rate_unfiltered, 0.50))

    gate_bal = (
        100.0 * float(balanced_accuracy_score(y_true, selected_mask.astype(int)))
        if len(np.unique(y_true)) == 2
        else 50.0
    )
    pnl_bps = pnl_log[selected_mask] * 10000.0
    mean_bps = float(np.mean(pnl_bps))
    mean_net_bps = float(np.mean(pnl_bps - COST_BPS_RT))

    return {
        "N": n_sel,
        "total_triggered_N": total_n,
        "realized_cov_pct": round(100.0 * n_sel / total_n, 2),
        "hits": hits,
        "Acc_pct": round(acc_pct, 2),
        "BalAcc_pct": round(gate_bal, 2),
        "gate_BalAcc_pct": round(gate_bal, 2),
        "base_rate_unfiltered_pct": round(100.0 * base_rate_unfiltered, 2),
        "p_vs_50": _safe_float(p_vs_50, 6),
        "p_vs_base": _safe_float(p_vs_base, 6),
        "mean_pnl_bps": _safe_float(mean_bps, 2),
        "mean_pnl_net_bps": _safe_float(mean_net_bps, 2),
    }


def _select_threshold_trainval(
    z_arr: np.ndarray,
    y_arr: np.ndarray,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
) -> float:
    """
    Choose threshold in {1.5, 2.0} strictly using train_idx / val_idx ONLY.
    Prefers higher validation reversion accuracy among thresholds with >= 25 val events;
    falls back to train accuracy if val counts are small, tie-breaking to 1.5 (larger sample).
    """
    best_thr = 1.5
    best_score = -1.0
    for thr in THRESHOLDS:
        vm = np.abs(z_arr[val_idx]) >= thr
        if int(vm.sum()) >= 20:
            score = float(np.mean(y_arr[val_idx][vm]))
        else:
            tm = np.abs(z_arr[train_idx]) >= thr
            if int(tm.sum()) >= 30:
                score = float(np.mean(y_arr[train_idx][tm]))
            else:
                score = -1.0
        if score > best_score + 1e-6:
            best_score = score
            best_thr = float(thr)
    return best_thr


# ===========================================================================
# Spread Specification Builder
# ===========================================================================
def get_spread_specs(feats: pd.DataFrame) -> list[dict[str, Any]]:
    specs: list[dict[str, Any]] = []
    for bench in BENCHMARKS:
        b = bench.lower()
        for w in OLS_WINDOWS:
            specs.append(
                {
                    "name": f"AAPL_vs_{bench}_OLS{w}",
                    "rw_key_prefix": f"ols_{w}",
                    "pair": f"AAPL/{bench}",
                    "kind": "rolling_ols",
                    "window": w,
                    "z_col": f"z_ols_{b}_{w}",
                    "spread_col": f"spread_ols_{b}_{w}",
                    "beta_col": f"beta_{b}_{w}",
                    "log_b_col": f"log_{b}",
                    "d_z_col": f"d_z_ols_{b}_{w}_1d",
                    "rv_ratio_col": f"rv_ratio_ols_{b}_{w}",
                    "beta_stab_col": f"beta_stability_{b}_{w}",
                    "r2_col": f"r2_ols_{b}_{w}",
                    "phi_col": f"ar1_phi_{b}_{w}",
                    "hl_col": f"half_life_{b}_{w}",
                }
            )
        for rw in REL_WINDOWS:
            specs.append(
                {
                    "name": f"AAPL_vs_{bench}_ZSpread{rw}",
                    "rw_key_prefix": f"z_spread_{rw}",
                    "pair": f"AAPL/{bench}",
                    "kind": "logratio_z",
                    "window": rw,
                    "z_col": f"z_spread_{b}_{rw}",
                    "spread_col": f"spread_lr_{b}",
                    "beta_col": None,
                    "log_b_col": f"log_{b}",
                    "d_z_col": f"d_z_spread_{b}_{rw}_1d",
                    "rv_ratio_col": f"rv_ratio_rel_{b}",
                    "beta_stab_col": f"beta_stability_{b}_60",
                    "r2_col": f"r2_ols_{b}_60",
                    "phi_col": f"ar1_phi_{b}_60",
                    "hl_col": f"half_life_{b}_60",
                }
            )
    return specs


def _compute_targets_and_pnl(
    feats: pd.DataFrame,
    spec: dict[str, Any],
    horizon: int,
) -> dict[str, np.ndarray]:
    """Compute forward targets for indices [0 .. n - horizon - 1] (trailing NaN)."""
    n = len(feats)
    z = feats[spec["z_col"]].to_numpy(dtype=np.float64)
    sp = feats[spec["spread_col"]].to_numpy(dtype=np.float64)
    log_a = feats["log_aapl"].to_numpy(dtype=np.float64)
    log_b = feats[spec["log_b_col"]].to_numpy(dtype=np.float64)
    beta = (
        feats[spec["beta_col"]].to_numpy(dtype=np.float64)
        if spec["beta_col"] is not None
        else np.ones(n, dtype=np.float64)
    )

    y_z_shrink = np.zeros(n, dtype=int)
    y_signed_sp = np.zeros(n, dtype=int)
    y_fixed_hedge = np.zeros(n, dtype=int)
    pnl_signed_sp = np.zeros(n, dtype=np.float64)
    pnl_fixed_hedge = np.zeros(n, dtype=np.float64)

    valid_len = n - horizon
    zt = z[:valid_len]
    zf = z[horizon:]
    sgn = np.sign(zt)
    # Signed short-spread-when-positive-z P&L (positive => reversion profit)
    sp_chg = sp[horizon:] - sp[:valid_len]
    fh_chg = (log_a[horizon:] - log_a[:valid_len]) - beta[:valid_len] * (log_b[horizon:] - log_b[:valid_len])

    pnl_ss = -sgn * sp_chg
    pnl_fh = -sgn * fh_chg

    y_z_shrink[:valid_len] = (np.abs(zf) < np.abs(zt)).astype(int)
    y_signed_sp[:valid_len] = (pnl_ss > 0.0).astype(int)
    y_fixed_hedge[:valid_len] = (pnl_fh > 0.0).astype(int)
    pnl_signed_sp[:valid_len] = pnl_ss
    pnl_fixed_hedge[:valid_len] = pnl_fh

    return {
        "y_z_shrink": y_z_shrink,
        "y_signed_spread_rev": y_signed_sp,
        "y_fixed_hedge_rev": y_fixed_hedge,
        "pnl_signed_spread_rev": pnl_signed_sp,
        "pnl_fixed_hedge_rev": pnl_fixed_hedge,
        "pnl_z_shrink": pnl_fh,  # Economic P&L of trading z_shrink uses fixed hedge ratio beta[t]
    }


def _build_meta_matrix(feats: pd.DataFrame, spec: dict[str, Any]) -> np.ndarray:
    """
    Exact 6 causal meta-filter features requested:
      [|z_spread|, d_z_1d, rv_ratio, vix_level, vix_chg_5d, beta_stability]
    Note: d_z_1d is oriented as sign(z) * (z[t] - z[t-1]) so positive always
    means momentum still pushing away from 0, negative means already turning back.
    """
    z = feats[spec["z_col"]].to_numpy(dtype=np.float64)
    dz = feats[spec["d_z_col"]].to_numpy(dtype=np.float64)
    abs_z = np.abs(z)
    dz_signed = np.sign(z) * dz
    rv_ratio = feats[spec["rv_ratio_col"]].to_numpy(dtype=np.float64)
    vix_level = feats["vix_level"].to_numpy(dtype=np.float64)
    vix_chg_5d = feats["vix_chg_5d"].to_numpy(dtype=np.float64)
    beta_stab = feats[spec["beta_stab_col"]].to_numpy(dtype=np.float64)

    X = np.column_stack([abs_z, dz_signed, rv_ratio, vix_level, vix_chg_5d, beta_stab])
    return X


def _fit_and_predict_meta(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
) -> dict[str, Any] | None:
    """
    Fit train-only RobustScaler + LogisticRegression(L2) + HistGradientBoostingClassifier.
    Calibrate soft-blend weight and conviction cutoffs (70%, 50% coverage) strictly on val.
    """
    if len(y_train) < 60 or len(np.unique(y_train)) < 2 or len(y_val) < 15 or len(X_test) == 0:
        return None

    scaler = RobustScaler()
    Xtr = scaler.fit_transform(X_train)
    Xva = scaler.transform(X_val)
    Xte = scaler.transform(X_test)

    lr_t0 = time.time()
    lr = LogisticRegression(C=0.5, max_iter=1000, random_state=RANDOM_SEED)
    lr.fit(Xtr, y_train)
    p_val_lr = lr.predict_proba(Xva)[:, 1]
    p_test_lr = lr.predict_proba(Xte)[:, 1]
    lr_dt = time.time() - lr_t0

    # Compact regularized HistGB to prevent overfitting on small triggered-event counts
    hgb_t0 = time.time()
    hgb = HistGradientBoostingClassifier(
        max_depth=3,
        max_iter=80,
        learning_rate=0.05,
        min_samples_leaf=max(12, len(y_train) // 20),
        l2_regularization=2.0,
        random_state=RANDOM_SEED,
    )
    hgb.fit(Xtr, y_train)
    p_val_hgb = hgb.predict_proba(Xva)[:, 1]
    p_test_hgb = hgb.predict_proba(Xte)[:, 1]
    hgb_dt = time.time() - hgb_t0
    if not getattr(_fit_and_predict_meta, "_logged_timing", False):
        print(f"[statarb] First meta fit timing: n_tr={len(y_train)}, LR={lr_dt:.3f}s, HGB={hgb_dt:.3f}s", flush=True)
        _fit_and_predict_meta._logged_timing = True  # type: ignore[attr-defined]

    # Soft blend weight tuned strictly on val AUC (or balanced log-loss tie-break)
    best_w = 0.5
    best_val_auc = -1.0
    if len(np.unique(y_val)) == 2:
        for w in (0.0, 0.25, 0.5, 0.75, 1.0):
            pv = w * p_val_lr + (1.0 - w) * p_val_hgb
            auc = float(roc_auc_score(y_val, pv))
            if auc > best_val_auc:
                best_val_auc = auc
                best_w = w
    p_val_ens = best_w * p_val_lr + (1.0 - best_w) * p_val_hgb
    p_test_ens = best_w * p_test_lr + (1.0 - best_w) * p_test_hgb

    # Val-frozen probability cutoffs for 70% and 50% trade coverage (keep top 70% / 50% P(revert))
    out: dict[str, Any] = {}
    for name, pv, pt in (
        ("logistic_l2", p_val_lr, p_test_lr),
        ("histgb", p_val_hgb, p_test_hgb),
        ("ensemble", p_val_ens, p_test_ens),
    ):
        # Val-calibrated threshold for binary balanced accuracy
        best_thr = 0.50
        if len(np.unique(y_val)) == 2:
            best_bal = -1.0
            for t in np.linspace(0.30, 0.75, 46):
                bal = float(balanced_accuracy_score(y_val, (pv >= t).astype(int)))
                score = bal - 0.003 * abs(t - 0.50)
                if score > best_bal:
                    best_bal = score
                    best_thr = float(t)

        q70 = float(np.quantile(pv, 0.30))  # retains top ~70% highest P(revert)
        q50 = float(np.quantile(pv, 0.50))  # retains top ~50% highest P(revert)
        out[name] = {
            "p_test": pt,
            "pred_test": (pt >= best_thr).astype(int),
            "sel70_test": (pt >= q70),
            "sel50_test": (pt >= q50),
            "val_thr": best_thr,
            "val_q70": q70,
            "val_q50": q50,
            "blend_w_lr": best_w if name == "ensemble" else None,
        }
    return out


# ===========================================================================
# Main Pipeline
# ===========================================================================
def run_statarb_study() -> dict[str, Any]:
    t0 = time.time()
    df = pd.read_csv(DATA_PATH)
    n_rows = len(df)
    dates = df["Date"].astype(str).to_numpy()

    print(f"[statarb] Loaded {DATA_PATH.name}: {df.shape} ({dates[0]} .. {dates[-1]})")

    # 1. Build strictly causal features & assert prefix invariance
    feats = build_causal_statarb_features(df)
    prefix_check = verify_prefix_invariance(df)
    print(
        f"[statarb] Prefix-invariance PASS: {prefix_check['num_feature_cols_checked']} cols, "
        f"max_abs_diff={prefix_check['max_abs_diff']}"
    )

    # 2. Random-walk EMH null baseline for rolling-z mechanical reversion
    rw_null = estimate_random_walk_null_reversion(horizons=HORIZONS, thresholds=THRESHOLDS)
    rw_rates = rw_null["null_rates_pct"]

    specs = get_spread_specs(feats)
    meta_feature_names = ["abs_z_spread", "dz_signed_1d", "rv_ratio", "vix_level", "vix_chg_5d", "beta_stability"]

    # Diagnostics: rolling OLS R^2, beta, AR(1) phi, OU half-life
    pair_diagnostics: dict[str, Any] = {}
    for spec in specs:
        if spec["kind"] != "rolling_ols":
            continue
        r2_v = feats[spec["r2_col"]].iloc[MIN_IDX:].dropna()
        b_v = feats[spec["beta_col"]].iloc[MIN_IDX:].dropna()
        phi_v = feats[spec["phi_col"]].iloc[MIN_IDX:].dropna()
        hl_v = feats[spec["hl_col"]].iloc[MIN_IDX:].dropna()
        hl_med = float(hl_v.median()) if len(hl_v) > 0 else None
        pair_diagnostics[spec["name"]] = {
            "beta_mean": _safe_float(float(b_v.mean()), 4),
            "beta_std": _safe_float(float(b_v.std()), 4),
            "beta_p10_p90": [_safe_float(float(b_v.quantile(0.10)), 3), _safe_float(float(b_v.quantile(0.90)), 3)],
            "r2_mean": _safe_float(float(r2_v.mean()), 4),
            "ar1_phi_mean": _safe_float(float(phi_v.mean()), 4),
            "ar1_phi_neg_share_pct": _safe_float(100.0 * float((phi_v < 0).mean()), 2),
            "half_life_median_days": _safe_float(hl_med, 1) if hl_med is not None and hl_med < 500 else None,
        }

    # Check purged walk-forward fold coverage across horizons
    wf_summary: dict[str, Any] = {}
    splits_by_h: dict[int, list[dict[str, Any]]] = {}
    for H in HORIZONS:
        splits = make_purged_walkforward_splits(
            n_rows=n_rows,
            initial_train_val=INITIAL_TRAIN_VAL,
            test_step=TEST_STEP,
            horizon=H,
            val_ratio=VAL_RATIO,
            min_idx=MIN_IDX,
        )
        splits_by_h[H] = splits
        wf_summary[f"H{H}"] = {
            "n_folds": len(splits),
            "purge_gap": H,
            "folds": [
                {
                    "fold": s["fold"],
                    "train_dates": [dates[s["train_idx"][0]], dates[s["train_idx"][-1]]],
                    "val_dates": [dates[s["val_idx"][0]], dates[s["val_idx"][-1]]],
                    "test_dates": [dates[s["test_idx"][0]], dates[s["test_idx"][-1]]],
                    "n_train": int(len(s["train_idx"])),
                    "n_val": int(len(s["val_idx"])),
                    "n_test": int(len(s["test_idx"])),
                }
                for s in splits
            ],
        }
        print(f"[statarb] H={H}: {len(splits)} purged WF folds (purge={H}), "
              f"OOS dates {dates[splits[0]['test_idx'][0]]}..{dates[splits[-1]['test_idx'][-1]]}")

    # 3. Evaluate rule-based mean reversion & ML meta-filter across specs x H x target
    target_names = ("z_shrink", "signed_spread_rev", "fixed_hedge_rev")
    rule_results: list[dict[str, Any]] = []
    meta_results: list[dict[str, Any]] = []
    achieved_70_plus: list[dict[str, Any]] = []

    for spec_i, spec in enumerate(specs, start=1):
        spec_t0 = time.time()
        print(f"[statarb] ({spec_i}/{len(specs)}) Evaluating {spec['name']} ...", flush=True)
        z_all = feats[spec["z_col"]].to_numpy(dtype=np.float64)
        X_meta_all = _build_meta_matrix(feats, spec)
        finite_meta = np.all(np.isfinite(X_meta_all), axis=1) & np.isfinite(z_all)

        for H in HORIZONS:
            splits = splits_by_h[H]
            t_dict = _compute_targets_and_pnl(feats, spec, H)

            # Collect full OOS index span (strictly union of purged test folds)
            all_test_idx = np.concatenate([s["test_idx"] for s in splits])
            assert np.all(np.diff(all_test_idx) > 0), "Test indices must be strictly chronological"

            for tgt in target_names:
                y_all = t_dict[f"y_{tgt}"]
                pnl_all = t_dict[f"pnl_{tgt}"]

                # Unconditional OOS reversion base rate across ALL valid test rows with |z| > 0
                valid_oos = all_test_idx[np.isfinite(z_all[all_test_idx]) & (np.abs(z_all[all_test_idx]) > 1e-8)]
                uncond_base_rate = float(np.mean(y_all[valid_oos])) if len(valid_oos) > 0 else 0.5

                # 3A. Evaluate fixed thr in {1.5, 2.0} AND train/val-selected threshold
                for thr_mode in ("fixed_1.5", "fixed_2.0", "trainval_selected"):
                    sel_idx_list: list[np.ndarray] = []
                    fold_stats: list[dict[str, Any]] = []
                    for s in splits:
                        te = s["test_idx"]
                        if thr_mode == "fixed_1.5":
                            thr = 1.5
                        elif thr_mode == "fixed_2.0":
                            thr = 2.0
                        else:
                            tr_v = s["train_idx"][np.isfinite(z_all[s["train_idx"]])]
                            va_v = s["val_idx"][np.isfinite(z_all[s["val_idx"]])]
                            thr = _select_threshold_trainval(z_all, y_all, tr_v, va_v)

                        mask = np.isfinite(z_all[te]) & (np.abs(z_all[te]) >= thr)
                        te_sel = te[mask]
                        sel_idx_list.append(te_sel)
                        fold_stats.append(
                            {
                                "fold": s["fold"],
                                "thr_used": thr,
                                "n": int(len(te_sel)),
                                "acc_pct": round(100.0 * float(np.mean(y_all[te_sel])), 2) if len(te_sel) > 0 else None,
                            }
                        )

                    oos_trig = np.concatenate(sel_idx_list) if sel_idx_list else np.array([], dtype=int)
                    cd_mask = select_cooldown_indices(oos_trig, min_gap=H)
                    oos_noov = oos_trig[cd_mask]

                    if thr_mode == "fixed_1.5":
                        rw_null_pct = rw_rates.get(f"{spec['rw_key_prefix']}_thr1.5_H{H}_{tgt}")
                    elif thr_mode == "fixed_2.0":
                        rw_null_pct = rw_rates.get(f"{spec['rw_key_prefix']}_thr2.0_H{H}_{tgt}")
                    else:
                        # Average RW null weighted by actual fold thresholds
                        rw_vals = [
                            rw_rates.get(f"{spec['rw_key_prefix']}_thr{fs['thr_used']}_H{H}_{tgt}", 50.0)
                            for fs in fold_stats
                            if fs["n"] > 0
                        ]
                        rw_null_pct = round(float(np.mean(rw_vals)), 2) if rw_vals else 50.0

                    full_m = _summarize_rule_trades(y_all[oos_trig], pnl_all[oos_trig], uncond_base_rate, H, rw_null_pct)
                    noov_m = _summarize_rule_trades(y_all[oos_noov], pnl_all[oos_noov], uncond_base_rate, H, rw_null_pct)

                    entry = {
                        "id": f"RULE__{spec['name']}__{tgt}__H{H}__{thr_mode}",
                        "type": "rule_mean_reversion",
                        "spec": spec["name"],
                        "pair": spec["pair"],
                        "kind": spec["kind"],
                        "target": tgt,
                        "horizon": H,
                        "threshold_mode": thr_mode,
                        "full_oos": full_m,
                        "non_overlap": noov_m,
                        "folds": fold_stats,
                    }
                    rule_results.append(entry)

                    # Flag >= 70.0% entries with meaningful N (honestly preserving p_vs_base & p_vs_rw_null)
                    if full_m["N"] >= 40 and full_m["Acc_pct"] >= 70.0:
                        achieved_70_plus.append(
                            {
                                "id": entry["id"],
                                "kind": "rule",
                                "pair": spec["pair"],
                                "spec": spec["name"],
                                "target": tgt,
                                "horizon": H,
                                "threshold_mode": thr_mode,
                                "N": full_m["N"],
                                "Acc_pct": full_m["Acc_pct"],
                                "BalAcc_pct": full_m["BalAcc_pct"],
                                "BaseRate_pct": full_m["BaseRate_uncond_pct"],
                                "RW_Null_pct": full_m["RW_Null_pct"],
                                "p_vs_50": full_m["p_vs_50"],
                                "p_vs_base": full_m["p_vs_base"],
                                "p_vs_rw_null": full_m["p_vs_rw_null"],
                                "mean_pnl_bps": full_m["mean_pnl_bps"],
                                "mean_pnl_net_bps": full_m["mean_pnl_net_bps"],
                                "profit_factor": full_m["profit_factor"],
                                "non_overlap_N": noov_m["N"],
                                "non_overlap_Acc_pct": noov_m["Acc_pct"],
                                "non_overlap_p_vs_50": noov_m["p_vs_50"],
                                "non_overlap_p_vs_base": noov_m["p_vs_base"],
                                "non_overlap_p_vs_rw_null": noov_m["p_vs_rw_null"],
                                "non_overlap_mean_pnl_bps": noov_m["mean_pnl_bps"],
                                "non_overlap_mean_pnl_net_bps": noov_m["mean_pnl_net_bps"],
                                "strict_skill_pass_p_vs_base_005": bool(
                                    (full_m["p_vs_base"] is not None and full_m["p_vs_base"] < 0.05)
                                    and (full_m["p_vs_rw_null"] is not None and full_m["p_vs_rw_null"] < 0.05)
                                    and (noov_m["p_vs_50"] is not None and noov_m["p_vs_50"] < 0.05)
                                    and (tgt == "fixed_hedge_rev" or (noov_m["mean_pnl_bps"] is not None and noov_m["mean_pnl_bps"] > 0))
                                ),
                                "note": (
                                    "Rolling-z mechanical recentering target; verify against RW_Null_pct and fixed_hedge_rev."
                                    if tgt != "fixed_hedge_rev"
                                    else "Tradable fixed-hedge-ratio spread P&L (RW null = 50.0%)."
                                ),
                            }
                        )

                # 3B. Causal ML Meta-Filter on triggered events (|z| >= 1.5 for sufficient fold sample size)
                # (Also run on |z| >= 2.0 for OLS60/120 & ZSpread60 only if enough samples exist.)
                for thr_ml in (1.5,):
                    # Store pooled chronological OOS predictions across all valid folds
                    oos_idx_parts: list[np.ndarray] = []
                    y_parts: list[np.ndarray] = []
                    pnl_parts: list[np.ndarray] = []
                    preds_store: dict[str, dict[str, list[np.ndarray]]] = {
                        m: {"p": [], "pred": [], "s70": [], "s50": []}
                        for m in ("logistic_l2", "histgb", "ensemble")
                    }
                    folds_used = 0
                    for s in splits:
                        tr_m = s["train_idx"][finite_meta[s["train_idx"]] & (np.abs(z_all[s["train_idx"]]) >= thr_ml)]
                        va_m = s["val_idx"][finite_meta[s["val_idx"]] & (np.abs(z_all[s["val_idx"]]) >= thr_ml)]
                        te_m = s["test_idx"][finite_meta[s["test_idx"]] & (np.abs(z_all[s["test_idx"]]) >= thr_ml)]
                        res = _fit_and_predict_meta(
                            X_meta_all[tr_m],
                            y_all[tr_m],
                            X_meta_all[va_m],
                            y_all[va_m],
                            X_meta_all[te_m],
                        )
                        if res is None:
                            continue
                        folds_used += 1
                        oos_idx_parts.append(te_m)
                        y_parts.append(y_all[te_m])
                        pnl_parts.append(pnl_all[te_m])
                        for m in ("logistic_l2", "histgb", "ensemble"):
                            preds_store[m]["p"].append(res[m]["p_test"])
                            preds_store[m]["pred"].append(res[m]["pred_test"])
                            preds_store[m]["s70"].append(res[m]["sel70_test"])
                            preds_store[m]["s50"].append(res[m]["sel50_test"])

                    if folds_used < 3 or not oos_idx_parts:
                        continue

                    oos_idx_all = np.concatenate(oos_idx_parts)
                    y_oos = np.concatenate(y_parts)
                    pnl_oos = np.concatenate(pnl_parts)
                    unf_pos_rate = float(np.mean(y_oos))
                    cd_all = select_cooldown_indices(oos_idx_all, min_gap=H)

                    for m in ("logistic_l2", "histgb", "ensemble"):
                        p_oos = np.concatenate(preds_store[m]["p"])
                        pred_oos = np.concatenate(preds_store[m]["pred"])
                        s70_oos = np.concatenate(preds_store[m]["s70"])
                        s50_oos = np.concatenate(preds_store[m]["s50"])

                        full_cls = _eval_ml_subset(y_oos, pred_oos, p_oos, unf_pos_rate, pnl_oos)
                        noov_cls = _eval_ml_subset(
                            y_oos[cd_all], pred_oos[cd_all], p_oos[cd_all], float(np.mean(y_oos[cd_all])), pnl_oos[cd_all]
                        )

                        # Val-frozen selective gates (70%, 50% coverage) + cooldown on SELECTED trades
                        g70_full = _eval_selective_gate(y_oos, s70_oos, unf_pos_rate, pnl_oos)
                        s70_idx = oos_idx_all[s70_oos]
                        cd_s70 = select_cooldown_indices(s70_idx, min_gap=H)
                        g70_noov = _eval_selective_gate(
                            y_oos[s70_oos][cd_s70],
                            np.ones(int(cd_s70.sum()), dtype=bool),
                            float(np.mean(y_oos[cd_all])),
                            pnl_oos[s70_oos][cd_s70],
                        )
                        g70_noov["BalAcc_pct"] = _eval_selective_gate(
                            y_oos[cd_all], s70_oos[cd_all], float(np.mean(y_oos[cd_all])), pnl_oos[cd_all]
                        )["gate_BalAcc_pct"]

                        g50_full = _eval_selective_gate(y_oos, s50_oos, unf_pos_rate, pnl_oos)
                        s50_idx = oos_idx_all[s50_oos]
                        cd_s50 = select_cooldown_indices(s50_idx, min_gap=H)
                        g50_noov = _eval_selective_gate(
                            y_oos[s50_oos][cd_s50],
                            np.ones(int(cd_s50.sum()), dtype=bool),
                            float(np.mean(y_oos[cd_all])),
                            pnl_oos[s50_oos][cd_s50],
                        )
                        g50_noov["BalAcc_pct"] = _eval_selective_gate(
                            y_oos[cd_all], s50_oos[cd_all], float(np.mean(y_oos[cd_all])), pnl_oos[cd_all]
                        )["gate_BalAcc_pct"]

                        m_entry = {
                            "id": f"META_{m.upper()}__{spec['name']}__{tgt}__H{H}__thr{thr_ml}",
                            "type": "ml_meta_filter",
                            "model": m,
                            "spec": spec["name"],
                            "pair": spec["pair"],
                            "target": tgt,
                            "horizon": H,
                            "trigger_thr": thr_ml,
                            "folds_used": folds_used,
                            "full_100cov": full_cls,
                            "non_overlap_100cov": noov_cls,
                            "gate_70cov_full": g70_full,
                            "gate_70cov_non_overlap": g70_noov,
                            "gate_50cov_full": g50_full,
                            "gate_50cov_non_overlap": g50_noov,
                        }
                        meta_results.append(m_entry)

                        # Record >= 70% gates with N >= 40
                        for g_label, g_full, g_noov in (
                            ("meta_cov70", g70_full, g70_noov),
                            ("meta_cov50", g50_full, g50_noov),
                        ):
                            if g_full["N"] >= 40 and g_full["Acc_pct"] >= 70.0:
                                rw_null_pct = rw_rates.get(f"{spec['rw_key_prefix']}_thr{thr_ml}_H{H}_{tgt}")
                                achieved_70_plus.append(
                                    {
                                        "id": f"{m_entry['id']}__{g_label}",
                                        "kind": f"ml_meta_filter_{m}_{g_label}",
                                        "pair": spec["pair"],
                                        "spec": spec["name"],
                                        "target": tgt,
                                        "horizon": H,
                                        "threshold_mode": f"thr{thr_ml}_{g_label}",
                                        "N": g_full["N"],
                                        "Acc_pct": g_full["Acc_pct"],
                                        "BalAcc_pct": g_full["BalAcc_pct"],
                                        "ROC_AUC": full_cls["ROC_AUC"],
                                        "BaseRate_pct": g_full["base_rate_unfiltered_pct"],
                                        "RW_Null_pct": rw_null_pct,
                                        "p_vs_50": g_full["p_vs_50"],
                                        "p_vs_base": g_full["p_vs_base"],
                                        "mean_pnl_bps": g_full["mean_pnl_bps"],
                                        "mean_pnl_net_bps": g_full["mean_pnl_net_bps"],
                                        "non_overlap_N": g_noov["N"],
                                        "non_overlap_Acc_pct": g_noov["Acc_pct"],
                                        "non_overlap_BalAcc_pct": g_noov["BalAcc_pct"],
                                        "non_overlap_p_vs_50": g_noov["p_vs_50"],
                                        "non_overlap_p_vs_base": g_noov["p_vs_base"],
                                        "non_overlap_mean_pnl_bps": g_noov["mean_pnl_bps"],
                                        "non_overlap_mean_pnl_net_bps": g_noov["mean_pnl_net_bps"],
                                        "strict_skill_pass_p_vs_base_005": bool(
                                            (g_full["p_vs_base"] is not None and g_full["p_vs_base"] < 0.05)
                                            and (full_cls["ROC_AUC"] is not None and full_cls["ROC_AUC"] >= 0.55)
                                            and (g_full["BalAcc_pct"] >= 53.0)
                                        ),
                                        "note": (
                                            "Meta-filter lift measured against unfiltered triggered base rate; "
                                            "gate_BalAcc_pct evaluates accept/reject across all triggered events."
                                        ),
                                    }
                                )
        print(f"[statarb] ({spec_i}/{len(specs)}) Done {spec['name']} in {time.time() - spec_t0:.2f}s (rules={len(rule_results)}, meta={len(meta_results)})", flush=True)

    # Sort summaries cleanly for reporting
    achieved_70_plus.sort(key=lambda r: (not r["strict_skill_pass_p_vs_base_005"], -r["Acc_pct"], -r["N"]))

    # Best tradable fixed_hedge_rev rule & ML meta-filter (strictly honest P&L view)
    fh_rules = [r for r in rule_results if r["target"] == "fixed_hedge_rev" and r["full_oos"]["N"] >= 40]
    fh_rules_sorted = sorted(fh_rules, key=lambda r: -r["non_overlap"]["Acc_pct"])
    ss_rules = [r for r in rule_results if r["target"] == "signed_spread_rev" and r["full_oos"]["N"] >= 40]
    ss_rules_sorted = sorted(ss_rules, key=lambda r: -r["full_oos"]["Acc_pct"])
    zs_rules = [r for r in rule_results if r["target"] == "z_shrink" and r["full_oos"]["N"] >= 40]
    zs_rules_sorted = sorted(zs_rules, key=lambda r: -r["full_oos"]["Acc_pct"])

    fh_meta = [m for m in meta_results if m["target"] == "fixed_hedge_rev" and m["full_100cov"]["ROC_AUC"] is not None]
    fh_meta_sorted = sorted(fh_meta, key=lambda m: -(m["full_100cov"]["ROC_AUC"] or 0.0))

    elapsed = round(time.time() - t0, 2)

    payload: dict[str, Any] = {
        "study": "AAPL vs QQQ/SPY Causal Statistical Arbitrage & Spread Mean-Reversion",
        "data_file": "raw_data/prices/AAPL_ohlcv_extended.csv",
        "n_rows": n_rows,
        "date_range": [dates[0], dates[-1]],
        "runtime_sec": elapsed,
        "config": {
            "benchmarks": list(BENCHMARKS),
            "ols_windows": list(OLS_WINDOWS),
            "rel_windows": list(REL_WINDOWS),
            "horizons": list(HORIZONS),
            "thresholds": list(THRESHOLDS),
            "min_idx": MIN_IDX,
            "initial_train_val": INITIAL_TRAIN_VAL,
            "test_step": TEST_STEP,
            "val_ratio": VAL_RATIO,
            "cost_bps_round_trip": COST_BPS_RT,
            "meta_features": meta_feature_names,
        },
        "anti_leakage_checks": {
            "prefix_invariance": prefix_check,
            "target_purged_splits": True,
            "train_only_scaler": True,
            "val_only_cutoffs_and_blend": True,
            "non_overlapping_cooldown_min_gap_H": True,
        },
        "pair_diagnostics": pair_diagnostics,
        "walkforward_splits": wf_summary,
        "random_walk_null": rw_null,
        "headline": {
            "n_rule_configs": len(rule_results),
            "n_meta_configs": len(meta_results),
            "n_achieved_70_plus_raw": len(achieved_70_plus),
            "n_achieved_70_plus_strict_skill": sum(1 for r in achieved_70_plus if r["strict_skill_pass_p_vs_base_005"]),
            "best_z_shrink_rule": zs_rules_sorted[0] if zs_rules_sorted else None,
            "best_signed_spread_rule": ss_rules_sorted[0] if ss_rules_sorted else None,
            "best_fixed_hedge_rule_nonoverlap": fh_rules_sorted[0] if fh_rules_sorted else None,
            "best_fixed_hedge_meta_by_auc": fh_meta_sorted[0] if fh_meta_sorted else None,
            "top_5_fixed_hedge_rules_by_nonoverlap_acc": [
                {
                    "id": r["id"],
                    "full_N": r["full_oos"]["N"],
                    "full_Acc_pct": r["full_oos"]["Acc_pct"],
                    "full_p_vs_50": r["full_oos"]["p_vs_50"],
                    "full_p_vs_base": r["full_oos"]["p_vs_base"],
                    "noov_N": r["non_overlap"]["N"],
                    "noov_Acc_pct": r["non_overlap"]["Acc_pct"],
                    "noov_p_vs_50": r["non_overlap"]["p_vs_50"],
                    "noov_mean_pnl_bps": r["non_overlap"]["mean_pnl_bps"],
                    "noov_mean_pnl_net_bps": r["non_overlap"]["mean_pnl_net_bps"],
                    "noov_pf": r["non_overlap"]["profit_factor"],
                }
                for r in fh_rules_sorted[:5]
            ],
            "top_5_fixed_hedge_meta_by_auc": [
                {
                    "id": m["id"],
                    "full_N": m["full_100cov"]["N"],
                    "full_AUC": m["full_100cov"]["ROC_AUC"],
                    "full_Acc_pct": m["full_100cov"]["Acc_pct"],
                    "full_BalAcc_pct": m["full_100cov"]["BalAcc_pct"],
                    "full_p_vs_base": m["full_100cov"]["p_vs_base"],
                    "noov_N": m["non_overlap_100cov"]["N"],
                    "noov_AUC": m["non_overlap_100cov"]["ROC_AUC"],
                    "g50_full_N": m["gate_50cov_full"]["N"],
                    "g50_full_Acc_pct": m["gate_50cov_full"]["Acc_pct"],
                    "g50_full_p_vs_base": m["gate_50cov_full"]["p_vs_base"],
                    "g50_noov_N": m["gate_50cov_non_overlap"]["N"],
                    "g50_noov_Acc_pct": m["gate_50cov_non_overlap"]["Acc_pct"],
                    "g50_noov_mean_pnl_net_bps": m["gate_50cov_non_overlap"]["mean_pnl_net_bps"],
                }
                for m in fh_meta_sorted[:5]
            ],
        },
        "achieved_70_plus": achieved_70_plus,
        "rule_results": rule_results,
        "meta_results": meta_results,
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, allow_nan=False)

    print(f"[statarb] Wrote {OUT_JSON} cleanly (allow_nan=False) in {elapsed}s")
    print(f"[statarb] achieved_70_plus raw={len(achieved_70_plus)}, strict_skill={payload['headline']['n_achieved_70_plus_strict_skill']}")

    if zs_rules_sorted:
        b = zs_rules_sorted[0]
        print(
            f"[statarb] Best z_shrink rule: {b['id']} | "
            f"full N={b['full_oos']['N']} Acc={b['full_oos']['Acc_pct']}% (base={b['full_oos']['BaseRate_uncond_pct']}%, "
            f"RW_null={b['full_oos']['RW_Null_pct']}%, p50={b['full_oos']['p_vs_50']}, pBase={b['full_oos']['p_vs_base']}, pRW={b['full_oos']['p_vs_rw_null']}) | "
            f"noov N={b['non_overlap']['N']} Acc={b['non_overlap']['Acc_pct']}% pRW={b['non_overlap']['p_vs_rw_null']} net_bps={b['non_overlap']['mean_pnl_net_bps']}"
        )
    if ss_rules_sorted:
        b = ss_rules_sorted[0]
        print(
            f"[statarb] Best signed_spread rule: {b['id']} | "
            f"full N={b['full_oos']['N']} Acc={b['full_oos']['Acc_pct']}% (RW_null={b['full_oos']['RW_Null_pct']}%, pBase={b['full_oos']['p_vs_base']}, pRW={b['full_oos']['p_vs_rw_null']}) | "
            f"noov N={b['non_overlap']['N']} Acc={b['non_overlap']['Acc_pct']}%"
        )
    if fh_rules_sorted:
        b = fh_rules_sorted[0]
        print(
            f"[statarb] Best fixed_hedge_rev rule (nonov): {b['id']} | "
            f"full N={b['full_oos']['N']} Acc={b['full_oos']['Acc_pct']}% p50={b['full_oos']['p_vs_50']} | "
            f"noov N={b['non_overlap']['N']} Acc={b['non_overlap']['Acc_pct']}% p50={b['non_overlap']['p_vs_50']} "
            f"gross_bps={b['non_overlap']['mean_pnl_bps']} net_bps={b['non_overlap']['mean_pnl_net_bps']} PF={b['non_overlap']['profit_factor']}"
        )
    if fh_meta_sorted:
        b = fh_meta_sorted[0]
        print(
            f"[statarb] Best fixed_hedge_rev meta (AUC): {b['id']} | "
            f"full AUC={b['full_100cov']['ROC_AUC']} Acc={b['full_100cov']['Acc_pct']}% BalAcc={b['full_100cov']['BalAcc_pct']}% | "
            f"g50_full N={b['gate_50cov_full']['N']} Acc={b['gate_50cov_full']['Acc_pct']}% pBase={b['gate_50cov_full']['p_vs_base']} | "
            f"g50_noov N={b['gate_50cov_non_overlap']['N']} Acc={b['gate_50cov_non_overlap']['Acc_pct']}% net_bps={b['gate_50cov_non_overlap']['mean_pnl_net_bps']}"
        )

    return payload


if __name__ == "__main__":
    run_statarb_study()
