"""
StockSentinel -- Split-Conformal Prediction Intervals & Downside Tail-Risk Classification
---------------------------------------------------------------------------------------
Assets   : AAPL, SPY, QQQ (daily, 2015-2026, raw_data/prices/AAPL_ohlcv_extended.csv)
Protocol : Strictly chronological expanding walk-forward with mandatory horizon purging
           via `src.advanced_targets.make_purged_walkforward_splits` (7 folds, H in {1, 5, 10}).

Anti-leakage guarantees:
  1. Every feature at row `t` is computed strictly causally from rows `<= t` via
     `build_causal_conformal_features(df, close_col=...)` (verified by prefix invariance).
  2. Conditional scale model (HAR-RV + VIX Ridge regression), naive constant-vol std,
     RobustScaler, and classifiers are fitted strictly on `train_idx`.
  3. Split-conformal nonconformity quantiles q_{1-alpha} and optional balanced-accuracy
     thresholds are calibrated strictly on purged `val_idx`.
  4. Test folds (`test_idx`) are strictly held out; zero test-fold tuning or refitting.

Tracks:
  1. Volatility-Normalized Split-Conformal Price Ranges (H in {1, 5, 10}, 1-alpha in {0.75, 0.80, 0.90}):
       - Conditional scale sigma_hat_{t+H} via causal HAR-RV + VIX regression (fit on train)
       - Nonconformity score s_i = |r_{i+H}| / sigma_hat_{i+H} on val
       - Exact finite-sample split-conformal quantile q_{1-alpha}
       - Baselines: Naive Constant-Vol Conformal & Uncalibrated Gaussian (HAR-RV + VIX)
       - Reports realized coverage (all 7 folds + pooled + non-overlapping step=H),
         mean interval width (% vs constant-vol baseline), Winkler score, and
         high-vol vs low-vol conditional coverage (train-median RV20 split).
  2. Causal Downside Tail-Risk Safety Classifier (H in {1, 5, 10}, k in {1.0, 1.5, 2.0}):
       - No-Crash   : r_{t+H} > -k * RV_20_H   where RV_20_H = RV_20_daily * sqrt(H)
       - Safe-Range : |r_{t+H}| <= k * RV_20_H
       - Models     : Always-Safe (Base Rate), Logistic L2, HistGB, Soft Blend (LR+HGB)
       - Reports Acc_pct, BalAcc_pct, ROC_AUC, Brier Skill Score, p_vs_50, p_vs_base,
         non-overlapping step=H metrics, and val-calibrated balanced-threshold metrics.

Output: results/breakthrough_70_conformal.json
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".mpl_cache"))
os.environ.setdefault("KERAS_HOME", str(ROOT / ".mpl_cache"))
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.preprocessing import RobustScaler

from src.advanced_targets import make_purged_walkforward_splits

warnings.filterwarnings("ignore")

DATA_PATH = ROOT / "raw_data" / "prices" / "AAPL_ohlcv_extended.csv"
OUT_PATH = ROOT / "results" / "breakthrough_70_conformal.json"

TICKERS = {"AAPL": "Close", "SPY": "SPY_Close", "QQQ": "QQQ_Close"}
HORIZONS = [1, 5, 10]
COVERAGES = [0.75, 0.80, 0.90]
K_VALUES = [1.0, 1.5, 2.0]
TARGETS = ["no_crash", "safe_range"]

N_FOLDS = 7
MIN_IDX = 260
INITIAL_TRAIN_VAL = 900
TEST_STEP = 250
VAL_RATIO = 0.22
SEED = 42
EPS_LOG = 1e-12
SIGMA_FLOOR_MULT = 0.15

BASE_COMMON_FEATURES = [
    "ret_1d",
    "abs_ret_1d",
    "ret_5d",
    "ret_10d",
    "ret_20d",
    "rv_1d",
    "rv_5d",
    "rv_10d",
    "rv_20d",
    "rv_22d",
    "rv_60d",
    "ewma_vol_94",
    "log_rv_5d",
    "log_rv_20d",
    "log_rv_22d",
    "rv_ratio_5_20",
    "rv_ratio_20_60",
    "vov_20",
    "ret_1d_z",
    "ret_5d_z",
    "px_sma50",
    "px_sma200",
    "drawdown_60",
    "drawdown_252",
    "down_frac_20",
    "min_ret_20_z",
    "vix_daily",
    "log_vix",
    "vix_z_252",
    "vix_chg_5d",
    "vix_chg_20d",
    "vix_rv20_ratio",
    "spy_rv_20d",
    "qqq_rv_20d",
    "tnx_level",
    "tnx_chg_5d",
]
AAPL_OHLC_FEATURES = ["parkinson_20d", "garman_klass_20d", "atr14_pct"]
HAR_BASE_COLS = ["rv_1d", "rv_5d", "rv_22d", "vix_daily"]


# ===========================================================================
# Numeric & JSON Safety Helpers
# ===========================================================================
def _sf(val: Any, ndigits: int = 4) -> float | None:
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


def _binom_p_two_sided(k: int, n: int, p0: float) -> float:
    if n <= 0:
        return 1.0
    p0_c = min(max(float(p0), 1e-6), 1.0 - 1e-6)
    return float(stats.binomtest(int(k), int(n), p=p0_c, alternative="two-sided").pvalue)


def _sanitize_json(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, tuple):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        fv = float(obj)
        if not math.isfinite(fv):
            return None
        return fv
    return obj


# ===========================================================================
# Strictly Causal Feature Builder (every row t depends solely on rows <= t)
# ===========================================================================
def build_causal_conformal_features(
    df: pd.DataFrame,
    close_col: str = "Close",
) -> pd.DataFrame:
    """
    Build strictly causal volatility, HAR-RV, macro, and tail-risk features.

    Every feature at row `t` uses only observations `<= t` (no centered windows,
    no negative shifts, no full-sample normalization).
    """
    if close_col not in df.columns:
        raise ValueError(f"Column '{close_col}' not found in dataframe")

    close = df[close_col].astype(float)
    log_c = np.log(np.clip(close, EPS_LOG, None))
    ret_1d = log_c.diff(1)

    out = pd.DataFrame(index=df.index)
    out["ret_1d"] = ret_1d
    out["abs_ret_1d"] = ret_1d.abs()
    out["ret_5d"] = log_c.diff(5)
    out["ret_10d"] = log_c.diff(10)
    out["ret_20d"] = log_c.diff(20)

    # Daily realized volatility estimates (strictly backward-looking)
    out["rv_1d"] = ret_1d.abs()
    for w in (5, 10, 20, 22, 60):
        out[f"rv_{w}d"] = ret_1d.rolling(w, min_periods=w).std(ddof=1)

    # RiskMetrics EWMA volatility (lambda = 0.94 -> alpha = 0.06, strictly causal)
    ewma_var = (ret_1d.pow(2)).ewm(alpha=0.06, adjust=False, min_periods=20).mean()
    out["ewma_vol_94"] = np.sqrt(np.clip(ewma_var, 0.0, None))

    rv_eps = 1e-6
    out["log_rv_5d"] = np.log(out["rv_5d"].clip(lower=rv_eps))
    out["log_rv_20d"] = np.log(out["rv_20d"].clip(lower=rv_eps))
    out["log_rv_22d"] = np.log(out["rv_22d"].clip(lower=rv_eps))
    out["rv_ratio_5_20"] = out["rv_5d"] / out["rv_20d"].clip(lower=rv_eps)
    out["rv_ratio_20_60"] = out["rv_20d"] / out["rv_60d"].clip(lower=rv_eps)
    out["vov_20"] = out["rv_5d"].rolling(20, min_periods=20).std(ddof=1) / out["rv_20d"].clip(lower=rv_eps)

    # Normalized return shocks & downside context
    out["ret_1d_z"] = ret_1d / out["rv_20d"].clip(lower=rv_eps)
    out["ret_5d_z"] = out["ret_5d"] / (out["rv_20d"].clip(lower=rv_eps) * math.sqrt(5.0))
    out["px_sma50"] = close / close.rolling(50, min_periods=50).mean() - 1.0
    out["px_sma200"] = close / close.rolling(200, min_periods=200).mean() - 1.0
    out["drawdown_60"] = close / close.rolling(60, min_periods=60).max() - 1.0
    out["drawdown_252"] = close / close.rolling(252, min_periods=252).max() - 1.0
    out["down_frac_20"] = (ret_1d < 0.0).astype(float).rolling(20, min_periods=20).mean()
    out["min_ret_20_z"] = ret_1d.rolling(20, min_periods=20).min() / out["rv_20d"].clip(lower=rv_eps)

    # Cross-asset & macro volatility features (available across all 3 assets)
    if "VIX_Close" in df.columns:
        vix = df["VIX_Close"].astype(float).clip(lower=1.0)
        out["vix_daily"] = (vix / 100.0) / math.sqrt(252.0)
        out["log_vix"] = np.log(vix)
        vix_mean = vix.rolling(252, min_periods=252).mean()
        vix_std = vix.rolling(252, min_periods=252).std(ddof=1).clip(lower=1e-6)
        out["vix_z_252"] = (vix - vix_mean) / vix_std
        out["vix_chg_5d"] = np.log(vix).diff(5)
        out["vix_chg_20d"] = np.log(vix).diff(20)
        out["vix_rv20_ratio"] = out["vix_daily"] / out["rv_20d"].clip(lower=rv_eps)
    else:
        out["vix_daily"] = out["rv_20d"]
        out["log_vix"] = out["log_rv_20d"]
        out["vix_z_252"] = 0.0
        out["vix_chg_5d"] = 0.0
        out["vix_chg_20d"] = 0.0
        out["vix_rv20_ratio"] = 1.0

    for sym_col, feat_name in (("SPY_Close", "spy_rv_20d"), ("QQQ_Close", "qqq_rv_20d")):
        if sym_col in df.columns:
            sc = df[sym_col].astype(float).clip(lower=EPS_LOG)
            sr = np.log(sc).diff(1)
            out[feat_name] = sr.rolling(20, min_periods=20).std(ddof=1)
        else:
            out[feat_name] = out["rv_20d"]

    if "TNX_Close" in df.columns:
        tnx = df["TNX_Close"].astype(float)
        out["tnx_level"] = tnx
        out["tnx_chg_5d"] = tnx.diff(5)
    else:
        out["tnx_level"] = 0.0
        out["tnx_chg_5d"] = 0.0

    feat_cols = list(BASE_COMMON_FEATURES)

    # Range-based estimators only for AAPL where full OHLC bars are present
    if close_col == "Close" and all(c in df.columns for c in ("Open", "High", "Low")):
        op = df["Open"].astype(float).clip(lower=EPS_LOG)
        hi = df["High"].astype(float).clip(lower=EPS_LOG)
        lo = df["Low"].astype(float).clip(lower=EPS_LOG)
        cl = close.clip(lower=EPS_LOG)

        hl = np.log(np.maximum(hi / lo, 1.0))
        co = np.log(cl / op)
        pk_var = (hl.pow(2) / (4.0 * math.log(2.0))).rolling(20, min_periods=20).mean()
        out["parkinson_20d"] = np.sqrt(np.clip(pk_var, 0.0, None))

        gk_term = 0.5 * hl.pow(2) - (2.0 * math.log(2.0) - 1.0) * co.pow(2)
        gk_var = gk_term.rolling(20, min_periods=20).mean().clip(lower=0.0)
        out["garman_klass_20d"] = np.sqrt(gk_var)

        prev_cl = cl.shift(1)
        tr = pd.concat(
            [hi - lo, (hi - prev_cl).abs(), (lo - prev_cl).abs()],
            axis=1,
        ).max(axis=1)
        out["atr14_pct"] = tr.rolling(14, min_periods=14).mean() / cl
        feat_cols.extend(AAPL_OHLC_FEATURES)

    out = out.replace([np.inf, -np.inf], np.nan)
    return out[feat_cols]


def verify_prefix_invariance(df: pd.DataFrame) -> dict[str, Any]:
    """Check that truncating df at earlier cutoffs produces identical causal features."""
    results: dict[str, Any] = {}
    all_ok = True
    cutoffs = [1000, 2000]
    for ticker, col in TICKERS.items():
        full = build_causal_conformal_features(df, close_col=col)
        ticker_ok = True
        max_abs_diff = 0.0
        for cut in cutoffs:
            pref = build_causal_conformal_features(df.iloc[:cut].copy(), close_col=col)
            a = full.iloc[:cut].to_numpy(dtype=np.float64)
            b = pref.to_numpy(dtype=np.float64)
            nan_match = bool(np.array_equal(np.isnan(a), np.isnan(b)))
            valid = ~np.isnan(a)
            diff = float(np.max(np.abs(a[valid] - b[valid]))) if np.any(valid) else 0.0
            max_abs_diff = max(max_abs_diff, diff)
            if not nan_match or diff > 1e-12:
                ticker_ok = False
        all_ok = all_ok and ticker_ok
        results[ticker] = {
            "passed": ticker_ok,
            "max_abs_diff": float(max_abs_diff),
            "n_features": int(full.shape[1]),
        }
    return {"all_passed": all_ok, "cutoffs": cutoffs, "by_ticker": results}


# ===========================================================================
# Forward Targets (strictly purged by horizon H inside walk-forward splits)
# ===========================================================================
def _compute_forward_log_returns(close: np.ndarray, horizon: int) -> np.ndarray:
    """r_{t+H} = ln(Close[t+H] / Close[t]) for valid t <= n - H - 1."""
    n = len(close)
    ret = np.full(n, np.nan, dtype=np.float64)
    c = np.clip(close, EPS_LOG, None)
    ret[: n - horizon] = np.log(c[horizon:] / c[: n - horizon])
    return ret


def _compute_forward_rms_scale(close: np.ndarray, horizon: int) -> np.ndarray:
    """
    Forward realized return scale over [t+1 .. t+H]:
      sigma_{t+H} = sqrt(sum_{j=1}^H r_{t+j}^2)
    For H=1 this equals |r_{t+1}|. Uses only prices inside [t .. t+H].
    """
    n = len(close)
    r1 = np.zeros(n, dtype=np.float64)
    c = np.clip(close, EPS_LOG, None)
    r1[1:] = np.log(c[1:] / c[:-1])
    sq = r1 * r1
    cs = np.concatenate([[0.0], np.cumsum(sq)])
    scale = np.full(n, np.nan, dtype=np.float64)
    # Sum over j = t+1 .. t+H is cs[t+H+1] - cs[t+1]
    max_t = n - horizon
    scale[:max_t] = np.sqrt(np.maximum(cs[horizon + 1 : max_t + horizon + 1] - cs[1 : max_t + 1], 0.0))
    return scale


# ===========================================================================
# Split-Conformal Helper & Interval Metrics
# ===========================================================================
def _conformal_quantile(scores: np.ndarray, coverage: float) -> float:
    """
    Exact finite-sample split-conformal quantile:
      k = ceil((n + 1) * coverage), clamped to [1, n].
    """
    s = np.sort(np.asarray(scores, dtype=np.float64))
    n = len(s)
    if n == 0:
        return 1.0
    rank = int(math.ceil((n + 1) * coverage))
    rank = min(max(rank, 1), n)
    return float(s[rank - 1])


def _winkler_score_pct(abs_ret: np.ndarray, half_width_log: np.ndarray, alpha: float) -> float:
    """
    Interval Winkler score on log-returns converted to percentage units (lower is better).
    WS = 2*hw + (2/alpha) * max(|r| - hw, 0)
    """
    miss = np.maximum(abs_ret - half_width_log, 0.0)
    ws = 2.0 * half_width_log + (2.0 / alpha) * miss
    return float(np.mean(ws) * 100.0)


def _interval_summary(
    r_true: np.ndarray,
    hw_log: np.ndarray,
    target_cov: float,
    high_vol_mask: np.ndarray,
    nov_mask: np.ndarray,
    baseline_width_pct: float | None = None,
) -> dict[str, Any]:
    abs_r = np.abs(r_true)
    covered = abs_r <= hw_log
    n = len(r_true)
    n_cov = int(np.sum(covered))
    cov_pct = 100.0 * n_cov / max(n, 1)
    gap_pp = cov_pct - 100.0 * target_cov
    p_two_sided = _binom_p_two_sided(n_cov, n, target_cov)

    # Full price interval width as % of spot Close[t]: exp(+hw) - exp(-hw)
    width_pct_arr = 100.0 * (np.exp(np.clip(hw_log, 0.0, 2.0)) - np.exp(-np.clip(hw_log, 0.0, 2.0)))
    mean_width_pct = float(np.mean(width_pct_arr))
    median_width_pct = float(np.median(width_pct_arr))
    mean_hw_pct = float(np.mean(hw_log) * 100.0)

    alpha = 1.0 - target_cov
    ws_pct = _winkler_score_pct(abs_r, hw_log, alpha)

    # Conditional coverage (Low-Vol vs High-Vol regimes split by train-median RV20)
    lv_mask = ~high_vol_mask
    cov_hv = 100.0 * float(np.mean(covered[high_vol_mask])) if np.any(high_vol_mask) else None
    cov_lv = 100.0 * float(np.mean(covered[lv_mask])) if np.any(lv_mask) else None
    cond_gap = abs(cov_hv - cov_lv) if (cov_hv is not None and cov_lv is not None) else None

    # Non-overlapping step=H subset
    n_nov = int(np.sum(nov_mask))
    n_nov_cov = int(np.sum(covered[nov_mask])) if n_nov > 0 else 0
    nov_cov_pct = 100.0 * n_nov_cov / max(n_nov, 1)
    nov_gap_pp = nov_cov_pct - 100.0 * target_cov
    nov_p_two = _binom_p_two_sided(n_nov_cov, n_nov, target_cov)

    width_ratio_vs_base = (
        mean_width_pct / baseline_width_pct
        if (baseline_width_pct is not None and baseline_width_pct > 1e-12)
        else None
    )
    width_reduction_pct = (
        100.0 * (1.0 - width_ratio_vs_base)
        if width_ratio_vs_base is not None
        else None
    )

    return {
        "N_OOS": n,
        "target_cov_pct": round(100.0 * target_cov, 1),
        "realized_cov_pct": round(cov_pct, 2),
        "cov_gap_pp": round(gap_pp, 2),
        "abs_cov_gap_pp": round(abs(gap_pp), 2),
        "binom_p_two_sided": round(p_two_sided, 6),
        "mean_width_pct": round(mean_width_pct, 3),
        "median_width_pct": round(median_width_pct, 3),
        "mean_half_width_pct": round(mean_hw_pct, 3),
        "width_ratio_vs_const_vol": _sf(width_ratio_vs_base, 4),
        "width_reduction_vs_const_vol_pct": _sf(width_reduction_pct, 2),
        "winkler_score_pct": round(ws_pct, 3),
        "high_vol_cov_pct": _sf(cov_hv, 2),
        "low_vol_cov_pct": _sf(cov_lv, 2),
        "high_low_vol_gap_pp": _sf(cond_gap, 2),
        "non_overlap_N": n_nov,
        "non_overlap_cov_pct": round(nov_cov_pct, 2),
        "non_overlap_gap_pp": round(nov_gap_pp, 2),
        "non_overlap_binom_p": round(nov_p_two, 6),
    }


# ===========================================================================
# Track 1: Volatility-Normalized Split-Conformal Price Ranges
# ===========================================================================
def run_track1_conformal_ranges(
    df: pd.DataFrame,
    feats: pd.DataFrame,
    close_col: str,
    dates: list[str],
    horizon: int,
) -> dict[str, Any]:
    close = df[close_col].astype(float).to_numpy()
    r_fwd = _compute_forward_log_returns(close, horizon)
    scale_fwd = _compute_forward_rms_scale(close, horizon)
    rv20_daily = feats["rv_20d"].astype(float).to_numpy()

    har_cols = list(HAR_BASE_COLS)
    if "parkinson_20d" in feats.columns:
        har_cols.append("parkinson_20d")
    if "ewma_vol_94" in feats.columns:
        har_cols.append("ewma_vol_94")

    # Horizon-scaled HAR-RV + VIX design matrix (strictly causal)
    X_har_raw = feats[har_cols].astype(float).to_numpy()
    scale_mult = np.array(
        [
            math.sqrt(horizon),
            math.sqrt(horizon),
            math.sqrt(horizon),
            math.sqrt(horizon),
        ]
        + [math.sqrt(horizon)] * (len(har_cols) - 4),
        dtype=np.float64,
    )
    X_har = X_har_raw * scale_mult[None, :]

    splits = make_purged_walkforward_splits(
        n_rows=len(df),
        initial_train_val=INITIAL_TRAIN_VAL,
        test_step=TEST_STEP,
        horizon=horizon,
        val_ratio=VAL_RATIO,
        min_idx=MIN_IDX,
        max_folds=N_FOLDS,
    )

    # Storage across all 7 purged test folds
    r_oos_all: list[np.ndarray] = []
    hv_oos_all: list[np.ndarray] = []
    nov_oos_all: list[np.ndarray] = []
    sigma_har_oos_all: list[np.ndarray] = []
    sigma_const_oos_all: list[np.ndarray] = []

    hw_store: dict[str, dict[str, list[np.ndarray]]] = {
        m: {f"{int(round(100 * c))}": [] for c in COVERAGES}
        for m in ("har_conformal", "const_conformal", "har_gaussian")
    }
    fold_records: dict[str, list[dict[str, Any]]] = {
        f"{int(round(100 * c))}": [] for c in COVERAGES
    }
    scale_corr_folds: list[float] = []
    scale_r2_folds: list[float] = []

    for sp in splits:
        tr, va, te = sp["train_idx"], sp["val_idx"], sp["test_idx"]
        assert int(tr.max()) + horizon <= int(va.min())
        assert int(va.max()) + horizon <= int(te.min())

        # Fit HAR-RV + VIX scale regression strictly on train_idx
        # Target: realized RMS return scale over [t+1..t+H] (positive, horizon-aligned)
        scaler = RobustScaler()
        scaler.fit(X_har[tr])
        X_tr = np.clip(scaler.transform(X_har[tr]), -8.0, 8.0)
        X_va = np.clip(scaler.transform(X_har[va]), -8.0, 8.0)
        X_te = np.clip(scaler.transform(X_har[te]), -8.0, 8.0)

        y_tr_scale = scale_fwd[tr]
        y_va_scale = scale_fwd[va]
        y_te_scale = scale_fwd[te]

        # Positive scale regression: Ridge on log(scale + eps) is robust to fat tails
        eps_s = max(float(np.median(y_tr_scale)) * 0.25, 1e-4)
        reg = Ridge(alpha=25.0)
        reg.fit(X_tr, np.log(y_tr_scale + eps_s))

        # Multiplicative smearing bias factor fitted on train residuals
        pred_log_tr = reg.predict(X_tr)
        sigma_floor = max(float(np.median(y_tr_scale)) * SIGMA_FLOOR_MULT, 1e-4)
        sigma_cap = float(np.percentile(y_tr_scale, 99.5)) * 2.5

        def _predict_sigma(Xm: np.ndarray) -> np.ndarray:
            raw = np.exp(np.clip(reg.predict(Xm), -10.0, 1.0)) - eps_s
            return np.clip(raw, sigma_floor, sigma_cap)

        sig_tr = _predict_sigma(X_tr)
        sig_va = _predict_sigma(X_va)
        sig_te = _predict_sigma(X_te)

        # Log-scale alignment diagnostic on test (descriptive only)
        if np.std(sig_te) > 1e-12 and np.std(y_te_scale) > 1e-12:
            sp_r = float(stats.spearmanr(sig_te, y_te_scale).statistic)
            if math.isfinite(sp_r):
                scale_corr_folds.append(sp_r)
        # OOS R^2 of predicted log scale vs realized log scale
        lt = np.log(y_te_scale + eps_s)
        lp = np.log(sig_te + eps_s)
        denom = float(np.sum((lt - float(np.mean(np.log(y_tr_scale + eps_s)))) ** 2))
        if denom > 1e-12:
            scale_r2_folds.append(1.0 - float(np.sum((lt - lp) ** 2)) / denom)

        # Naive constant-vol baseline fitted strictly on train_idx
        sig_const = max(float(np.std(r_fwd[tr], ddof=1)), sigma_floor)
        sig_const_va = np.full(len(va), sig_const, dtype=np.float64)
        sig_const_te = np.full(len(te), sig_const, dtype=np.float64)

        # Nonconformity scores strictly on purged val_idx
        s_har_va = np.abs(r_fwd[va]) / sig_va
        s_const_va = np.abs(r_fwd[va]) / sig_const_va

        # Train-median RV20 defines High-Vol vs Low-Vol regime causally
        rv20_med_tr = float(np.median(rv20_daily[tr]))
        hv_te = rv20_daily[te] >= rv20_med_tr

        # Non-overlapping subsample (step = H within fold test_idx)
        nov_te = np.zeros(len(te), dtype=bool)
        nov_te[::horizon] = True

        r_oos_all.append(r_fwd[te])
        hv_oos_all.append(hv_te)
        nov_oos_all.append(nov_te)
        sigma_har_oos_all.append(sig_te)
        sigma_const_oos_all.append(sig_const_te)

        # Calibrate quantiles on val_idx and evaluate on test_idx
        for cov in COVERAGES:
            ck = f"{int(round(100 * cov))}"
            q_har = _conformal_quantile(s_har_va, cov)
            q_const = _conformal_quantile(s_const_va, cov)
            z_norm = float(stats.norm.ppf(0.5 + 0.5 * cov))

            hw_har = q_har * sig_te
            hw_const = q_const * sig_const_te
            hw_gauss = z_norm * sig_te

            hw_store["har_conformal"][ck].append(hw_har)
            hw_store["const_conformal"][ck].append(hw_const)
            hw_store["har_gaussian"][ck].append(hw_gauss)

            abs_r_te = np.abs(r_fwd[te])
            cov_har_f = 100.0 * float(np.mean(abs_r_te <= hw_har))
            cov_const_f = 100.0 * float(np.mean(abs_r_te <= hw_const))
            cov_gauss_f = 100.0 * float(np.mean(abs_r_te <= hw_gauss))
            w_har_f = float(np.mean(100.0 * (np.exp(np.clip(hw_har, 0, 2)) - np.exp(-np.clip(hw_har, 0, 2)))))
            w_const_f = float(np.mean(100.0 * (np.exp(np.clip(hw_const, 0, 2)) - np.exp(-np.clip(hw_const, 0, 2)))))
            ws_har_f = _winkler_score_pct(abs_r_te, hw_har, 1.0 - cov)
            ws_const_f = _winkler_score_pct(abs_r_te, hw_const, 1.0 - cov)

            fold_records[ck].append(
                {
                    "fold": int(sp["fold"]),
                    "test_start": dates[int(te[0])],
                    "test_end": dates[int(te[-1])],
                    "N_train": int(len(tr)),
                    "N_val": int(len(va)),
                    "N_test": int(len(te)),
                    "q_har_val": round(q_har, 4),
                    "q_const_val": round(q_const, 4),
                    "sigma_const_pct": round(100.0 * sig_const, 3),
                    "mean_sigma_har_pct": round(100.0 * float(np.mean(sig_te)), 3),
                    "har_conformal_cov_pct": round(cov_har_f, 2),
                    "const_conformal_cov_pct": round(cov_const_f, 2),
                    "har_gaussian_cov_pct": round(cov_gauss_f, 2),
                    "har_mean_width_pct": round(w_har_f, 3),
                    "const_mean_width_pct": round(w_const_f, 3),
                    "har_winkler_pct": round(ws_har_f, 3),
                    "const_winkler_pct": round(ws_const_f, 3),
                }
            )

    r_cat = np.concatenate(r_oos_all)
    hv_cat = np.concatenate(hv_oos_all)
    nov_cat = np.concatenate(nov_oos_all)

    by_coverage: dict[str, Any] = {}
    for cov in COVERAGES:
        ck = f"{int(round(100 * cov))}"
        hw_har_cat = np.concatenate(hw_store["har_conformal"][ck])
        hw_const_cat = np.concatenate(hw_store["const_conformal"][ck])
        hw_gauss_cat = np.concatenate(hw_store["har_gaussian"][ck])

        base_m = _interval_summary(r_cat, hw_const_cat, cov, hv_cat, nov_cat, baseline_width_pct=None)
        base_width = base_m["mean_width_pct"]
        har_m = _interval_summary(r_cat, hw_har_cat, cov, hv_cat, nov_cat, baseline_width_pct=base_width)
        gauss_m = _interval_summary(r_cat, hw_gauss_cat, cov, hv_cat, nov_cat, baseline_width_pct=base_width)

        har_fold_covs = [f["har_conformal_cov_pct"] for f in fold_records[ck]]
        const_fold_covs = [f["const_conformal_cov_pct"] for f in fold_records[ck]]
        gauss_fold_covs = [f["har_gaussian_cov_pct"] for f in fold_records[ck]]

        ws_imp_pct = (
            100.0 * (base_m["winkler_score_pct"] - har_m["winkler_score_pct"]) / max(base_m["winkler_score_pct"], 1e-9)
        )
        har_m["winkler_improvement_vs_const_pct"] = round(ws_imp_pct, 2)
        har_m["fold_cov_mean_pct"] = round(float(np.mean(har_fold_covs)), 2)
        har_m["fold_cov_std_pct"] = round(float(np.std(har_fold_covs, ddof=1)), 2)
        har_m["fold_cov_min_pct"] = round(float(np.min(har_fold_covs)), 2)
        har_m["fold_cov_max_pct"] = round(float(np.max(har_fold_covs)), 2)

        base_m["fold_cov_mean_pct"] = round(float(np.mean(const_fold_covs)), 2)
        base_m["fold_cov_std_pct"] = round(float(np.std(const_fold_covs, ddof=1)), 2)
        base_m["fold_cov_min_pct"] = round(float(np.min(const_fold_covs)), 2)
        base_m["fold_cov_max_pct"] = round(float(np.max(const_fold_covs)), 2)

        gauss_m["fold_cov_mean_pct"] = round(float(np.mean(gauss_fold_covs)), 2)
        gauss_m["fold_cov_std_pct"] = round(float(np.std(gauss_fold_covs, ddof=1)), 2)
        gauss_m["fold_cov_min_pct"] = round(float(np.min(gauss_fold_covs)), 2)
        gauss_m["fold_cov_max_pct"] = round(float(np.max(gauss_fold_covs)), 2)

        by_coverage[f"{ck}pct"] = {
            "target_coverage": cov,
            "har_vix_split_conformal": har_m,
            "naive_const_vol_conformal": base_m,
            "har_vix_gaussian_uncalibrated": gauss_m,
            "per_fold": fold_records[ck],
        }

    return {
        "horizon_days": int(horizon),
        "n_folds": len(splits),
        "N_OOS": int(len(r_cat)),
        "non_overlap_N": int(np.sum(nov_cat)),
        "har_features": har_cols,
        "scale_forecast_diagnostics": {
            "mean_fold_spearman": _sf(np.mean(scale_corr_folds) if scale_corr_folds else None, 4),
            "mean_fold_log_r2": _sf(np.mean(scale_r2_folds) if scale_r2_folds else None, 4),
        },
        "by_coverage": by_coverage,
    }


# ===========================================================================
# Track 2: Causal Downside Tail-Risk Safety Classifier
# ===========================================================================
def _eval_tail_classifier(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    y_pred: np.ndarray,
    base_rate_tr: float,
    nov_mask: np.ndarray,
) -> dict[str, Any]:
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    y_prob = np.clip(np.asarray(y_prob, dtype=np.float64), 0.0, 1.0)
    n = len(y_true)
    correct = int(np.sum(y_true == y_pred))
    acc = 100.0 * correct / max(n, 1)
    oos_pos_rate = float(np.mean(y_true))
    maj_rate = max(oos_pos_rate, 1.0 - oos_pos_rate)

    if len(np.unique(y_true)) == 2:
        bal_acc = 100.0 * float(balanced_accuracy_score(y_true, y_pred))
        auc = _sf(roc_auc_score(y_true, y_prob), 4)
        tp = int(np.sum((y_true == 1) & (y_pred == 1)))
        fn = int(np.sum((y_true == 1) & (y_pred == 0)))
        tn = int(np.sum((y_true == 0) & (y_pred == 0)))
        fp = int(np.sum((y_true == 0) & (y_pred == 1)))
        tpr = 100.0 * tp / max(tp + fn, 1)
        tnr = 100.0 * tn / max(tn + fp, 1)
    else:
        bal_acc = 50.0
        auc = None
        tpr = 100.0 if int(np.mean(y_pred == y_true)) == 1 else 0.0
        tnr = None

    brier = float(np.mean((y_prob - y_true) ** 2))
    brier_ref = float(np.mean((np.full(n, base_rate_tr) - y_true) ** 2))
    bss = 1.0 - brier / brier_ref if brier_ref > 1e-12 else 0.0

    # Non-overlapping step=H subsample
    yt_nov = y_true[nov_mask]
    yp_nov = y_pred[nov_mask]
    pr_nov = y_prob[nov_mask]
    n_nov = len(yt_nov)
    corr_nov = int(np.sum(yt_nov == yp_nov))
    acc_nov = 100.0 * corr_nov / max(n_nov, 1)
    pos_nov = float(np.mean(yt_nov)) if n_nov > 0 else 0.0
    maj_nov = max(pos_nov, 1.0 - pos_nov)
    if len(np.unique(yt_nov)) == 2:
        bal_nov = 100.0 * float(balanced_accuracy_score(yt_nov, yp_nov))
        auc_nov = _sf(roc_auc_score(yt_nov, pr_nov), 4)
    else:
        bal_nov = 50.0
        auc_nov = None

    return {
        "N": int(n),
        "Acc_pct": round(acc, 2),
        "BalAcc_pct": round(bal_acc, 2),
        "ROC_AUC": auc,
        "TPR_safe_pct": _sf(tpr, 2),
        "TNR_tail_pct": _sf(tnr, 2),
        "base_rate_pos_pct": round(100.0 * oos_pos_rate, 2),
        "base_rate_maj_pct": round(100.0 * maj_rate, 2),
        "lift_vs_base_pp": round(acc - 100.0 * maj_rate, 2),
        "pred_pos_share_pct": round(100.0 * float(np.mean(y_pred)), 2),
        "brier": round(brier, 5),
        "brier_skill_score": round(bss, 4),
        "p_vs_50": round(_binom_p_greater(correct, n, 0.5), 6),
        "p_vs_base": round(_binom_p_greater(correct, n, maj_rate), 6),
        "non_overlap_N": int(n_nov),
        "non_overlap_Acc_pct": round(acc_nov, 2),
        "non_overlap_BalAcc_pct": round(bal_nov, 2),
        "non_overlap_ROC_AUC": auc_nov,
        "non_overlap_base_maj_pct": round(100.0 * maj_nov, 2),
        "non_overlap_p_vs_50": round(_binom_p_greater(corr_nov, n_nov, 0.5), 6),
        "non_overlap_p_vs_base": round(_binom_p_greater(corr_nov, n_nov, maj_nov), 6),
    }


def _calibrate_bal_threshold(y_val: np.ndarray, p_val: np.ndarray) -> float:
    """Select probability cutoff strictly on val_idx maximizing balanced accuracy."""
    if len(np.unique(y_val)) < 2:
        return 0.50
    best_t = float(np.mean(y_val))
    best_bal = -1.0
    grid = np.unique(np.concatenate([np.linspace(0.20, 0.98, 40), np.quantile(p_val, np.linspace(0.05, 0.95, 19))]))
    for t in grid:
        pred = (p_val >= t).astype(int)
        bal = float(balanced_accuracy_score(y_val, pred))
        if bal > best_bal:
            best_bal = bal
            best_t = float(t)
    return best_t


def _fit_predict_prob(clf: Any, X_tr: np.ndarray, y_tr: np.ndarray, X_va: np.ndarray, X_te: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if len(np.unique(y_tr)) < 2:
        const_p = float(y_tr[0])
        return np.full(len(X_va), const_p), np.full(len(X_te), const_p)
    clf.fit(X_tr, y_tr)
    return clf.predict_proba(X_va)[:, 1], clf.predict_proba(X_te)[:, 1]


def run_track2_tail_risk(
    df: pd.DataFrame,
    feats: pd.DataFrame,
    close_col: str,
    horizon: int,
    k_val: float,
    target_kind: str,
) -> dict[str, Any]:
    close = df[close_col].astype(float).to_numpy()
    r_fwd = _compute_forward_log_returns(close, horizon)
    rv20_h = feats["rv_20d"].astype(float).to_numpy() * math.sqrt(horizon)
    X_raw = feats.to_numpy(dtype=np.float64)

    if target_kind == "no_crash":
        y_all = (r_fwd > -k_val * rv20_h).astype(int)
    elif target_kind == "safe_range":
        y_all = (np.abs(r_fwd) <= k_val * rv20_h).astype(int)
    else:
        raise ValueError(f"Unknown target_kind: {target_kind}")

    splits = make_purged_walkforward_splits(
        n_rows=len(df),
        initial_train_val=INITIAL_TRAIN_VAL,
        test_step=TEST_STEP,
        horizon=horizon,
        val_ratio=VAL_RATIO,
        min_idx=MIN_IDX,
        max_folds=N_FOLDS,
    )

    model_names = ["always_safe", "logistic_l2", "hist_gb", "soft_blend"]
    p_store: dict[str, list[np.ndarray]] = {m: [] for m in model_names}
    pred_050_store: dict[str, list[np.ndarray]] = {m: [] for m in model_names}
    pred_bal_store: dict[str, list[np.ndarray]] = {m: [] for m in ("logistic_l2", "hist_gb", "soft_blend")}
    y_store: list[np.ndarray] = []
    nov_store: list[np.ndarray] = []
    tr_base_store: list[np.ndarray] = []

    for sp in splits:
        tr, va, te = sp["train_idx"], sp["val_idx"], sp["test_idx"]
        scaler = RobustScaler()
        scaler.fit(X_raw[tr])
        X_tr = np.clip(scaler.transform(X_raw[tr]), -8.0, 8.0)
        X_va = np.clip(scaler.transform(X_raw[va]), -8.0, 8.0)
        X_te = np.clip(scaler.transform(X_raw[te]), -8.0, 8.0)
        y_tr, y_va, y_te = y_all[tr], y_all[va], y_all[te]

        base_tr = float(np.mean(y_tr))
        p_store["always_safe"].append(np.full(len(te), base_tr, dtype=np.float64))
        pred_050_store["always_safe"].append(np.ones(len(te), dtype=int) if base_tr >= 0.5 else np.zeros(len(te), dtype=int))

        lr = LogisticRegression(C=0.1, max_iter=400, random_state=SEED)
        p_lr_va, p_lr_te = _fit_predict_prob(lr, X_tr, y_tr, X_va, X_te)

        hgb = HistGradientBoostingClassifier(
            max_depth=3,
            learning_rate=0.05,
            max_iter=70,
            min_samples_leaf=30,
            l2_regularization=2.0,
            random_state=SEED,
        )
        p_hgb_va, p_hgb_te = _fit_predict_prob(hgb, X_tr, y_tr, X_va, X_te)

        p_bl_va = 0.5 * p_lr_va + 0.5 * p_hgb_va
        p_bl_te = 0.5 * p_lr_te + 0.5 * p_hgb_te

        for mname, pv, pt in (
            ("logistic_l2", p_lr_va, p_lr_te),
            ("hist_gb", p_hgb_va, p_hgb_te),
            ("soft_blend", p_bl_va, p_bl_te),
        ):
            p_store[mname].append(pt)
            pred_050_store[mname].append((pt >= 0.50).astype(int))
            tau_bal = _calibrate_bal_threshold(y_va, pv)
            pred_bal_store[mname].append((pt >= tau_bal).astype(int))

        nov_te = np.zeros(len(te), dtype=bool)
        nov_te[::horizon] = True
        nov_store.append(nov_te)
        y_store.append(y_te)
        tr_base_store.append(np.full(len(te), base_tr, dtype=np.float64))

    y_cat = np.concatenate(y_store)
    nov_cat = np.concatenate(nov_store)
    base_tr_cat = float(np.mean(np.concatenate(tr_base_store)))

    models_out: dict[str, Any] = {}
    for mname in model_names:
        p_cat = np.concatenate(p_store[mname])
        pr_cat = np.concatenate(pred_050_store[mname])
        m_std = _eval_tail_classifier(y_cat, p_cat, pr_cat, base_tr_cat, nov_cat)
        entry: dict[str, Any] = {"default_050": m_std}
        if mname in pred_bal_store:
            pr_bal = np.concatenate(pred_bal_store[mname])
            entry["val_balanced_threshold"] = _eval_tail_classifier(y_cat, p_cat, pr_bal, base_tr_cat, nov_cat)
        models_out[mname] = entry

    return {
        "target": target_kind,
        "horizon_days": int(horizon),
        "k_sigma": float(k_val),
        "event_definition": (
            f"r_{{t+{horizon}}} > -{k_val:.1f} * RV_20 * sqrt({horizon})"
            if target_kind == "no_crash"
            else f"|r_{{t+{horizon}}}| <= {k_val:.1f} * RV_20 * sqrt({horizon})"
        ),
        "n_folds": len(splits),
        "N_OOS": int(len(y_cat)),
        "oos_positive_rate_pct": round(100.0 * float(np.mean(y_cat)), 2),
        "train_mean_positive_rate_pct": round(100.0 * base_tr_cat, 2),
        "models": models_out,
    }


# ===========================================================================
# Main Pipeline
# ===========================================================================
def main() -> dict[str, Any]:
    t0 = time.time()
    print("=== StockSentinel: Split-Conformal Ranges & Downside Tail-Risk ===", flush=True)

    df = pd.read_csv(DATA_PATH)
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values("Date").reset_index(drop=True)
    dates = df["Date"].dt.strftime("%Y-%m-%d").tolist()
    print(f"Loaded {DATA_PATH.name}: shape={df.shape}, {dates[0]} .. {dates[-1]}", flush=True)

    # Automated prefix-invariance verification
    pref_check = verify_prefix_invariance(df)
    print(f"Prefix-invariance check: all_passed={pref_check['all_passed']}", flush=True)
    assert pref_check["all_passed"], f"Prefix invariance failed: {pref_check}"

    # Precompute causal features once per ticker
    feats_by_ticker: dict[str, pd.DataFrame] = {}
    for ticker, col in TICKERS.items():
        ft = build_causal_conformal_features(df, close_col=col)
        assert np.isfinite(ft.iloc[MIN_IDX:].to_numpy(dtype=np.float64)).all(), (
            f"Non-finite features detected for {ticker} after MIN_IDX={MIN_IDX}"
        )
        feats_by_ticker[ticker] = ft

    # Fold schedule summary
    folds_meta: dict[str, list[dict[str, Any]]] = {}
    for h in HORIZONS:
        sp = make_purged_walkforward_splits(
            n_rows=len(df),
            initial_train_val=INITIAL_TRAIN_VAL,
            test_step=TEST_STEP,
            horizon=h,
            val_ratio=VAL_RATIO,
            min_idx=MIN_IDX,
            max_folds=N_FOLDS,
        )
        folds_meta[f"H{h}"] = [
            {
                "fold": int(s["fold"]),
                "train_range": [int(s["train_idx"][0]), int(s["train_idx"][-1])],
                "val_range": [int(s["val_idx"][0]), int(s["val_idx"][-1])],
                "test_range": [int(s["test_idx"][0]), int(s["test_idx"][-1])],
                "test_dates": [dates[int(s["test_idx"][0])], dates[int(s["test_idx"][-1])]],
                "purge_gap": int(s["purge_gap"]),
                "purge_ok": bool(
                    int(s["train_idx"].max()) + h <= int(s["val_idx"].min())
                    and int(s["val_idx"].max()) + h <= int(s["test_idx"].min())
                ),
            }
            for s in sp
        ]

    # Track 1: Volatility-Normalized Split-Conformal Price Ranges
    track1: dict[str, Any] = {}
    for ticker, col in TICKERS.items():
        track1[ticker] = {}
        for h in HORIZONS:
            res = run_track1_conformal_ranges(df, feats_by_ticker[ticker], col, dates, h)
            track1[ticker][f"H{h}"] = res
            c80 = res["by_coverage"]["80pct"]["har_vix_split_conformal"]
            b80 = res["by_coverage"]["80pct"]["naive_const_vol_conformal"]
            c90 = res["by_coverage"]["90pct"]["har_vix_split_conformal"]
            c75 = res["by_coverage"]["75pct"]["har_vix_split_conformal"]
            print(
                f"  [Track1 | {ticker:4s} H={h:2d}D] "
                f"Cov75={c75['realized_cov_pct']:5.2f}% | "
                f"Cov80={c80['realized_cov_pct']:5.2f}% (w={c80['mean_width_pct']:.2f}% vs {b80['mean_width_pct']:.2f}%, "
                f"WS_imp={c80['winkler_improvement_vs_const_pct']:+.2f}%) | "
                f"Cov90={c90['realized_cov_pct']:5.2f}% | "
                f"rho={res['scale_forecast_diagnostics']['mean_fold_spearman']}",
                flush=True,
            )

    # Track 2: Causal Downside Tail-Risk Safety Classifier
    track2: dict[str, Any] = {}
    for ticker, col in TICKERS.items():
        track2[ticker] = {}
        for target_kind in TARGETS:
            track2[ticker][target_kind] = {}
            for h in HORIZONS:
                track2[ticker][target_kind][f"H{h}"] = {}
                for k_val in K_VALUES:
                    key = f"k{k_val:.1f}".replace(".", "p")
                    res = run_track2_tail_risk(df, feats_by_ticker[ticker], col, h, k_val, target_kind)
                    track2[ticker][target_kind][f"H{h}"][key] = res
        print(f"  [Track2 | {ticker:4s}] completed all targets x horizons x k ({time.time() - t0:.1f}s)", flush=True)

    # Separate achieved_70_plus honestly into calibrated coverage vs balanced skill vs high AUC vs base-rate dominated
    calibrated_ranges: list[dict[str, Any]] = []
    genuine_balanced_skill: list[dict[str, Any]] = []
    high_auc_risk_ranking: list[dict[str, Any]] = []
    base_rate_dominated: list[dict[str, Any]] = []

    for ticker in TICKERS:
        for h in HORIZONS:
            r1 = track1[ticker][f"H{h}"]
            for ck, pack in r1["by_coverage"].items():
                m = pack["har_vix_split_conformal"]
                b = pack["naive_const_vol_conformal"]
                g = pack["har_vix_gaussian_uncalibrated"]
                calibrated_ranges.append(
                    {
                        "category": "calibrated_conformal_range",
                        "ticker": ticker,
                        "H": int(h),
                        "target_cov_pct": m["target_cov_pct"],
                        "realized_cov_pct": m["realized_cov_pct"],
                        "cov_gap_pp": m["cov_gap_pp"],
                        "fold_cov_std_pct": m["fold_cov_std_pct"],
                        "mean_width_pct": m["mean_width_pct"],
                        "const_vol_width_pct": b["mean_width_pct"],
                        "width_reduction_vs_const_vol_pct": m["width_reduction_vs_const_vol_pct"],
                        "winkler_score_pct": m["winkler_score_pct"],
                        "const_vol_winkler_pct": b["winkler_score_pct"],
                        "winkler_improvement_vs_const_pct": m["winkler_improvement_vs_const_pct"],
                        "gaussian_uncal_cov_pct": g["realized_cov_pct"],
                        "high_low_vol_gap_pp": m["high_low_vol_gap_pp"],
                        "const_high_low_vol_gap_pp": b["high_low_vol_gap_pp"],
                        "non_overlap_N": m["non_overlap_N"],
                        "non_overlap_cov_pct": m["non_overlap_cov_pct"],
                        "N_OOS": m["N_OOS"],
                        "calibrated_within_3pp": bool(abs(m["cov_gap_pp"]) <= 3.0),
                        "beats_const_vol_winkler": bool(m["winkler_score_pct"] < b["winkler_score_pct"]),
                    }
                )

    for ticker in TICKERS:
        for target_kind in TARGETS:
            for h in HORIZONS:
                for key, res in track2[ticker][target_kind][f"H{h}"].items():
                    for mname in ("logistic_l2", "hist_gb", "soft_blend"):
                        std = res["models"][mname]["default_050"]
                        bal_th = res["models"][mname]["val_balanced_threshold"]
                        rec_base = {
                            "ticker": ticker,
                            "target": target_kind,
                            "H": int(h),
                            "k_sigma": res["k_sigma"],
                            "model": mname,
                            "N": std["N"],
                            "Acc_pct": std["Acc_pct"],
                            "BalAcc_pct": std["BalAcc_pct"],
                            "ROC_AUC": std["ROC_AUC"],
                            "base_rate_maj_pct": std["base_rate_maj_pct"],
                            "lift_vs_base_pp": std["lift_vs_base_pp"],
                            "brier_skill_score": std["brier_skill_score"],
                            "p_vs_50": std["p_vs_50"],
                            "p_vs_base": std["p_vs_base"],
                            "val_bal_Acc_pct": bal_th["Acc_pct"],
                            "val_bal_BalAcc_pct": bal_th["BalAcc_pct"],
                            "val_bal_TNR_tail_pct": bal_th["TNR_tail_pct"],
                            "non_overlap_N": std["non_overlap_N"],
                            "non_overlap_Acc_pct": std["non_overlap_Acc_pct"],
                            "non_overlap_BalAcc_pct": std["non_overlap_BalAcc_pct"],
                            "non_overlap_ROC_AUC": std["non_overlap_ROC_AUC"],
                        }

                        if (
                            std["N"] >= 100
                            and std["Acc_pct"] >= 70.0
                            and std["BalAcc_pct"] >= 70.0
                            and (std["ROC_AUC"] is not None and std["ROC_AUC"] >= 0.70)
                            and std["p_vs_base"] < 0.05
                        ):
                            rec_g = dict(rec_base, category="genuine_balanced_skill")
                            genuine_balanced_skill.append(rec_g)
                        elif std["ROC_AUC"] is not None and std["ROC_AUC"] >= 0.70:
                            rec_a = dict(rec_base, category="high_auc_risk_ranking")
                            high_auc_risk_ranking.append(rec_a)
                        elif std["Acc_pct"] >= 70.0:
                            rec_b = dict(rec_base, category="base_rate_dominated_no_bal_skill")
                            base_rate_dominated.append(rec_b)

    high_auc_risk_ranking.sort(key=lambda d: -(d["ROC_AUC"] or 0.0))
    genuine_balanced_skill.sort(key=lambda d: (-d["BalAcc_pct"], -(d["ROC_AUC"] or 0.0)))
    base_rate_dominated.sort(key=lambda d: -d["Acc_pct"])

    # Compute concise headline summary
    cal_ok = [c for c in calibrated_ranges if c["calibrated_within_3pp"]]
    cal_ws_win = [c for c in calibrated_ranges if c["beats_const_vol_winkler"]]
    avg_ws_imp = float(np.mean([c["winkler_improvement_vs_const_pct"] for c in calibrated_ranges]))
    avg_cond_gap_har = float(
        np.mean([c["high_low_vol_gap_pp"] for c in calibrated_ranges if c["high_low_vol_gap_pp"] is not None])
    )
    avg_cond_gap_const = float(
        np.mean([c["const_high_low_vol_gap_pp"] for c in calibrated_ranges if c["const_high_low_vol_gap_pp"] is not None])
    )
    avg_abs_gap = float(np.mean([abs(c["cov_gap_pp"]) for c in calibrated_ranges]))

    summary = {
        "total_conformal_configs": len(calibrated_ranges),
        "conformal_within_3pp_of_target": len(cal_ok),
        "conformal_mean_abs_cov_gap_pp": round(avg_abs_gap, 2),
        "conformal_beats_const_vol_winkler": len(cal_ws_win),
        "conformal_mean_winkler_improvement_pct": round(avg_ws_imp, 2),
        "conformal_mean_high_low_vol_gap_pp": round(avg_cond_gap_har, 2),
        "const_vol_mean_high_low_vol_gap_pp": round(avg_cond_gap_const, 2),
        "genuine_balanced_skill_count": len(genuine_balanced_skill),
        "high_auc_risk_ranking_count": len(high_auc_risk_ranking),
        "base_rate_dominated_ge_70_count": len(base_rate_dominated),
        "best_high_auc_tail_model": high_auc_risk_ranking[0] if high_auc_risk_ranking else None,
        "best_balanced_tail_model": genuine_balanced_skill[0] if genuine_balanced_skill else None,
    }

    result = {
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "runtime_sec": round(time.time() - t0, 2),
        "dataset": {
            "path": "raw_data/prices/AAPL_ohlcv_extended.csv",
            "rows": int(df.shape[0]),
            "data_cols_excluding_date": int(df.shape[1] - 1),
            "start_date": dates[0],
            "end_date": dates[-1],
            "tickers": list(TICKERS.keys()),
        },
        "protocol": {
            "task": "Volatility-Normalized Split-Conformal Price Ranges & Causal Downside Tail-Risk Classification",
            "horizons_trading_days": HORIZONS,
            "target_coverages": COVERAGES,
            "k_sigma_values": K_VALUES,
            "n_folds": N_FOLDS,
            "min_idx": MIN_IDX,
            "initial_train_val": INITIAL_TRAIN_VAL,
            "test_step": TEST_STEP,
            "val_ratio": VAL_RATIO,
            "anti_leakage_guarantees": [
                "Causal features (<= t only) verified by prefix invariance at cutoffs [1000, 2000].",
                "Purged expanding walk-forward splits enforce train.max() + H <= val.min() and val.max() + H <= test.min().",
                "HAR-RV + VIX scale regression, RobustScaler, constant-vol baseline, and classifiers fit strictly on train_idx.",
                "Split-conformal nonconformity quantiles q_{1-alpha} and balanced thresholds calibrated strictly on purged val_idx.",
                "Tail-risk accuracy is always reported against the empirical majority base rate (p_vs_base) and Balanced Accuracy.",
            ],
            "prefix_invariance_check": pref_check,
            "folds": folds_meta,
        },
        "features_by_asset": {t: list(feats_by_ticker[t].columns) for t in TICKERS},
        "summary": summary,
        "track1_conformal_ranges": track1,
        "track2_tail_risk_classifiers": track2,
        "achieved_70_plus": {
            "note": (
                "Strictly separates calibrated split-conformal coverage (~75%/80%/90%) and genuine balanced "
                "predictive skill from high-base-rate tail events where Always-Safe already exceeds 70%."
            ),
            "calibrated_conformal_ranges": calibrated_ranges,
            "genuine_balanced_skill": genuine_balanced_skill,
            "high_auc_risk_ranking": high_auc_risk_ranking[:30],
            "base_rate_dominated_ge_70": base_rate_dominated[:30],
            "counts": {
                "calibrated_within_3pp": len(cal_ok),
                "total_conformal_configs": len(calibrated_ranges),
                "genuine_balanced_skill": len(genuine_balanced_skill),
                "high_auc_risk_ranking": len(high_auc_risk_ranking),
                "base_rate_dominated_ge_70": len(base_rate_dominated),
            },
        },
    }

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    clean = _sanitize_json(result)
    with open(OUT_PATH, "w", encoding="utf-8") as fh:
        json.dump(clean, fh, indent=2, allow_nan=False)

    print(
        f"\nSaved {OUT_PATH} ({time.time() - t0:.1f}s) | "
        f"Conformal within 3pp: {len(cal_ok)}/{len(calibrated_ranges)} | "
        f"Mean |gap|: {avg_abs_gap:.2f}pp | "
        f"WS beats const: {len(cal_ws_win)}/{len(calibrated_ranges)} ({avg_ws_imp:+.2f}%) | "
        f"High-Low vol gap: {avg_cond_gap_har:.2f}pp vs {avg_cond_gap_const:.2f}pp | "
        f"Genuine bal>=70: {len(genuine_balanced_skill)} | "
        f"High AUC>=0.70: {len(high_auc_risk_ranking)} | "
        f"Base-rate dominated: {len(base_rate_dominated)}",
        flush=True,
    )
    return clean


if __name__ == "__main__":
    main()
