"""
StockSentinel -- Deep Sequence Architecture Study (TCN-BiGRU-Attn vs Baseline LSTM)
-----------------------------------------------------------------------------------
Evaluates a compact CPU-friendly PyTorch Multi-Scale Causal Temporal-Conv +
BiGRU + Multi-Head Self-Attention architecture (`TCN-BiGRU-Attn`) against a
matched 2-layer `Baseline LSTM-VolRegime (32->16)` and regularized tabular
baselines across AAPL, SPY, and QQQ:

  1. Volatility Regime Classification (H in {5, 10, 20} trading days, 7 purged WF folds)
       - Always-Majority (Train Mode)
       - HAR-RV Persistence
       - LogisticRegression (L2)
       - HistGradientBoosting
       - Baseline LSTM-VolRegime (32->16)
       - TCN-BiGRU-Attn (Multi-Scale Causal TCN + BiGRU + MHA + Skip)
       - Deep Ensemble (TCN-BiGRU-Attn + LSTM + LR + HGB, val-blended)
       Reports 100%-cov, val-calibrated selective 80%/70%/60% coverage,
       strictly non-overlapping (step=H) metrics, per-fold accuracies, and
       paired McNemar test comparing TCN-BiGRU-Attn vs Baseline LSTM.

  2. Continuous Log-Volatility Regression (H in {5, 10, 20} trading days)
       - HAR-RV (1, 5, 22) Ridge
       - HAR-RV + VIX Ridge
       - Ridge (All Features)
       - Baseline LSTM-LogVolReg (dual-head matched training)
       - TCN-BiGRU-Attn-LogVolReg (dual-head matched training)
       - Deep Reg Ensemble (TCN-BiGRU-Attn + LSTM + HAR-RV+VIX, val-blended)
       Reports R2_OOS, RMSE, Spearman r, and non-overlapping (step=H) R2_OOS.

  3. Selective Directional T+1 Meta-Check (Dataset A: 2016-2020 + FinBERT)
       - Always-Up (Train Mode)
       - LogisticRegression (L2, Price+FinBERT)
       - Baseline LSTM-Dir (Price+FinBERT)
       - TCN-BiGRU-Attn-Dir (Price-Only ablation)
       - TCN-BiGRU-Attn-Dir (Price+FinBERT)
       - Deep Ensemble (TCN-BiGRU-Attn + LSTM + LR, val-blended)
       Honest evaluation across 100% down to 15% val-calibrated conviction coverage.

Strict anti-leakage guarantees:
  - All features computed strictly causally (<= t), verified via runtime
    future-perturbation prefix-invariance checks.
  - Chronological purged expanding walk-forward splits enforce:
      max(train_idx) + H <= min(val_idx)
      max(val_idx)   + H <= min(test_idx)
      max(test_idx)  + H <  n_rows
  - RobustScaler, binary regime median threshold, and log-vol standardization
    are fitted strictly on train_idx.
  - Early stopping, probability threshold, ensemble blend weights, and
    selective conviction cutoffs are fitted strictly on val_idx.

Output:
  results/breakthrough_70_deep_seq.json (finite JSON, allow_nan=False)
"""

from __future__ import annotations

import copy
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

MPL_CACHE = ROOT / ".mpl_cache"
MPL_CACHE.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MPL_CACHE))
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy import stats
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    balanced_accuracy_score,
    f1_score,
    matthews_corrcoef,
    r2_score,
    roc_auc_score,
)
from sklearn.preprocessing import RobustScaler

from src.features import (
    SENTIMENT_FEATURES,
    STATIONARY_PRICE_FEATURES,
    align_headlines_cutoff_aware,
    compute_stationary_indicators,
)

# Single-threaded CPU PyTorch for deterministic, low-overhead execution.
torch.set_num_threads(1)
try:
    torch.set_num_interop_threads(1)
except RuntimeError:
    pass

DATA_PATH = ROOT / "raw_data" / "prices" / "AAPL_ohlcv_extended.csv"
MERGED_A_PATH = ROOT / "data" / "aapl_price_sentiment_merged.csv"
HEADLINES_A_PATH = ROOT / "data" / "aapl_headlines_scored.csv"
OUT_JSON = ROOT / "results" / "breakthrough_70_deep_seq.json"

HORIZONS = [5, 10, 20]
VOL_SELECTIVE_COVERAGES = [80, 70, 60]
DIR_SELECTIVE_COVERAGES = [80, 70, 60, 50, 35, 25, 20, 15]
ANNUALIZE = math.sqrt(252.0)
EWMA_LAMBDA = 0.94

VOL_MODEL_NAMES = [
    "Always-Majority (Train Mode)",
    "HAR-RV Persistence",
    "LogisticRegression (L2)",
    "HistGradientBoosting",
    "Baseline LSTM-VolRegime (32->16)",
    "TCN-BiGRU-Attn",
    "Deep Ensemble (TCN-BiGRU-Attn + LSTM + LR + HGB)",
]

REG_MODEL_NAMES = [
    "HAR-RV (1,5,22) Ridge",
    "HAR-RV + VIX Ridge",
    "Ridge (All Features)",
    "Baseline LSTM-LogVolReg",
    "TCN-BiGRU-Attn-LogVolReg",
    "Deep Reg Ensemble (TCN-BiGRU-Attn + LSTM + HAR-RV)",
]

DIR_MODEL_NAMES = [
    "Always-Up (Train Mode)",
    "LogisticRegression (L2, Price+FinBERT)",
    "Baseline LSTM-Dir (Price+FinBERT)",
    "TCN-BiGRU-Attn-Dir (Price-Only)",
    "TCN-BiGRU-Attn-Dir (Price+FinBERT)",
    "Deep Ensemble (TCN-BiGRU-Attn + LSTM + LR)",
]


# ===========================================================================
# Purged Expanding Walk-Forward Splitter (zero TensorFlow import dependency)
# ===========================================================================
def make_purged_walkforward_splits(
    n_rows: int,
    initial_train_val: int,
    test_step: int,
    horizon: int,
    val_ratio: float = 0.18,
    min_idx: int = 0,
    max_folds: int | None = None,
) -> list[dict[str, Any]]:
    """
    Build expanding chronological walk-forward folds with strict horizon purging:
      max(train_idx) + horizon <= min(val_idx)
      max(val_idx)   + horizon <= min(test_idx)
      max(test_idx)  + horizon <  n_rows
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
        if test_end - cursor + 1 < max(10, horizon):
            break

        total_pre = cursor - min_idx
        val_size = max(40, int(round(total_pre * val_ratio)))
        val_end = cursor - horizon
        val_start = val_end - val_size + 1
        train_end = val_start - horizon

        if train_end - min_idx + 1 < 120 or val_end - val_start + 1 < 20:
            cursor += test_step
            continue

        train_idx = np.arange(min_idx, train_end + 1, dtype=int)
        val_idx = np.arange(val_start, val_end + 1, dtype=int)
        test_idx = np.arange(cursor, test_end + 1, dtype=int)

        assert int(train_idx.max()) + horizon <= int(val_idx.min())
        assert int(val_idx.max()) + horizon <= int(test_idx.min())
        assert int(test_idx.max()) + horizon < n_rows

        splits.append(
            {
                "fold": fold,
                "train_idx": train_idx,
                "val_idx": val_idx,
                "test_idx": test_idx,
            }
        )
        fold += 1
        cursor += test_step
        if max_folds is not None and len(splits) >= max_folds:
            break

    if not splits:
        raise ValueError(f"No valid purged splits created for n_rows={n_rows}, H={horizon}")
    return splits


# ===========================================================================
# Strictly Causal Volatility & Cross-Asset Feature Builder
# ===========================================================================
def build_causal_vol_features(
    df: pd.DataFrame,
    target_col: str = "Close",
    use_ohlc: bool | None = None,
) -> tuple[pd.DataFrame, list[str]]:
    """
    Build strictly causal volatility, range-estimator, downside-semivol,
    implied-risk, and cross-asset features (rows <= t only).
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
    neg_sq_r = np.minimum(lr1, 0.0) ** 2

    feat = pd.DataFrame(index=raw.index)
    feat["target_close"] = close
    feat["target_lr1"] = lr1

    # HAR-RV(1, 5, 22) + 10D/20D realized volatility + downside semivol
    rv1 = lr1.abs() * ANNUALIZE
    rv5 = np.sqrt(sq_r.rolling(5, min_periods=5).mean()) * ANNUALIZE
    rv10 = np.sqrt(sq_r.rolling(10, min_periods=10).mean()) * ANNUALIZE
    rv20 = np.sqrt(sq_r.rolling(20, min_periods=20).mean()) * ANNUALIZE
    rv22 = np.sqrt(sq_r.rolling(22, min_periods=22).mean()) * ANNUALIZE
    down_rv20 = np.sqrt(neg_sq_r.rolling(20, min_periods=20).mean()) * ANNUALIZE

    feat["har_rv_1"] = rv1
    feat["har_rv_5"] = rv5
    feat["har_rv_10"] = rv10
    feat["har_rv_20"] = rv20
    feat["har_rv_22"] = rv22
    feat["log_rv_1"] = np.log(rv1.clip(lower=1e-4))
    feat["log_rv_5"] = np.log(rv5.clip(lower=1e-4))
    feat["log_rv_22"] = np.log(rv22.clip(lower=1e-4))
    feat["downside_rv_20"] = down_rv20

    # RiskMetrics EWMA realized volatility (lambda = 0.94)
    ewma_var = sq_r.ewm(alpha=1.0 - EWMA_LAMBDA, adjust=False, min_periods=1).mean()
    ewma_vol = np.sqrt(ewma_var) * ANNUALIZE
    feat["ewma_vol_94"] = ewma_vol
    feat["log_ewma_vol_94"] = np.log(ewma_vol.clip(lower=1e-4))

    # Bollinger Band (20) bandwidth and causal 60D volatility z-score
    sma20 = close.rolling(20, min_periods=20).mean().clip(lower=1e-8)
    std20 = close.rolling(20, min_periods=20).std(ddof=0)
    feat["bb20_bandwidth"] = (4.0 * std20) / sma20

    rv20_mean60 = feat["log_ewma_vol_94"].rolling(60, min_periods=60).mean()
    rv20_std60 = feat["log_ewma_vol_94"].rolling(60, min_periods=60).std(ddof=0).clip(lower=1e-4)
    feat["rv_z60"] = (feat["log_ewma_vol_94"] - rv20_mean60) / rv20_std60

    # Short/long volatility term structure and vol-of-vol
    feat["rv_ratio_5_22"] = rv5 / rv22.clip(lower=1e-4)
    feat["rv_of_rv_10"] = feat["log_rv_5"].rolling(10, min_periods=10).std(ddof=0)

    feature_cols = [
        "har_rv_1",
        "har_rv_5",
        "har_rv_10",
        "har_rv_20",
        "har_rv_22",
        "log_rv_1",
        "log_rv_5",
        "log_rv_22",
        "downside_rv_20",
        "ewma_vol_94",
        "log_ewma_vol_94",
        "bb20_bandwidth",
        "rv_z60",
        "rv_ratio_5_22",
        "rv_of_rv_10",
    ]

    # OHLC range estimators (strictly causal)
    if use_ohlc:
        open_p = raw["Open"].astype(float).clip(lower=1e-8)
        high_p = raw["High"].astype(float).clip(lower=1e-8)
        low_p = raw["Low"].astype(float).clip(lower=1e-8)

        log_hl = np.log(high_p / low_p)
        log_co = np.log(close / open_p)

        pk_var = (log_hl ** 2) / (4.0 * math.log(2.0))
        pk5 = np.sqrt(pk_var.rolling(5, min_periods=5).mean()) * ANNUALIZE
        pk22 = np.sqrt(pk_var.rolling(22, min_periods=22).mean()) * ANNUALIZE
        feat["parkinson_vol_5"] = pk5
        feat["parkinson_vol_22"] = pk22
        feat["log_parkinson_22"] = np.log(pk22.clip(lower=1e-4))

        gk_var = (0.5 * (log_hl ** 2) - (2.0 * math.log(2.0) - 1.0) * (log_co ** 2)).clip(
            lower=0.0
        )
        gk5 = np.sqrt(gk_var.rolling(5, min_periods=5).mean()) * ANNUALIZE
        gk22 = np.sqrt(gk_var.rolling(22, min_periods=22).mean()) * ANNUALIZE
        feat["garman_klass_vol_5"] = gk5
        feat["garman_klass_vol_22"] = gk22
        feat["log_garman_klass_22"] = np.log(gk22.clip(lower=1e-4))

        tr = pd.concat(
            [
                high_p - low_p,
                (high_p - prev_close).abs(),
                (low_p - prev_close).abs(),
            ],
            axis=1,
        ).max(axis=1)
        atr14 = tr.ewm(alpha=1.0 / 14.0, min_periods=14, adjust=False).mean()
        feat["atr14_pct"] = atr14 / close

        feature_cols.extend(
            [
                "parkinson_vol_5",
                "parkinson_vol_22",
                "log_parkinson_22",
                "garman_klass_vol_5",
                "garman_klass_vol_22",
                "log_garman_klass_22",
                "atr14_pct",
            ]
        )

    # Implied Volatility (VIX) level, changes, z-score, and risk premium
    if "VIX_Close" in raw.columns:
        vix = raw["VIX_Close"].astype(float).clip(lower=1e-4)
        log_vix = np.log(vix)
        vix_m60 = log_vix.rolling(60, min_periods=60).mean()
        vix_s60 = log_vix.rolling(60, min_periods=60).std(ddof=0).clip(lower=1e-4)
        feat["vix_level"] = vix
        feat["log_vix"] = log_vix
        feat["vix_z60"] = (log_vix - vix_m60) / vix_s60
        feat["vix_chg_5d"] = vix - vix.shift(5)
        feat["vix_chg_20d"] = vix - vix.shift(20)
        feat["vix_rv20_ratio"] = (vix / 100.0) / rv20.clip(lower=1e-4)
        feature_cols.extend(
            ["vix_level", "log_vix", "vix_z60", "vix_chg_5d", "vix_chg_20d", "vix_rv20_ratio"]
        )

    # Cross-asset SPY & QQQ realized volatility
    if "SPY_Close" in raw.columns:
        spy_c = raw["SPY_Close"].astype(float).clip(lower=1e-8)
        spy_lr2 = np.log(spy_c / spy_c.shift(1).clip(lower=1e-8)) ** 2
        spy_rv5 = np.sqrt(spy_lr2.rolling(5, min_periods=5).mean()) * ANNUALIZE
        spy_rv20 = np.sqrt(spy_lr2.rolling(20, min_periods=20).mean()) * ANNUALIZE
        feat["spy_rv_5"] = spy_rv5
        feat["spy_rv_20"] = spy_rv20
        feat["log_spy_rv_20"] = np.log(spy_rv20.clip(lower=1e-4))
        feature_cols.extend(["spy_rv_5", "spy_rv_20", "log_spy_rv_20"])

    if "QQQ_Close" in raw.columns:
        qqq_c = raw["QQQ_Close"].astype(float).clip(lower=1e-8)
        qqq_lr2 = np.log(qqq_c / qqq_c.shift(1).clip(lower=1e-8)) ** 2
        qqq_rv5 = np.sqrt(qqq_lr2.rolling(5, min_periods=5).mean()) * ANNUALIZE
        qqq_rv20 = np.sqrt(qqq_lr2.rolling(20, min_periods=20).mean()) * ANNUALIZE
        feat["qqq_rv_5"] = qqq_rv5
        feat["qqq_rv_20"] = qqq_rv20
        feat["log_qqq_rv_20"] = np.log(qqq_rv20.clip(lower=1e-4))
        feature_cols.extend(["qqq_rv_5", "qqq_rv_20", "log_qqq_rv_20"])

    if "TNX_Close" in raw.columns:
        tnx = raw["TNX_Close"].astype(float)
        feat["tnx_chg_5d"] = tnx - tnx.shift(5)
        feature_cols.append("tnx_chg_5d")

    feat = (
        feat.replace([np.inf, -np.inf], np.nan)
        .dropna(subset=feature_cols + ["target_close", "target_lr1"])
        .copy()
    )
    return feat, feature_cols


def load_dataset_a_no_tf() -> tuple[pd.DataFrame, list[str]]:
    """
    Load Dataset A (2016-2020 AAPL OHLCV + cutoff-aligned FinBERT) with enhanced
    causal stationary indicators, without importing TensorFlow/Keras.
    """
    merged = pd.read_csv(MERGED_A_PATH, parse_dates=["date"])
    price_df = (
        merged.set_index("date")[["Open", "High", "Low", "Close", "Volume"]]
        .astype(float)
        .sort_index()
    )
    price_df.index = pd.to_datetime(price_df.index).tz_localize(None).normalize()

    scored_df = pd.read_csv(HEADLINES_A_PATH)
    daily_sent = align_headlines_cutoff_aware(scored_df, price_df.index)

    base = compute_stationary_indicators(price_df)
    close = price_df["Close"]
    open_p = price_df["Open"]
    high = price_df["High"]
    low = price_df["Low"]
    prev_close = close.shift(1).clip(lower=1e-6)

    extra = pd.DataFrame(index=price_df.index)
    extra["log_return_2d"] = np.log(close / close.shift(2).clip(lower=1e-6))
    extra["log_return_10d"] = np.log(close / close.shift(10).clip(lower=1e-6))
    extra["log_return_20d"] = np.log(close / close.shift(20).clip(lower=1e-6))
    extra["gap_return"] = np.log(open_p / prev_close)
    extra["intraday_return"] = np.log(close / open_p.clip(lower=1e-6))

    tr = pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()], axis=1
    ).max(axis=1)
    extra["atr14_pct"] = tr.ewm(alpha=1.0 / 14.0, min_periods=14, adjust=False).mean() / close.clip(
        lower=1e-6
    )

    lr1 = np.log(close / prev_close)
    rv5 = lr1.rolling(5).std().fillna(0.0)
    rv20 = lr1.rolling(20).std().replace(0.0, np.nan)
    extra["realized_vol_5"] = rv5
    extra["realized_vol_20"] = rv20
    extra["vol_ratio_5_20"] = (rv5 / rv20).fillna(1.0)

    delta = close.diff()
    ag5 = delta.clip(lower=0.0).ewm(alpha=1.0 / 5.0, min_periods=5, adjust=False).mean()
    al5 = (-delta).clip(lower=0.0).ewm(alpha=1.0 / 5.0, min_periods=5, adjust=False).mean()
    rsi5 = (100.0 - 100.0 / (1.0 + ag5 / al5.replace(0.0, np.nan))).fillna(50.0)
    extra["rsi_5_norm"] = (rsi5 - 50.0) / 50.0

    dow = pd.DatetimeIndex(price_df.index).dayofweek.to_numpy(dtype=float)
    extra["dow_sin"] = np.sin(2.0 * np.pi * dow / 5.0)
    extra["dow_cos"] = np.cos(2.0 * np.pi * dow / 5.0)

    price_cols = list(STATIONARY_PRICE_FEATURES) + [
        "log_return_2d",
        "log_return_10d",
        "log_return_20d",
        "gap_return",
        "intraday_return",
        "atr14_pct",
        "realized_vol_5",
        "realized_vol_20",
        "vol_ratio_5_20",
        "rsi_5_norm",
        "dow_sin",
        "dow_cos",
    ]
    out = base.join(extra, how="left")
    out = out.replace([np.inf, -np.inf], np.nan).dropna(subset=price_cols).copy()
    out.index = pd.to_datetime(out.index).normalize()
    daily_sent.index = pd.to_datetime(daily_sent.index).normalize()
    for col in SENTIMENT_FEATURES:
        out[col] = daily_sent[col].reindex(out.index).fillna(0.0)
    return out, price_cols


def verify_prefix_invariance(raw_df: pd.DataFrame) -> dict[str, Any]:
    """Mutate future rows (> t_cut) and verify causal feature equality on <= t_cut."""
    t_cut = min(600, len(raw_df) - 100)
    cut_date = raw_df.index[t_cut]
    mutated = raw_df.astype(float).copy()
    rng = np.random.default_rng(123)
    for col in mutated.columns:
        scale = float(np.nanstd(mutated[col].iloc[:t_cut].to_numpy(dtype=float)))
        if not math.isfinite(scale) or scale == 0.0:
            scale = 1.0
        noise = rng.normal(0.0, 2.0 * scale, size=len(mutated) - t_cut - 1)
        vals = mutated[col].iloc[t_cut + 1 :].to_numpy(dtype=float) + noise
        if col != "TNX_Close":
            vals = np.clip(vals, 0.5, None)
        mutated.iloc[t_cut + 1 :, mutated.columns.get_loc(col)] = vals

    checks: dict[str, float] = {}
    for asset, col, use_ohlc in (("AAPL", "Close", True), ("SPY", "SPY_Close", False), ("QQQ", "QQQ_Close", False)):
        f0, fc = build_causal_vol_features(raw_df, target_col=col, use_ohlc=use_ohlc)
        f1, _ = build_causal_vol_features(mutated, target_col=col, use_ohlc=use_ohlc)
        p0 = f0.loc[f0.index <= cut_date, fc].to_numpy(dtype=np.float64)
        p1 = f1.loc[f1.index <= cut_date, fc].to_numpy(dtype=np.float64)
        assert p0.shape == p1.shape, f"Prefix shape mismatch for {asset}"
        max_diff = float(np.max(np.abs(p0 - p1)))
        assert max_diff < 1e-12, f"Future leakage detected for {asset}: max_diff={max_diff}"
        checks[asset] = max_diff
    return {"cutoff_date": str(cut_date.date()), "max_abs_diff_by_asset": checks, "passed": True}


# ===========================================================================
# Helpers: Targets, Sequences, Stats, Calibration, Blending
# ===========================================================================
def _compute_forward_rv(log_returns: np.ndarray, horizon: int) -> np.ndarray:
    n = len(log_returns)
    out = np.zeros(n, dtype=np.float64)
    sq = log_returns ** 2
    for t in range(n - horizon):
        out[t] = math.sqrt(float(np.mean(sq[t + 1 : t + horizon + 1]))) * ANNUALIZE
    return out


def _build_sequences(X_2d: np.ndarray, indices: np.ndarray, lookback: int) -> np.ndarray:
    n = len(indices)
    f = X_2d.shape[1]
    out = np.empty((n, lookback, f), dtype=np.float32)
    for k, idx in enumerate(indices):
        out[k] = X_2d[idx - lookback + 1 : idx + 1]
    return out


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


def _format_p(p: float) -> float:
    if not math.isfinite(p):
        return 1.0
    if p == 0.0:
        return 0.0
    if p < 1e-6:
        return float(f"{p:.3e}")
    return round(float(p), 6)


def _mcnemar_exact(y_true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray) -> dict[str, Any]:
    """Two-sided exact McNemar test comparing model A (TCN-BiGRU-Attn) vs model B (LSTM)."""
    ca = y_true == pred_a
    cb = y_true == pred_b
    n_a_only = int(np.sum(ca & ~cb))
    n_b_only = int(np.sum(~ca & cb))
    n_disc = n_a_only + n_b_only
    if n_disc == 0:
        pval = 1.0
    else:
        pval = float(stats.binomtest(n_a_only, n_disc, p=0.5, alternative="two-sided").pvalue)
    return {
        "tcn_wins": n_a_only,
        "lstm_wins": n_b_only,
        "discordant": n_disc,
        "mcnemar_p_two_sided": _format_p(pval),
    }


def _calibrate_threshold(y_val: np.ndarray, p_val: np.ndarray) -> float:
    """Select decision threshold strictly on val_idx maximizing BalAcc."""
    best_t = 0.50
    best_score = -1.0
    has_both = len(np.unique(y_val)) == 2
    for t in np.linspace(0.30, 0.70, 41):
        pred = (p_val >= t).astype(int)
        score = float(balanced_accuracy_score(y_val, pred)) if has_both else float(np.mean(pred == y_val))
        score -= 0.004 * abs(t - 0.50)
        if score > best_score:
            best_score = score
            best_t = float(t)
    return round(best_t, 4)


def _find_best_simplex_weights_clf(
    y_val: np.ndarray,
    probs_val_list: list[np.ndarray],
) -> list[float]:
    """
    Fit non-negative simplex weights strictly on inner validation using a
    coarse-but-thorough grid balancing ROC-AUC and Brier calibration, with a
    gentle L2 diversification tie-breaker.
    """
    k = len(probs_val_list)
    P = np.vstack([np.asarray(p, dtype=np.float64) for p in probs_val_list])
    yv = np.asarray(y_val, dtype=np.float64)
    has_both = len(np.unique(y_val)) == 2

    best_w = [1.0 / k] * k
    best_score = -1e9

    def _eval_w(w: list[float]) -> None:
        nonlocal best_w, best_score
        wv = np.asarray(w, dtype=np.float64)
        blend = wv @ P
        brier = float(np.mean((yv - blend) ** 2))
        if has_both:
            auc = float(roc_auc_score(y_val, blend))
            score = auc - 0.40 * brier - 0.003 * float(np.sum(wv ** 2))
        else:
            score = -brier - 0.003 * float(np.sum(wv ** 2))
        if score > best_score:
            best_score = score
            best_w = [round(x, 3) for x in w]

    if k == 4:
        # Step 0.1 simplex grid with cap 0.70 per model to avoid single-model collapse
        vals = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]
        for w0 in vals:
            for w1 in vals:
                if w0 + w1 > 1.0001:
                    continue
                for w2 in vals:
                    w3 = round(1.0 - w0 - w1 - w2, 2)
                    if -1e-9 <= w3 <= 0.7001:
                        _eval_w([w0, w1, w2, max(0.0, w3)])
    elif k == 3:
        vals = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
        for w0 in vals:
            for w1 in vals:
                w2 = round(1.0 - w0 - w1, 2)
                if -1e-9 <= w2 <= 0.8001:
                    _eval_w([w0, w1, max(0.0, w2)])
    else:
        _eval_w(best_w)
    return best_w


def _find_best_simplex_weights_reg(
    y_val: np.ndarray,
    preds_val_list: list[np.ndarray],
) -> list[float]:
    """Fit non-negative simplex weights strictly on val_idx minimizing MSE."""
    P = np.vstack([np.asarray(p, dtype=np.float64) for p in preds_val_list])
    yv = np.asarray(y_val, dtype=np.float64)
    best_w = [1.0 / len(preds_val_list)] * len(preds_val_list)
    best_loss = float("inf")
    vals = [round(0.05 * i, 2) for i in range(21)]
    for w0 in vals:
        for w1 in vals:
            w2 = round(1.0 - w0 - w1, 2)
            if w2 < -1e-9 or w2 > 1.0001:
                continue
            wv = np.array([w0, w1, max(0.0, w2)], dtype=np.float64)
            pred = wv @ P
            loss = float(np.mean((yv - pred) ** 2)) + 1e-4 * float(np.sum(wv ** 2))
            if loss < best_loss:
                best_loss = loss
                best_w = [round(float(x), 3) for x in wv]
    return best_w


def _eval_binary(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray | None = None,
    base_rate: float | None = None,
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
            "Actual_Pos_Rate_pct": 0.0,
            "Base_Rate_pct": 0.0,
            "Pred_Pos_Share_pct": 0.0,
            "p_vs_50": 1.0,
            "p_vs_base": 1.0,
        }

    correct = int(np.sum(y_true == y_pred))
    acc = 100.0 * correct / n
    pos_rate = float(np.mean(y_true))
    maj_rate = base_rate if base_rate is not None else max(pos_rate, 1.0 - pos_rate)

    if len(np.unique(y_true)) == 2:
        bal = 100.0 * float(balanced_accuracy_score(y_true, y_pred))
        auc = _safe_float(float(roc_auc_score(y_true, y_prob)), 4) if y_prob is not None else None
        mcc = _safe_float(float(matthews_corrcoef(y_true, y_pred)), 4) or 0.0
    else:
        bal = 50.0
        auc = None
        mcc = 0.0

    f1 = float(f1_score(y_true, y_pred, zero_division=0))
    return {
        "N_OOS": n,
        "Acc_pct": round(acc, 2),
        "BalAcc_pct": round(bal, 2),
        "ROC_AUC": auc,
        "MCC": mcc,
        "F1_Pos": round(f1, 4),
        "Actual_Pos_Rate_pct": round(100.0 * pos_rate, 2),
        "Base_Rate_pct": round(100.0 * maj_rate, 2),
        "Pred_Pos_Share_pct": round(100.0 * float(np.mean(y_pred)), 2),
        "p_vs_50": _format_p(_binom_p_greater(correct, n, 0.5)),
        "p_vs_base": _format_p(_binom_p_greater(correct, n, maj_rate)),
    }


def _eval_regression(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    nov_mask: np.ndarray | None = None,
) -> dict[str, Any]:
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    r2 = float(r2_score(yt, yp))
    rmse = float(np.sqrt(np.mean((yt - yp) ** 2)))
    sp_r = float(stats.spearmanr(yt, yp).statistic)
    out: dict[str, Any] = {
        "N_OOS": int(len(yt)),
        "R2_OOS": _safe_float(r2, 4),
        "RMSE": _safe_float(rmse, 4),
        "Spearman_r": _safe_float(sp_r, 4),
    }
    if nov_mask is not None and int(np.sum(nov_mask)) >= 5:
        yn = yt[nov_mask]
        pn = yp[nov_mask]
        out["NonOverlap_N"] = int(len(yn))
        out["NonOverlap_R2_OOS"] = _safe_float(float(r2_score(yn, pn)), 4)
        out["NonOverlap_RMSE"] = _safe_float(float(np.sqrt(np.mean((yn - pn) ** 2))), 4)
        out["NonOverlap_Spearman_r"] = _safe_float(float(stats.spearmanr(yn, pn).statistic), 4)
    return out


def _evaluate_selective_gating(
    y_oos_list: list[np.ndarray],
    p_oos_list: list[np.ndarray],
    tau_list: list[float],
    conv_val_list: list[np.ndarray],
    coverages: list[int],
    base_rate: float,
) -> list[dict[str, Any]]:
    """Apply strictly val-calibrated conviction gating per fold."""
    n_total = int(sum(len(y) for y in y_oos_list))
    out: list[dict[str, Any]] = []
    for cov in coverages:
        q = 100.0 - float(cov)
        y_sel: list[np.ndarray] = []
        pred_sel: list[np.ndarray] = []
        p_sel: list[np.ndarray] = []
        cutoffs: list[float] = []
        for y_te, p_te, tau, conv_va in zip(y_oos_list, p_oos_list, tau_list, conv_val_list):
            cutoff = float(np.percentile(conv_va, q))
            cutoffs.append(cutoff)
            mask = np.abs(p_te - tau) >= cutoff
            if np.any(mask):
                y_sel.append(y_te[mask])
                pred_sel.append((p_te[mask] >= tau).astype(int))
                p_sel.append(p_te[mask])

        if y_sel:
            ys = np.concatenate(y_sel)
            ps = np.concatenate(pred_sel)
            pr = np.concatenate(p_sel)
        else:
            ys = np.array([], dtype=int)
            ps = np.array([], dtype=int)
            pr = np.array([], dtype=np.float64)

        m = _eval_binary(ys, ps, pr if len(pr) > 0 else None, base_rate=base_rate)
        n_trd = int(len(ys))
        out.append(
            {
                "target_coverage_pct": int(cov),
                "realized_coverage_pct": round(100.0 * n_trd / max(n_total, 1), 2),
                "N_OOS": n_trd,
                "N_total": n_total,
                "mean_val_cutoff": round(float(np.mean(cutoffs)), 4),
                "Acc_pct": m["Acc_pct"],
                "BalAcc_pct": m["BalAcc_pct"],
                "ROC_AUC": m["ROC_AUC"],
                "MCC": m["MCC"],
                "Actual_Pos_Rate_pct": m["Actual_Pos_Rate_pct"],
                "Base_Rate_pct": m["Base_Rate_pct"],
                "p_vs_50": m["p_vs_50"],
                "p_vs_base": m["p_vs_base"],
            }
        )
    return out


# ===========================================================================
# PyTorch CPU Architectures: Baseline LSTM vs TCN-BiGRU-Attn
# ===========================================================================
class _BaselineLSTMDualHead(nn.Module):
    """Compact 2-layer LSTM (32 -> 16) matching the repository baseline."""

    def __init__(
        self,
        n_features: int,
        hidden1: int = 32,
        hidden2: int = 16,
        dropout: float = 0.25,
        dual_head: bool = True,
    ):
        super().__init__()
        self.dual_head = dual_head
        self.lstm1 = nn.LSTM(n_features, hidden1, batch_first=True)
        self.ln1 = nn.LayerNorm(hidden1)
        self.drop1 = nn.Dropout(dropout)
        self.lstm2 = nn.LSTM(hidden1, hidden2, batch_first=True)
        self.ln2 = nn.LayerNorm(hidden2)
        self.drop2 = nn.Dropout(dropout)
        self.clf_head = nn.Linear(hidden2, 1)
        self.reg_head = nn.Linear(hidden2, 1) if dual_head else None

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        h, _ = self.lstm1(x)
        h = self.drop1(self.ln1(h))
        h, _ = self.lstm2(h)
        h = self.drop2(self.ln2(h[:, -1, :]))
        logit = self.clf_head(h).squeeze(-1)
        reg = self.reg_head(h).squeeze(-1) if self.reg_head is not None else None
        return logit, reg


class _CausalConv1dBranch(nn.Module):
    """Left-padded causal Conv1d preserving sequence length L strictly causally."""

    def __init__(self, in_ch: int, out_ch: int, kernel_size: int, dilation: int):
        super().__init__()
        self.pad = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(in_ch, out_ch, kernel_size=kernel_size, dilation=dilation)

    def forward(self, x_cf: torch.Tensor) -> torch.Tensor:
        return self.conv(nn.functional.pad(x_cf, (self.pad, 0)))


class _TCNBiGRUAttnDualHead(nn.Module):
    """
    Compact Multi-Scale Causal TCN + BiGRU + Multi-Head Self-Attention +
    Learned Attention Pooling + Current-Step Skip Connection.

    Inputs are strictly trailing windows [t-L+1 .. t], so BiGRU and MHA attend
    only over already-observed bars <= t.
    """

    def __init__(
        self,
        n_features: int,
        branch_ch: int = 12,
        d_model: int = 32,
        gru_hidden: int = 16,
        n_heads: int = 4,
        dropout: float = 0.22,
        dual_head: bool = True,
    ):
        super().__init__()
        self.dual_head = dual_head
        # Multi-scale causal temporal convolutions (2D, 3D, dilated 5D receptive field)
        self.conv_s1 = _CausalConv1dBranch(n_features, branch_ch, kernel_size=2, dilation=1)
        self.conv_s2 = _CausalConv1dBranch(n_features, branch_ch, kernel_size=3, dilation=1)
        self.conv_s3 = _CausalConv1dBranch(n_features, branch_ch, kernel_size=3, dilation=2)
        self.stem_ln = nn.LayerNorm(branch_ch * 3)
        self.stem_proj = nn.Linear(branch_ch * 3, d_model)
        self.res_proj = nn.Linear(n_features, d_model)
        self.post_stem_ln = nn.LayerNorm(d_model)
        self.drop_stem = nn.Dropout(dropout)

        # Bidirectional GRU over causal sequence representations
        self.bigru = nn.GRU(
            d_model, gru_hidden, num_layers=1, batch_first=True, bidirectional=True
        )
        self.gru_ln = nn.LayerNorm(gru_hidden * 2)
        self.drop_gru = nn.Dropout(dropout)

        # Multi-Head Self-Attention + residual
        self.mha = nn.MultiheadAttention(
            embed_dim=gru_hidden * 2,
            num_heads=n_heads,
            dropout=0.15,
            batch_first=True,
        )
        self.attn_ln = nn.LayerNorm(gru_hidden * 2)

        # Learned additive attention pooling over lookback steps
        self.pool_score = nn.Linear(gru_hidden * 2, 1)

        # Direct linear-nonlinear skip from the most recent bar x[:, -1, :]
        skip_dim = 16
        self.skip_proj = nn.Linear(n_features, skip_dim)

        head_in = gru_hidden * 2 * 2 + skip_dim
        self.head_ln = nn.LayerNorm(head_in)
        self.head_drop = nn.Dropout(0.25)
        self.clf_head = nn.Linear(head_in, 1)
        self.reg_head = nn.Linear(head_in, 1) if dual_head else None

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        # x: (B, L, F)
        x_cf = x.transpose(1, 2)
        c1 = self.conv_s1(x_cf)
        c2 = self.conv_s2(x_cf)
        c3 = self.conv_s3(x_cf)
        cat = torch.cat([c1, c2, c3], dim=1).transpose(1, 2)  # (B, L, 3*branch_ch)
        cat = nn.functional.gelu(self.stem_ln(cat))
        h = self.drop_stem(self.post_stem_ln(self.stem_proj(cat) + self.res_proj(x)))

        g, _ = self.bigru(h)
        h = self.drop_gru(self.gru_ln(h + g))

        a, _ = self.mha(h, h, h, need_weights=False)
        h = self.attn_ln(h + a)

        w = torch.softmax(self.pool_score(h), dim=1)
        h_attn = torch.sum(w * h, dim=1)
        h_last = h[:, -1, :]
        h_skip = nn.functional.gelu(self.skip_proj(x[:, -1, :]))

        fused = self.head_drop(self.head_ln(torch.cat([h_attn, h_last, h_skip], dim=1)))
        logit = self.clf_head(fused).squeeze(-1)
        reg = self.reg_head(fused).squeeze(-1) if self.reg_head is not None else None
        return logit, reg


def _count_params(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


def _train_neural_multitask(
    model_kind: str,
    X_tr_seq: np.ndarray,
    y_tr_cls: np.ndarray,
    X_va_seq: np.ndarray,
    y_va_cls: np.ndarray,
    X_te_seq: np.ndarray,
    y_tr_reg_z: np.ndarray | None = None,
    y_va_reg_z: np.ndarray | None = None,
    reg_weight: float = 0.45,
    epochs: int = 16,
    batch_size: int = 128,
    lr: float = 2.5e-3,
    weight_decay: float = 2.5e-2,
    patience: int = 5,
    seed: int = 42,
) -> dict[str, np.ndarray | None]:
    """
    Train either Baseline LSTM or TCN-BiGRU-Attn with identical optimization,
    optional dual-head continuous log-vol auxiliary loss, and strictly val-only
    early stopping (tracking best val BCE for classification and best val Huber
    for regression independently within one pass).
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    dual = y_tr_reg_z is not None and y_va_reg_z is not None
    n_feat = int(X_tr_seq.shape[2])

    if model_kind == "lstm":
        model: nn.Module = _BaselineLSTMDualHead(n_feat, hidden1=32, hidden2=16, dropout=0.25, dual_head=dual)
    elif model_kind == "tcn_bigru_attn":
        model = _TCNBiGRUAttnDualHead(
            n_feat, branch_ch=8, d_model=24, gru_hidden=12, n_heads=4, dropout=0.22, dual_head=dual
        )
    else:
        raise ValueError(f"Unknown model_kind: {model_kind}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1), eta_min=lr * 0.1)
    bce_loss = nn.BCEWithLogitsLoss()
    reg_loss_fn = nn.SmoothL1Loss(beta=0.5)

    Xtr_t = torch.from_numpy(X_tr_seq)
    ytr_c = torch.from_numpy(y_tr_cls.astype(np.float32))
    Xva_t = torch.from_numpy(X_va_seq)
    yva_c = torch.from_numpy(y_va_cls.astype(np.float32))
    Xte_t = torch.from_numpy(X_te_seq)

    if dual:
        ytr_r = torch.from_numpy(y_tr_reg_z.astype(np.float32))
        yva_r = torch.from_numpy(y_va_reg_z.astype(np.float32))
    else:
        ytr_r = None
        yva_r = None

    n_tr = int(Xtr_t.shape[0])
    best_clf_loss = float("inf")
    best_clf_state = copy.deepcopy(model.state_dict())
    best_reg_loss = float("inf")
    best_reg_state = copy.deepcopy(model.state_dict()) if dual else None
    best_joint_loss = float("inf")
    bad_epochs = 0

    for _ in range(epochs):
        model.train()
        perm = torch.randperm(n_tr)
        for start in range(0, n_tr, batch_size):
            bidx = perm[start : start + batch_size]
            optimizer.zero_grad(set_to_none=True)
            logits, reg_out = model(Xtr_t[bidx])
            loss = bce_loss(logits, ytr_c[bidx])
            if dual and reg_out is not None and ytr_r is not None:
                loss = loss + reg_weight * reg_loss_fn(reg_out, ytr_r[bidx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        scheduler.step()

        model.eval()
        with torch.no_grad():
            va_logits, va_reg = model(Xva_t)
            va_c_loss = float(bce_loss(va_logits, yva_c).item())
            if dual and va_reg is not None and yva_r is not None:
                va_r_loss = float(reg_loss_fn(va_reg, yva_r).item())
                va_j_loss = va_c_loss + reg_weight * va_r_loss
            else:
                va_r_loss = float("inf")
                va_j_loss = va_c_loss

        improved = False
        if va_c_loss < best_clf_loss:
            best_clf_loss = va_c_loss
            best_clf_state = copy.deepcopy(model.state_dict())
            improved = True
        if dual and va_r_loss < best_reg_loss:
            best_reg_loss = va_r_loss
            best_reg_state = copy.deepcopy(model.state_dict())
            improved = True
        if va_j_loss < best_joint_loss:
            best_joint_loss = va_j_loss
            improved = True

        if improved:
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                break

    model.load_state_dict(best_clf_state)
    model.eval()
    with torch.no_grad():
        p_va = torch.sigmoid(model(Xva_t)[0]).numpy().astype(np.float64)
        p_te = torch.sigmoid(model(Xte_t)[0]).numpy().astype(np.float64)

    r_va: np.ndarray | None = None
    r_te: np.ndarray | None = None
    if dual and best_reg_state is not None:
        model.load_state_dict(best_reg_state)
        model.eval()
        with torch.no_grad():
            va_out = model(Xva_t)[1]
            te_out = model(Xte_t)[1]
            if va_out is not None and te_out is not None:
                r_va = va_out.numpy().astype(np.float64)
                r_te = te_out.numpy().astype(np.float64)

    return {"p_val": p_va, "p_test": p_te, "r_val": r_va, "r_test": r_te}


# ===========================================================================
# Experiments 1 & 2: Volatility Regime Classification + Log-Vol Regression
# ===========================================================================
def run_vol_asset_horizon(
    asset: str,
    df_feat: pd.DataFrame,
    feat_cols: list[str],
    horizon: int,
    initial_train_val: int = 900,
    test_step: int = 270,
    lookback: int = 20,
    epochs: int = 16,
    seed: int = 42,
) -> dict[str, Any]:
    t0 = time.time()
    X_raw = df_feat[feat_cols].astype(float).to_numpy()
    lr1 = df_feat["target_lr1"].astype(float).to_numpy()
    dates = df_feat.index
    n_rows = len(df_feat)

    rv_fwd = _compute_forward_rv(lr1, horizon)
    log_rv_fwd = np.log(np.clip(rv_fwd, 1e-6, None))

    if horizon <= 5:
        pers_col = "har_rv_5"
    elif horizon <= 10:
        pers_col = "har_rv_10"
    else:
        pers_col = "har_rv_22"
    pers_series = df_feat[pers_col].astype(float).to_numpy()

    har_only_cols = [c for c in ("log_rv_1", "log_rv_5", "log_rv_22") if c in feat_cols]
    har_vix_cols = [c for c in ("log_rv_1", "log_rv_5", "log_rv_22", "log_vix") if c in feat_cols]
    har_only_idx = [feat_cols.index(c) for c in har_only_cols]
    har_vix_idx = [feat_cols.index(c) for c in har_vix_cols]

    splits = make_purged_walkforward_splits(
        n_rows=n_rows,
        initial_train_val=initial_train_val,
        test_step=test_step,
        horizon=horizon,
        val_ratio=0.18,
        min_idx=lookback - 1,
        max_folds=7,
    )

    fold_meta: list[dict[str, Any]] = []
    y_oos_list: list[np.ndarray] = []
    nov_masks: list[np.ndarray] = []

    preds_by_model: dict[str, list[np.ndarray]] = {m: [] for m in VOL_MODEL_NAMES}
    probs_by_model: dict[str, list[np.ndarray | None]] = {m: [] for m in VOL_MODEL_NAMES}
    taus_by_model: dict[str, list[float]] = {m: [] for m in VOL_MODEL_NAMES}
    conv_val_by_model: dict[str, list[np.ndarray]] = {m: [] for m in VOL_MODEL_NAMES}
    fold_acc_by_model: dict[str, list[float]] = {m: [] for m in VOL_MODEL_NAMES}
    clf_weights_log: list[list[float]] = []

    reg_true_list: list[np.ndarray] = []
    reg_preds: dict[str, list[np.ndarray]] = {m: [] for m in REG_MODEL_NAMES}
    reg_fold_r2: dict[str, list[float]] = {m: [] for m in REG_MODEL_NAMES}
    reg_weights_log: list[list[float]] = []

    for sp in splits:
        tr, va, te = sp["train_idx"], sp["val_idx"], sp["test_idx"]
        assert int(tr.max()) + horizon <= int(va.min())
        assert int(va.max()) + horizon <= int(te.min())
        assert int(te.max()) + horizon < n_rows

        scaler = RobustScaler().fit(X_raw[tr])
        X_sc = np.clip(scaler.transform(X_raw), -8.0, 8.0).astype(np.float32)

        # Train-only median threshold for binary volatility regime
        fold_median = float(np.median(rv_fwd[tr]))
        y_tr = (rv_fwd[tr] > fold_median).astype(int)
        y_va = (rv_fwd[va] > fold_median).astype(int)
        y_te = (rv_fwd[te] > fold_median).astype(int)

        # Train-only log-vol target standardization for neural dual-head regression
        ylog_tr = log_rv_fwd[tr]
        ylog_va = log_rv_fwd[va]
        ylog_te = log_rv_fwd[te]
        ylog_mu = float(np.mean(ylog_tr))
        ylog_sd = max(float(np.std(ylog_tr)), 1e-4)
        ylog_tr_z = (ylog_tr - ylog_mu) / ylog_sd
        ylog_va_z = (ylog_va - ylog_mu) / ylog_sd

        nov = np.zeros(len(te), dtype=bool)
        nov[::horizon] = True
        nov_masks.append(nov)
        y_oos_list.append(y_te)
        reg_true_list.append(ylog_te)

        fold_meta.append(
            {
                "fold": int(sp["fold"]),
                "train_start": str(dates[tr[0]].date()),
                "train_end": str(dates[tr[-1]].date()),
                "val_start": str(dates[va[0]].date()),
                "val_end": str(dates[va[-1]].date()),
                "test_start": str(dates[te[0]].date()),
                "test_end": str(dates[te[-1]].date()),
                "N_train": int(len(tr)),
                "N_val": int(len(va)),
                "N_test": int(len(te)),
                "train_median_rv_ann_pct": round(100.0 * fold_median, 2),
                "test_highvol_rate_pct": round(100.0 * float(np.mean(y_te)), 2),
            }
        )

        # 1. Always-Majority (Train Mode)
        maj_cls = int(round(float(np.mean(y_tr))))
        p_maj_pred = np.full(len(te), maj_cls, dtype=int)
        preds_by_model["Always-Majority (Train Mode)"].append(p_maj_pred)
        probs_by_model["Always-Majority (Train Mode)"].append(None)
        fold_acc_by_model["Always-Majority (Train Mode)"].append(
            round(100.0 * float(np.mean(p_maj_pred == y_te)), 2)
        )

        # 2. HAR-RV Persistence
        pers_med = float(np.median(pers_series[tr]))
        p_pers_pred = (pers_series[te] > pers_med).astype(int)
        preds_by_model["HAR-RV Persistence"].append(p_pers_pred)
        probs_by_model["HAR-RV Persistence"].append(pers_series[te])
        fold_acc_by_model["HAR-RV Persistence"].append(
            round(100.0 * float(np.mean(p_pers_pred == y_te)), 2)
        )

        # 3. LogisticRegression (L2) -- C tuned strictly on val_idx
        has_both_val = len(np.unique(y_va)) == 2
        best_score = -1e9
        p_lr_va = np.full(len(va), 0.5)
        p_lr_te = np.full(len(te), 0.5)
        for c_cand in (0.02, 0.1, 0.5):
            cand = LogisticRegression(C=c_cand, max_iter=1000, random_state=seed)
            cand.fit(X_sc[tr], y_tr)
            pv = cand.predict_proba(X_sc[va])[:, 1]
            sc = float(roc_auc_score(y_va, pv)) if has_both_val else -float(np.mean((y_va - pv) ** 2))
            if sc > best_score:
                best_score = sc
                p_lr_va = pv
                p_lr_te = cand.predict_proba(X_sc[te])[:, 1]
        tau_lr = _calibrate_threshold(y_va, p_lr_va)
        pred_lr = (p_lr_te >= tau_lr).astype(int)
        preds_by_model["LogisticRegression (L2)"].append(pred_lr)
        probs_by_model["LogisticRegression (L2)"].append(p_lr_te)
        taus_by_model["LogisticRegression (L2)"].append(tau_lr)
        conv_val_by_model["LogisticRegression (L2)"].append(np.abs(p_lr_va - tau_lr))
        fold_acc_by_model["LogisticRegression (L2)"].append(
            round(100.0 * float(np.mean(pred_lr == y_te)), 2)
        )

        # 4. HistGradientBoosting
        hgb = HistGradientBoostingClassifier(
            max_depth=3,
            learning_rate=0.03,
            max_iter=140,
            min_samples_leaf=30,
            l2_regularization=3.0,
            random_state=seed + sp["fold"],
        )
        hgb.fit(X_sc[tr], y_tr)
        p_hgb_va = hgb.predict_proba(X_sc[va])[:, 1]
        p_hgb_te = hgb.predict_proba(X_sc[te])[:, 1]
        tau_hgb = _calibrate_threshold(y_va, p_hgb_va)
        pred_hgb = (p_hgb_te >= tau_hgb).astype(int)
        preds_by_model["HistGradientBoosting"].append(pred_hgb)
        probs_by_model["HistGradientBoosting"].append(p_hgb_te)
        taus_by_model["HistGradientBoosting"].append(tau_hgb)
        conv_val_by_model["HistGradientBoosting"].append(np.abs(p_hgb_va - tau_hgb))
        fold_acc_by_model["HistGradientBoosting"].append(
            round(100.0 * float(np.mean(pred_hgb == y_te)), 2)
        )

        # Sequences shared identically by Baseline LSTM and TCN-BiGRU-Attn
        Xtr_seq = _build_sequences(X_sc, tr, lookback)
        Xva_seq = _build_sequences(X_sc, va, lookback)
        Xte_seq = _build_sequences(X_sc, te, lookback)
        fold_seed = seed + 1000 * horizon + 10 * int(sp["fold"])

        # 5. Baseline LSTM-VolRegime (32->16) dual-head
        f_t0 = time.time()
        lstm_out = _train_neural_multitask(
            "lstm",
            Xtr_seq,
            y_tr,
            Xva_seq,
            y_va,
            Xte_seq,
            y_tr_reg_z=ylog_tr_z,
            y_va_reg_z=ylog_va_z,
            reg_weight=0.45,
            epochs=epochs,
            batch_size=256,
            lr=4e-3,
            weight_decay=2.5e-2,
            patience=4,
            seed=fold_seed,
        )
        p_lstm_va = np.asarray(lstm_out["p_val"], dtype=np.float64)
        p_lstm_te = np.asarray(lstm_out["p_test"], dtype=np.float64)
        tau_lstm = _calibrate_threshold(y_va, p_lstm_va)
        pred_lstm = (p_lstm_te >= tau_lstm).astype(int)
        preds_by_model["Baseline LSTM-VolRegime (32->16)"].append(pred_lstm)
        probs_by_model["Baseline LSTM-VolRegime (32->16)"].append(p_lstm_te)
        taus_by_model["Baseline LSTM-VolRegime (32->16)"].append(tau_lstm)
        conv_val_by_model["Baseline LSTM-VolRegime (32->16)"].append(np.abs(p_lstm_va - tau_lstm))
        fold_acc_by_model["Baseline LSTM-VolRegime (32->16)"].append(
            round(100.0 * float(np.mean(pred_lstm == y_te)), 2)
        )

        # 6. TCN-BiGRU-Attn dual-head
        tcn_out = _train_neural_multitask(
            "tcn_bigru_attn",
            Xtr_seq,
            y_tr,
            Xva_seq,
            y_va,
            Xte_seq,
            y_tr_reg_z=ylog_tr_z,
            y_va_reg_z=ylog_va_z,
            reg_weight=0.45,
            epochs=epochs,
            batch_size=256,
            lr=4e-3,
            weight_decay=2.5e-2,
            patience=4,
            seed=fold_seed + 7,
        )
        p_tcn_va = np.asarray(tcn_out["p_val"], dtype=np.float64)
        p_tcn_te = np.asarray(tcn_out["p_test"], dtype=np.float64)
        tau_tcn = _calibrate_threshold(y_va, p_tcn_va)
        pred_tcn = (p_tcn_te >= tau_tcn).astype(int)
        preds_by_model["TCN-BiGRU-Attn"].append(pred_tcn)
        probs_by_model["TCN-BiGRU-Attn"].append(p_tcn_te)
        taus_by_model["TCN-BiGRU-Attn"].append(tau_tcn)
        conv_val_by_model["TCN-BiGRU-Attn"].append(np.abs(p_tcn_va - tau_tcn))
        fold_acc_by_model["TCN-BiGRU-Attn"].append(
            round(100.0 * float(np.mean(pred_tcn == y_te)), 2)
        )
        print(
            f"    fold {sp['fold']}/7 ({asset} {horizon}D) lstm={100*np.mean(pred_lstm==y_te):.1f}% "
            f"tcn={100*np.mean(pred_tcn==y_te):.1f}% [{time.time()-f_t0:.1f}s]",
            flush=True,
        )

        # 7. Deep Ensemble (TCN-BiGRU-Attn + LSTM + LR + HGB) -- val-only blend & threshold
        cw = _find_best_simplex_weights_clf(y_va, [p_tcn_va, p_lstm_va, p_lr_va, p_hgb_va])
        clf_weights_log.append(cw)
        p_ens_va = cw[0] * p_tcn_va + cw[1] * p_lstm_va + cw[2] * p_lr_va + cw[3] * p_hgb_va
        p_ens_te = cw[0] * p_tcn_te + cw[1] * p_lstm_te + cw[2] * p_lr_te + cw[3] * p_hgb_te
        tau_ens = _calibrate_threshold(y_va, p_ens_va)
        pred_ens = (p_ens_te >= tau_ens).astype(int)
        preds_by_model["Deep Ensemble (TCN-BiGRU-Attn + LSTM + LR + HGB)"].append(pred_ens)
        probs_by_model["Deep Ensemble (TCN-BiGRU-Attn + LSTM + LR + HGB)"].append(p_ens_te)
        taus_by_model["Deep Ensemble (TCN-BiGRU-Attn + LSTM + LR + HGB)"].append(tau_ens)
        conv_val_by_model["Deep Ensemble (TCN-BiGRU-Attn + LSTM + LR + HGB)"].append(
            np.abs(p_ens_va - tau_ens)
        )
        fold_acc_by_model["Deep Ensemble (TCN-BiGRU-Attn + LSTM + LR + HGB)"].append(
            round(100.0 * float(np.mean(pred_ens == y_te)), 2)
        )

        # Continuous Log-Volatility Regression (strictly train-fit, val-blended)
        har_only = Ridge(alpha=5.0).fit(X_sc[tr][:, har_only_idx], ylog_tr)
        har_vix = Ridge(alpha=5.0).fit(X_sc[tr][:, har_vix_idx], ylog_tr)
        ridge_all = Ridge(alpha=25.0).fit(X_sc[tr], ylog_tr)

        r_har_only_te = har_only.predict(X_sc[te][:, har_only_idx])
        r_har_vix_va = har_vix.predict(X_sc[va][:, har_vix_idx])
        r_har_vix_te = har_vix.predict(X_sc[te][:, har_vix_idx])
        r_ridge_te = ridge_all.predict(X_sc[te])

        r_lstm_va = np.asarray(lstm_out["r_val"], dtype=np.float64) * ylog_sd + ylog_mu
        r_lstm_te = np.asarray(lstm_out["r_test"], dtype=np.float64) * ylog_sd + ylog_mu
        r_tcn_va = np.asarray(tcn_out["r_val"], dtype=np.float64) * ylog_sd + ylog_mu
        r_tcn_te = np.asarray(tcn_out["r_test"], dtype=np.float64) * ylog_sd + ylog_mu

        rw = _find_best_simplex_weights_reg(ylog_va, [r_tcn_va, r_lstm_va, r_har_vix_va])
        reg_weights_log.append(rw)
        r_ens_te = rw[0] * r_tcn_te + rw[1] * r_lstm_te + rw[2] * r_har_vix_te

        fold_reg_map = {
            "HAR-RV (1,5,22) Ridge": r_har_only_te,
            "HAR-RV + VIX Ridge": r_har_vix_te,
            "Ridge (All Features)": r_ridge_te,
            "Baseline LSTM-LogVolReg": r_lstm_te,
            "TCN-BiGRU-Attn-LogVolReg": r_tcn_te,
            "Deep Reg Ensemble (TCN-BiGRU-Attn + LSTM + HAR-RV)": r_ens_te,
        }
        for rm, rp in fold_reg_map.items():
            reg_preds[rm].append(rp)
            reg_fold_r2[rm].append(round(float(r2_score(ylog_te, rp)), 4))

    # Aggregate classification OOS metrics
    y_cat = np.concatenate(y_oos_list)
    nov_cat = np.concatenate(nov_masks)
    pos_rate_oos = float(np.mean(y_cat))
    maj_rate_oos = max(pos_rate_oos, 1.0 - pos_rate_oos)
    nov_pos_rate = float(np.mean(y_cat[nov_cat]))
    nov_maj_rate = max(nov_pos_rate, 1.0 - nov_pos_rate)

    models_out: dict[str, Any] = {}
    for mname in VOL_MODEL_NAMES:
        pred_cat = np.concatenate(preds_by_model[mname])
        prob_cat = None if probs_by_model[mname][0] is None else np.concatenate(probs_by_model[mname])
        full_m = _eval_binary(y_cat, pred_cat, prob_cat, base_rate=maj_rate_oos)
        nov_m = _eval_binary(
            y_cat[nov_cat],
            pred_cat[nov_cat],
            None if prob_cat is None else prob_cat[nov_cat],
            base_rate=nov_maj_rate,
        )
        entry: dict[str, Any] = {
            "full_oos": {
                **full_m,
                "per_fold_acc_pct": fold_acc_by_model[mname],
                "mean_fold_acc_pct": round(float(np.mean(fold_acc_by_model[mname])), 2),
                "std_fold_acc_pct": round(float(np.std(fold_acc_by_model[mname], ddof=1)), 2)
                if len(fold_acc_by_model[mname]) > 1
                else 0.0,
            },
            "non_overlapping": nov_m,
        }
        if conv_val_by_model[mname]:
            entry["selective_gating"] = _evaluate_selective_gating(
                y_oos_list=y_oos_list,
                p_oos_list=[p for p in probs_by_model[mname] if p is not None],
                tau_list=taus_by_model[mname],
                conv_val_list=conv_val_by_model[mname],
                coverages=VOL_SELECTIVE_COVERAGES,
                base_rate=maj_rate_oos,
            )
        models_out[mname] = entry

    # Paired head-to-head comparison: TCN-BiGRU-Attn vs Baseline LSTM
    pred_tcn_all = np.concatenate(preds_by_model["TCN-BiGRU-Attn"])
    pred_lstm_all = np.concatenate(preds_by_model["Baseline LSTM-VolRegime (32->16)"])
    tcn_fm = models_out["TCN-BiGRU-Attn"]["full_oos"]
    lstm_fm = models_out["Baseline LSTM-VolRegime (32->16)"]["full_oos"]
    h2h = {
        "delta_Acc_pct": round(tcn_fm["Acc_pct"] - lstm_fm["Acc_pct"], 2),
        "delta_BalAcc_pct": round(tcn_fm["BalAcc_pct"] - lstm_fm["BalAcc_pct"], 2),
        "delta_ROC_AUC": round((tcn_fm["ROC_AUC"] or 0.0) - (lstm_fm["ROC_AUC"] or 0.0), 4),
        "mcnemar_full_oos": _mcnemar_exact(y_cat, pred_tcn_all, pred_lstm_all),
        "mcnemar_non_overlapping": _mcnemar_exact(
            y_cat[nov_cat], pred_tcn_all[nov_cat], pred_lstm_all[nov_cat]
        ),
    }

    # Aggregate regression OOS metrics
    ylog_cat = np.concatenate(reg_true_list)
    reg_out: dict[str, Any] = {}
    for rm in REG_MODEL_NAMES:
        rp_cat = np.concatenate(reg_preds[rm])
        rm_metrics = _eval_regression(ylog_cat, rp_cat, nov_mask=nov_cat)
        rm_metrics["per_fold_R2_OOS"] = reg_fold_r2[rm]
        reg_out[rm] = rm_metrics

    mean_cw = np.mean(np.asarray(clf_weights_log), axis=0)
    mean_rw = np.mean(np.asarray(reg_weights_log), axis=0)
    elapsed = round(time.time() - t0, 1)

    ens_fm = models_out["Deep Ensemble (TCN-BiGRU-Attn + LSTM + LR + HGB)"]["full_oos"]
    print(
        f"  [{asset:4s} | H={horizon:2d}D] N={len(y_cat):4d} (NonOv={int(np.sum(nov_cat)):3d}) | "
        f"LSTM={lstm_fm['Acc_pct']:5.2f}% (AUC={lstm_fm['ROC_AUC']:.3f}) | "
        f"TCN={tcn_fm['Acc_pct']:5.2f}% (AUC={tcn_fm['ROC_AUC']:.3f}, dAcc={h2h['delta_Acc_pct']:+.2f}) | "
        f"Ens={ens_fm['Acc_pct']:5.2f}% (Bal={ens_fm['BalAcc_pct']:5.2f}%, AUC={ens_fm['ROC_AUC']:.3f}) | "
        f"R2 HAR={reg_out['HAR-RV + VIX Ridge']['R2_OOS']:.3f} "
        f"TCN={reg_out['TCN-BiGRU-Attn-LogVolReg']['R2_OOS']:.3f} "
        f"REns={reg_out['Deep Reg Ensemble (TCN-BiGRU-Attn + LSTM + HAR-RV)']['R2_OOS']:.3f} "
        f"| {elapsed:.1f}s",
        flush=True,
    )

    return {
        "asset": asset,
        "horizon_days": horizon,
        "persistence_feature": pers_col,
        "n_features": len(feat_cols),
        "n_folds": len(splits),
        "purge_gap_days": horizon,
        "N_OOS": int(len(y_cat)),
        "NonOverlap_N": int(np.sum(nov_cat)),
        "Actual_HighVol_Rate_pct": round(100.0 * pos_rate_oos, 2),
        "Majority_Base_Rate_pct": round(100.0 * maj_rate_oos, 2),
        "mean_clf_ensemble_weights_tcn_lstm_lr_hgb": [round(float(x), 3) for x in mean_cw],
        "mean_reg_ensemble_weights_tcn_lstm_har": [round(float(x), 3) for x in mean_rw],
        "tcn_vs_lstm_head_to_head": h2h,
        "folds": fold_meta,
        "models": models_out,
        "continuous_log_vol_regression": reg_out,
        "runtime_sec": elapsed,
    }


# ===========================================================================
# Experiment 3: Selective Directional T+1 Meta-Check (Dataset A + FinBERT)
# ===========================================================================
def run_directional_dataset_a_check(
    lookback: int = 20,
    epochs: int = 20,
    seed: int = 42,
) -> dict[str, Any]:
    t0 = time.time()
    da, price_cols = load_dataset_a_no_tf()
    hybrid_cols = price_cols + list(SENTIMENT_FEATURES)
    close = da["Close"].astype(float).to_numpy()
    n_rows = len(da)
    horizon = 1

    # Forward T+1 binary return target: Close[t+1] > Close[t]
    y_all = np.zeros(n_rows, dtype=int)
    y_all[:-1] = (close[1:] > close[:-1]).astype(int)

    X_price_raw = da[price_cols].astype(float).to_numpy()
    X_hyb_raw = da[hybrid_cols].astype(float).to_numpy()
    dates = da.index

    splits = make_purged_walkforward_splits(
        n_rows=n_rows,
        initial_train_val=420,
        test_step=95,
        horizon=horizon,
        val_ratio=0.20,
        min_idx=lookback - 1,
        max_folds=7,
    )

    y_oos_list: list[np.ndarray] = []
    fold_meta: list[dict[str, Any]] = []
    preds_by_model: dict[str, list[np.ndarray]] = {m: [] for m in DIR_MODEL_NAMES}
    probs_by_model: dict[str, list[np.ndarray | None]] = {m: [] for m in DIR_MODEL_NAMES}
    taus_by_model: dict[str, list[float]] = {m: [] for m in DIR_MODEL_NAMES}
    conv_val_by_model: dict[str, list[np.ndarray]] = {m: [] for m in DIR_MODEL_NAMES}
    fold_acc_by_model: dict[str, list[float]] = {m: [] for m in DIR_MODEL_NAMES}
    ens_weights_log: list[list[float]] = []

    for sp in splits:
        tr, va, te = sp["train_idx"], sp["val_idx"], sp["test_idx"]
        assert int(tr.max()) + 1 <= int(va.min())
        assert int(va.max()) + 1 <= int(te.min())
        assert int(te.max()) + 1 < n_rows

        y_tr, y_va, y_te = y_all[tr], y_all[va], y_all[te]
        y_oos_list.append(y_te)
        fold_meta.append(
            {
                "fold": int(sp["fold"]),
                "train_start": str(dates[tr[0]].date()),
                "train_end": str(dates[tr[-1]].date()),
                "val_start": str(dates[va[0]].date()),
                "val_end": str(dates[va[-1]].date()),
                "test_start": str(dates[te[0]].date()),
                "test_end": str(dates[te[-1]].date()),
                "N_train": int(len(tr)),
                "N_val": int(len(va)),
                "N_test": int(len(te)),
                "test_up_rate_pct": round(100.0 * float(np.mean(y_te)), 2),
            }
        )

        # Fit separate train-only RobustScalers
        sc_p = RobustScaler().fit(X_price_raw[tr])
        Xp = np.clip(sc_p.transform(X_price_raw), -8.0, 8.0).astype(np.float32)

        sc_h = RobustScaler().fit(X_hyb_raw[tr])
        Xh = np.clip(sc_h.transform(X_hyb_raw), -8.0, 8.0).astype(np.float32)

        # 1. Always-Up (Train Mode)
        maj_cls = int(round(float(np.mean(y_tr))))
        p_maj = np.full(len(te), maj_cls, dtype=int)
        preds_by_model["Always-Up (Train Mode)"].append(p_maj)
        probs_by_model["Always-Up (Train Mode)"].append(None)
        fold_acc_by_model["Always-Up (Train Mode)"].append(round(100.0 * float(np.mean(p_maj == y_te)), 2))

        # 2. LogisticRegression (L2, Price+FinBERT) -- C tuned on val_idx
        has_both_val = len(np.unique(y_va)) == 2
        best_sc = -1e9
        p_lr_va = np.full(len(va), 0.5)
        p_lr_te = np.full(len(te), 0.5)
        for c_cand in (0.01, 0.05, 0.2):
            cand = LogisticRegression(C=c_cand, max_iter=1000, random_state=seed)
            cand.fit(Xh[tr], y_tr)
            pv = cand.predict_proba(Xh[va])[:, 1]
            sc = float(roc_auc_score(y_va, pv)) if has_both_val else -float(np.mean((y_va - pv) ** 2))
            if sc > best_sc:
                best_sc = sc
                p_lr_va = pv
                p_lr_te = cand.predict_proba(Xh[te])[:, 1]
        tau_lr = _calibrate_threshold(y_va, p_lr_va)
        pred_lr = (p_lr_te >= tau_lr).astype(int)
        preds_by_model["LogisticRegression (L2, Price+FinBERT)"].append(pred_lr)
        probs_by_model["LogisticRegression (L2, Price+FinBERT)"].append(p_lr_te)
        taus_by_model["LogisticRegression (L2, Price+FinBERT)"].append(tau_lr)
        conv_val_by_model["LogisticRegression (L2, Price+FinBERT)"].append(np.abs(p_lr_va - tau_lr))
        fold_acc_by_model["LogisticRegression (L2, Price+FinBERT)"].append(
            round(100.0 * float(np.mean(pred_lr == y_te)), 2)
        )

        Xtr_h = _build_sequences(Xh, tr, lookback)
        Xva_h = _build_sequences(Xh, va, lookback)
        Xte_h = _build_sequences(Xh, te, lookback)
        Xtr_p = _build_sequences(Xp, tr, lookback)
        Xva_p = _build_sequences(Xp, va, lookback)
        Xte_p = _build_sequences(Xp, te, lookback)
        fseed = seed + 9000 + 10 * int(sp["fold"])

        # 3. Baseline LSTM-Dir (Price+FinBERT)
        lstm_d = _train_neural_multitask(
            "lstm", Xtr_h, y_tr, Xva_h, y_va, Xte_h,
            epochs=epochs, batch_size=128, lr=3e-3, weight_decay=3e-2, patience=4, seed=fseed
        )
        p_lstm_va = np.asarray(lstm_d["p_val"], dtype=np.float64)
        p_lstm_te = np.asarray(lstm_d["p_test"], dtype=np.float64)
        tau_lstm = _calibrate_threshold(y_va, p_lstm_va)
        pred_lstm = (p_lstm_te >= tau_lstm).astype(int)
        preds_by_model["Baseline LSTM-Dir (Price+FinBERT)"].append(pred_lstm)
        probs_by_model["Baseline LSTM-Dir (Price+FinBERT)"].append(p_lstm_te)
        taus_by_model["Baseline LSTM-Dir (Price+FinBERT)"].append(tau_lstm)
        conv_val_by_model["Baseline LSTM-Dir (Price+FinBERT)"].append(np.abs(p_lstm_va - tau_lstm))
        fold_acc_by_model["Baseline LSTM-Dir (Price+FinBERT)"].append(
            round(100.0 * float(np.mean(pred_lstm == y_te)), 2)
        )

        # 4. TCN-BiGRU-Attn-Dir (Price-Only ablation)
        tcn_p = _train_neural_multitask(
            "tcn_bigru_attn", Xtr_p, y_tr, Xva_p, y_va, Xte_p,
            epochs=epochs, batch_size=128, lr=3e-3, weight_decay=3e-2, patience=4, seed=fseed + 3
        )
        p_tcnp_va = np.asarray(tcn_p["p_val"], dtype=np.float64)
        p_tcnp_te = np.asarray(tcn_p["p_test"], dtype=np.float64)
        tau_tcnp = _calibrate_threshold(y_va, p_tcnp_va)
        pred_tcnp = (p_tcnp_te >= tau_tcnp).astype(int)
        preds_by_model["TCN-BiGRU-Attn-Dir (Price-Only)"].append(pred_tcnp)
        probs_by_model["TCN-BiGRU-Attn-Dir (Price-Only)"].append(p_tcnp_te)
        taus_by_model["TCN-BiGRU-Attn-Dir (Price-Only)"].append(tau_tcnp)
        conv_val_by_model["TCN-BiGRU-Attn-Dir (Price-Only)"].append(np.abs(p_tcnp_va - tau_tcnp))
        fold_acc_by_model["TCN-BiGRU-Attn-Dir (Price-Only)"].append(
            round(100.0 * float(np.mean(pred_tcnp == y_te)), 2)
        )

        # 5. TCN-BiGRU-Attn-Dir (Price+FinBERT)
        tcn_h = _train_neural_multitask(
            "tcn_bigru_attn", Xtr_h, y_tr, Xva_h, y_va, Xte_h,
            epochs=epochs, batch_size=128, lr=3e-3, weight_decay=3e-2, patience=4, seed=fseed + 7
        )
        p_tcnh_va = np.asarray(tcn_h["p_val"], dtype=np.float64)
        p_tcnh_te = np.asarray(tcn_h["p_test"], dtype=np.float64)
        tau_tcnh = _calibrate_threshold(y_va, p_tcnh_va)
        pred_tcnh = (p_tcnh_te >= tau_tcnh).astype(int)
        preds_by_model["TCN-BiGRU-Attn-Dir (Price+FinBERT)"].append(pred_tcnh)
        probs_by_model["TCN-BiGRU-Attn-Dir (Price+FinBERT)"].append(p_tcnh_te)
        taus_by_model["TCN-BiGRU-Attn-Dir (Price+FinBERT)"].append(tau_tcnh)
        conv_val_by_model["TCN-BiGRU-Attn-Dir (Price+FinBERT)"].append(np.abs(p_tcnh_va - tau_tcnh))
        fold_acc_by_model["TCN-BiGRU-Attn-Dir (Price+FinBERT)"].append(
            round(100.0 * float(np.mean(pred_tcnh == y_te)), 2)
        )

        # 6. Deep Ensemble (TCN-BiGRU-Attn + LSTM + LR)
        ew = _find_best_simplex_weights_clf(y_va, [p_tcnh_va, p_lstm_va, p_lr_va])
        ens_weights_log.append(ew)
        p_ens_va = ew[0] * p_tcnh_va + ew[1] * p_lstm_va + ew[2] * p_lr_va
        p_ens_te = ew[0] * p_tcnh_te + ew[1] * p_lstm_te + ew[2] * p_lr_te
        tau_ens = _calibrate_threshold(y_va, p_ens_va)
        pred_ens = (p_ens_te >= tau_ens).astype(int)
        preds_by_model["Deep Ensemble (TCN-BiGRU-Attn + LSTM + LR)"].append(pred_ens)
        probs_by_model["Deep Ensemble (TCN-BiGRU-Attn + LSTM + LR)"].append(p_ens_te)
        taus_by_model["Deep Ensemble (TCN-BiGRU-Attn + LSTM + LR)"].append(tau_ens)
        conv_val_by_model["Deep Ensemble (TCN-BiGRU-Attn + LSTM + LR)"].append(np.abs(p_ens_va - tau_ens))
        fold_acc_by_model["Deep Ensemble (TCN-BiGRU-Attn + LSTM + LR)"].append(
            round(100.0 * float(np.mean(pred_ens == y_te)), 2)
        )

    y_cat = np.concatenate(y_oos_list)
    pos_rate = float(np.mean(y_cat))
    maj_rate = max(pos_rate, 1.0 - pos_rate)

    models_out: dict[str, Any] = {}
    for mname in DIR_MODEL_NAMES:
        pred_cat = np.concatenate(preds_by_model[mname])
        prob_cat = None if probs_by_model[mname][0] is None else np.concatenate(probs_by_model[mname])
        full_m = _eval_binary(y_cat, pred_cat, prob_cat, base_rate=maj_rate)
        entry: dict[str, Any] = {
            "full_oos": {
                **full_m,
                "per_fold_acc_pct": fold_acc_by_model[mname],
                "mean_fold_acc_pct": round(float(np.mean(fold_acc_by_model[mname])), 2),
                "std_fold_acc_pct": round(float(np.std(fold_acc_by_model[mname], ddof=1)), 2)
                if len(fold_acc_by_model[mname]) > 1
                else 0.0,
            }
        }
        if conv_val_by_model[mname]:
            entry["selective_gating"] = _evaluate_selective_gating(
                y_oos_list=y_oos_list,
                p_oos_list=[p for p in probs_by_model[mname] if p is not None],
                tau_list=taus_by_model[mname],
                conv_val_list=conv_val_by_model[mname],
                coverages=DIR_SELECTIVE_COVERAGES,
                base_rate=maj_rate,
            )
        models_out[mname] = entry

    pred_tcnh_all = np.concatenate(preds_by_model["TCN-BiGRU-Attn-Dir (Price+FinBERT)"])
    pred_lstm_all = np.concatenate(preds_by_model["Baseline LSTM-Dir (Price+FinBERT)"])
    tcnh_fm = models_out["TCN-BiGRU-Attn-Dir (Price+FinBERT)"]["full_oos"]
    lstm_fm = models_out["Baseline LSTM-Dir (Price+FinBERT)"]["full_oos"]
    h2h = {
        "delta_DirAcc_pct": round(tcnh_fm["Acc_pct"] - lstm_fm["Acc_pct"], 2),
        "delta_BalAcc_pct": round(tcnh_fm["BalAcc_pct"] - lstm_fm["BalAcc_pct"], 2),
        "delta_ROC_AUC": round((tcnh_fm["ROC_AUC"] or 0.0) - (lstm_fm["ROC_AUC"] or 0.0), 4),
        "mcnemar_full_oos": _mcnemar_exact(y_cat, pred_tcnh_all, pred_lstm_all),
    }

    mean_ew = np.mean(np.asarray(ens_weights_log), axis=0)
    elapsed = round(time.time() - t0, 1)
    print(
        f"  [Dataset A T+1 + FinBERT] N={len(y_cat):3d} (UpRate={100*pos_rate:.2f}%) | "
        f"LSTM={lstm_fm['Acc_pct']:5.2f}% (AUC={lstm_fm['ROC_AUC']}) | "
        f"TCN+FB={tcnh_fm['Acc_pct']:5.2f}% (AUC={tcnh_fm['ROC_AUC']}, dAcc={h2h['delta_DirAcc_pct']:+.2f}) | "
        f"TCN-Price={models_out['TCN-BiGRU-Attn-Dir (Price-Only)']['full_oos']['Acc_pct']:5.2f}% | "
        f"Ens={models_out['Deep Ensemble (TCN-BiGRU-Attn + LSTM + LR)']['full_oos']['Acc_pct']:5.2f}% "
        f"| {elapsed:.1f}s",
        flush=True,
    )

    return {
        "dataset": "Dataset A (2016-2020 AAPL + cutoff-aligned FinBERT)",
        "rows_after_warmup": int(n_rows),
        "start_date": str(dates.min().date()),
        "end_date": str(dates.max().date()),
        "n_price_features": len(price_cols),
        "n_sentiment_features": len(SENTIMENT_FEATURES),
        "n_hybrid_features": len(hybrid_cols),
        "n_folds": len(splits),
        "purge_gap_days": horizon,
        "N_OOS": int(len(y_cat)),
        "Actual_Up_Rate_pct": round(100.0 * pos_rate, 2),
        "Majority_Base_Rate_pct": round(100.0 * maj_rate, 2),
        "mean_ensemble_weights_tcn_lstm_lr": [round(float(x), 3) for x in mean_ew],
        "tcn_vs_lstm_head_to_head": h2h,
        "folds": fold_meta,
        "models": models_out,
        "runtime_sec": elapsed,
    }


# ===========================================================================
# Qualification Collector (strict anti-base-rate-illusion rules)
# ===========================================================================
def _collect_achieved_70_plus(
    vol_results: dict[str, dict[str, Any]],
    dir_result: dict[str, Any],
) -> list[dict[str, Any]]:
    """
    Volatility regime qualification:
      Acc_pct >= 70.0 AND BalAcc_pct >= 70.0 AND ROC_AUC >= 0.75
      AND N_OOS >= 200 AND p_vs_50 < 1e-10 AND p_vs_base < 0.05
    Directional T+1 qualification (reported honestly if any bin passes):
      Acc_pct >= 70.0 AND BalAcc_pct >= 70.0 AND N_OOS >= 30
      AND p_vs_50 < 0.05 AND p_vs_base < 0.05
    """
    hits: list[dict[str, Any]] = []
    for asset, h_map in vol_results.items():
        for h_key, h_res in h_map.items():
            for mname, m_res in h_res["models"].items():
                fm = m_res["full_oos"]
                auc = fm["ROC_AUC"]
                if (
                    fm["Acc_pct"] >= 70.0
                    and fm["BalAcc_pct"] >= 70.0
                    and auc is not None
                    and auc >= 0.75
                    and fm["N_OOS"] >= 200
                    and fm["p_vs_50"] < 1e-10
                    and fm["p_vs_base"] < 0.05
                ):
                    hits.append(
                        {
                            "track": "vol_regime",
                            "asset": asset,
                            "horizon": h_key,
                            "model": mname,
                            "coverage_mode": "100%_full_oos",
                            "target_coverage_pct": 100,
                            "realized_coverage_pct": 100.0,
                            "N_OOS": fm["N_OOS"],
                            "Acc_pct": fm["Acc_pct"],
                            "BalAcc_pct": fm["BalAcc_pct"],
                            "ROC_AUC": auc,
                            "MCC": fm["MCC"],
                            "Base_Rate_pct": fm["Base_Rate_pct"],
                            "p_vs_50": fm["p_vs_50"],
                            "p_vs_base": fm["p_vs_base"],
                            "NonOverlap_Acc_pct": m_res["non_overlapping"]["Acc_pct"],
                            "NonOverlap_BalAcc_pct": m_res["non_overlapping"]["BalAcc_pct"],
                            "NonOverlap_N": m_res["non_overlapping"]["N_OOS"],
                        }
                    )
                for sb in m_res.get("selective_gating", []):
                    s_auc = sb["ROC_AUC"]
                    if (
                        sb["Acc_pct"] >= 70.0
                        and sb["BalAcc_pct"] >= 70.0
                        and s_auc is not None
                        and s_auc >= 0.75
                        and sb["N_OOS"] >= 200
                        and sb["p_vs_50"] < 1e-10
                        and sb["p_vs_base"] < 0.05
                    ):
                        hits.append(
                            {
                                "track": "vol_regime",
                                "asset": asset,
                                "horizon": h_key,
                                "model": mname,
                                "coverage_mode": f"val_gated_{sb['target_coverage_pct']}pct",
                                "target_coverage_pct": sb["target_coverage_pct"],
                                "realized_coverage_pct": sb["realized_coverage_pct"],
                                "N_OOS": sb["N_OOS"],
                                "Acc_pct": sb["Acc_pct"],
                                "BalAcc_pct": sb["BalAcc_pct"],
                                "ROC_AUC": s_auc,
                                "MCC": sb["MCC"],
                                "Base_Rate_pct": sb["Base_Rate_pct"],
                                "p_vs_50": sb["p_vs_50"],
                                "p_vs_base": sb["p_vs_base"],
                            }
                        )

    # Check Dataset A directional T+1 honestly
    for mname, m_res in dir_result["models"].items():
        fm = m_res["full_oos"]
        if (
            fm["Acc_pct"] >= 70.0
            and fm["BalAcc_pct"] >= 70.0
            and fm["N_OOS"] >= 30
            and fm["p_vs_50"] < 0.05
            and fm["p_vs_base"] < 0.05
        ):
            hits.append(
                {
                    "track": "directional_t1_finbert",
                    "asset": "AAPL_DatasetA",
                    "horizon": "1D",
                    "model": mname,
                    "coverage_mode": "100%_full_oos",
                    "target_coverage_pct": 100,
                    "realized_coverage_pct": 100.0,
                    "N_OOS": fm["N_OOS"],
                    "Acc_pct": fm["Acc_pct"],
                    "BalAcc_pct": fm["BalAcc_pct"],
                    "ROC_AUC": fm["ROC_AUC"],
                    "MCC": fm["MCC"],
                    "Base_Rate_pct": fm["Base_Rate_pct"],
                    "p_vs_50": fm["p_vs_50"],
                    "p_vs_base": fm["p_vs_base"],
                }
            )
        for sb in m_res.get("selective_gating", []):
            if (
                sb["Acc_pct"] >= 70.0
                and sb["BalAcc_pct"] >= 70.0
                and sb["N_OOS"] >= 30
                and sb["p_vs_50"] < 0.05
                and sb["p_vs_base"] < 0.05
            ):
                hits.append(
                    {
                        "track": "directional_t1_finbert",
                        "asset": "AAPL_DatasetA",
                        "horizon": "1D",
                        "model": mname,
                        "coverage_mode": f"val_gated_{sb['target_coverage_pct']}pct",
                        "target_coverage_pct": sb["target_coverage_pct"],
                        "realized_coverage_pct": sb["realized_coverage_pct"],
                        "N_OOS": sb["N_OOS"],
                        "Acc_pct": sb["Acc_pct"],
                        "BalAcc_pct": sb["BalAcc_pct"],
                        "ROC_AUC": sb["ROC_AUC"],
                        "MCC": sb["MCC"],
                        "Base_Rate_pct": sb["Base_Rate_pct"],
                        "p_vs_50": sb["p_vs_50"],
                        "p_vs_base": sb["p_vs_base"],
                    }
                )

    hits.sort(
        key=lambda r: (
            0 if r["track"] == "vol_regime" else 1,
            0 if r["coverage_mode"] == "100%_full_oos" else 1,
            -r["BalAcc_pct"],
            -r["Acc_pct"],
        )
    )
    return hits


def main() -> None:
    t_start = time.time()
    torch.set_num_threads(1)

    raw_df = pd.read_csv(DATA_PATH, index_col=0, parse_dates=True)
    raw_df.index = pd.to_datetime(raw_df.index).tz_localize(None).normalize()
    raw_df = raw_df.sort_index()
    print(
        f"[Deep-Seq TCN-BiGRU-Attn] Loaded {DATA_PATH.name} shape={raw_df.shape} "
        f"({raw_df.index.min().date()} -> {raw_df.index.max().date()}) | torch={torch.__version__} threads=1",
        flush=True,
    )

    prefix_check = verify_prefix_invariance(raw_df)
    print(f"[Anti-Leakage] Prefix-invariance check passed: {prefix_check}", flush=True)

    # Report compact parameter counts for transparency
    dummy_f = 28
    param_counts = {
        "baseline_lstm_32_16_dual": _count_params(_BaselineLSTMDualHead(dummy_f, dual_head=True)),
        "tcn_bigru_attn_dual": _count_params(
            _TCNBiGRUAttnDualHead(
                dummy_f, branch_ch=8, d_model=24, gru_hidden=12, n_heads=4, dual_head=True
            )
        ),
    }
    print(f"[Architectures] Trainable params (at F={dummy_f}): {param_counts}", flush=True)

    asset_specs = [
        ("AAPL", "Close", True),
        ("SPY", "SPY_Close", False),
        ("QQQ", "QQQ_Close", False),
    ]

    vol_results: dict[str, dict[str, Any]] = {}
    feature_lists: dict[str, list[str]] = {}
    for asset, col, use_ohlc in asset_specs:
        df_feat, feat_cols = build_causal_vol_features(raw_df, target_col=col, use_ohlc=use_ohlc)
        feature_lists[asset] = feat_cols
        print(
            f"\n[Asset: {asset}] target_col={col} | use_ohlc={use_ohlc} | "
            f"rows={len(df_feat)} | features={len(feat_cols)}",
            flush=True,
        )
        h_out: dict[str, Any] = {}
        for h in HORIZONS:
            h_out[f"{h}D"] = run_vol_asset_horizon(
                asset=asset,
                df_feat=df_feat,
                feat_cols=feat_cols,
                horizon=h,
                initial_train_val=900,
                test_step=270,
                lookback=12,
                epochs=10,
                seed=42,
            )
        vol_results[asset] = h_out

    print("\n[Track 3: Selective Directional T+1 Meta-Check (Dataset A 2016-2020 + FinBERT)]", flush=True)
    dir_result = run_directional_dataset_a_check(lookback=12, epochs=14, seed=42)

    # Compact architecture comparison summary across all 9 (asset, horizon) vol cells
    wins_acc = 0
    wins_bal = 0
    wins_auc = 0
    wins_r2 = 0
    d_accs: list[float] = []
    d_bals: list[float] = []
    d_aucs: list[float] = []
    d_r2s: list[float] = []
    for asset, h_map in vol_results.items():
        for h_key, h_res in h_map.items():
            h2h = h_res["tcn_vs_lstm_head_to_head"]
            d_accs.append(h2h["delta_Acc_pct"])
            d_bals.append(h2h["delta_BalAcc_pct"])
            d_aucs.append(h2h["delta_ROC_AUC"])
            if h2h["delta_Acc_pct"] > 0:
                wins_acc += 1
            if h2h["delta_BalAcc_pct"] > 0:
                wins_bal += 1
            if h2h["delta_ROC_AUC"] > 0:
                wins_auc += 1
            reg = h_res["continuous_log_vol_regression"]
            dr2 = round(reg["TCN-BiGRU-Attn-LogVolReg"]["R2_OOS"] - reg["Baseline LSTM-LogVolReg"]["R2_OOS"], 4)
            d_r2s.append(dr2)
            if dr2 > 0:
                wins_r2 += 1

    achieved = _collect_achieved_70_plus(vol_results, dir_result)
    elapsed = round(time.time() - t_start, 1)

    payload: dict[str, Any] = {
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "runtime_sec": elapsed,
        "torch_version": torch.__version__,
        "torch_num_threads": 1,
        "dataset": {
            "path": "raw_data/prices/AAPL_ohlcv_extended.csv",
            "rows": int(raw_df.shape[0]),
            "cols": int(raw_df.shape[1]),
            "start_date": str(raw_df.index.min().date()),
            "end_date": str(raw_df.index.max().date()),
        },
        "anti_leakage_prefix_check": prefix_check,
        "architectures": {
            "baseline_lstm": "2-layer LSTM (32->16) + LayerNorm + Dropout(0.25) + Dual Head [logit, log_rv_z]",
            "tcn_bigru_attn": (
                "Multi-Scale Causal Conv1d (k=2 d=1, k=3 d=1, k=3 d=2; 8ch each) + Residual Linear(->24) "
                "+ BiGRU(hidden=12x2) + 4-Head Self-Attention + Learned Attn Pool + Current-Step Skip(16) "
                "+ Dual Head [logit, log_rv_z]"
            ),
            "trainable_params_at_F28": param_counts,
            "shared_training": {
                "loss": "BCEWithLogitsLoss + 0.45 * SmoothL1Loss(beta=0.5) [vol tracks]; BCE only [dir track]",
                "optimizer": "AdamW(lr=4e-3 vol / 3e-3 dir, weight_decay=2.5e-2 / 3e-2) + CosineAnnealingLR",
                "batch_size": "256 (vol) / 128 (dir)",
                "lookback": 12,
                "max_epochs_vol": 10,
                "max_epochs_dir": 14,
                "patience": "4 on strictly val_idx",
            },
        },
        "protocol": {
            "n_folds_vol": 7,
            "horizons_vol_days": HORIZONS,
            "initial_train_val_vol": 900,
            "test_step_vol": 270,
            "val_ratio_vol": 0.18,
            "selective_vol_coverages_pct": VOL_SELECTIVE_COVERAGES,
            "selective_dir_coverages_pct": DIR_SELECTIVE_COVERAGES,
            "anti_leakage_guarantees": [
                "Strictly causal features verified via runtime future-perturbation prefix-invariance check.",
                "Horizon purging enforced: max(train_idx)+H <= min(val_idx), max(val_idx)+H <= min(test_idx), max(test_idx)+H < n_rows.",
                "RobustScaler, volatility median threshold, and log-vol target mean/std fitted strictly on train_idx.",
                "Early stopping, probability threshold, simplex blend weights, and selective cutoffs fitted strictly on val_idx.",
            ],
            "qualification_criteria": {
                "vol_regime": "Acc>=70, BalAcc>=70, ROC_AUC>=0.75, N>=200, p_vs_50<1e-10, p_vs_base<0.05",
                "directional_t1_finbert": "Acc>=70, BalAcc>=70, N>=30, p_vs_50<0.05, p_vs_base<0.05",
            },
        },
        "tcn_vs_lstm_vol_summary": {
            "n_cells": 9,
            "tcn_wins_acc_out_of_9": wins_acc,
            "tcn_wins_balacc_out_of_9": wins_bal,
            "tcn_wins_roc_auc_out_of_9": wins_auc,
            "tcn_wins_logvol_r2_out_of_9": wins_r2,
            "mean_delta_Acc_pct": round(float(np.mean(d_accs)), 2),
            "mean_delta_BalAcc_pct": round(float(np.mean(d_bals)), 2),
            "mean_delta_ROC_AUC": round(float(np.mean(d_aucs)), 4),
            "mean_delta_logvol_R2_OOS": round(float(np.mean(d_r2s)), 4),
        },
        "features_by_asset": feature_lists,
        "achieved_70_plus_count": len(achieved),
        "achieved_70_plus": achieved,
        "assets": vol_results,
        "directional_t1_dataset_a_finbert": dir_result,
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")

    print("\n" + "=" * 96)
    print(f"DEEP-SEQ STUDY COMPLETE in {elapsed:.1f}s | Saved: {OUT_JSON}")
    print(
        f"TCN-BiGRU-Attn vs Baseline LSTM (9 asset-horizon cells): "
        f"Acc wins={wins_acc}/9 (mean {payload['tcn_vs_lstm_vol_summary']['mean_delta_Acc_pct']:+.2f}pp), "
        f"BalAcc wins={wins_bal}/9 ({payload['tcn_vs_lstm_vol_summary']['mean_delta_BalAcc_pct']:+.2f}pp), "
        f"AUC wins={wins_auc}/9 ({payload['tcn_vs_lstm_vol_summary']['mean_delta_ROC_AUC']:+.4f}), "
        f"R2 wins={wins_r2}/9 ({payload['tcn_vs_lstm_vol_summary']['mean_delta_logvol_R2_OOS']:+.4f})"
    )
    print(f"Qualified >=70% configurations (strict p_vs_base < 0.05): {len(achieved)}")
    print("=" * 96)
    for hit in achieved[:20]:
        print(
            f"  [{hit['track']:10s} | {hit['asset']:4s} {hit['horizon']:3s}] {hit['model']:48s} | "
            f"{hit['coverage_mode']:16s} | N={hit['N_OOS']:4d} | Acc={hit['Acc_pct']:5.2f}% | "
            f"Bal={hit['BalAcc_pct']:5.2f}% | AUC={hit['ROC_AUC']} | p50={hit['p_vs_50']} | pb={hit['p_vs_base']}"
        )


if __name__ == "__main__":
    main()
