"""
StockSentinel — Leak-Free 70%+ Realized Volatility & Risk Regime Breakthrough
------------------------------------------------------------------------------
Evaluates strictly causal volatility-regime classification and continuous
log-volatility regression across H in {5, 10, 20} trading days on:
  - AAPL (2015-2026, raw_data/prices/AAPL_ohlcv_extended.csv)
  - SPY  (cross-asset generalization via SPY_Close)
  - QQQ  (cross-asset generalization via QQQ_Close)

Anti-leakage protocol (zero exceptions):
  1. Every volatility/cross-asset feature in `build_causal_vol_features(df)` is
     strictly causal (depends only on information observed at or before close t).
  2. Chronological expanding walk-forward splits (7 folds) use
     `make_purged_walkforward_splits` from `src.advanced_targets`, enforcing:
       max(train_idx) + H <= min(val_idx)
       max(val_idx)   + H <= min(test_idx)
       max(test_idx)  + H <  n_rows
  3. Inside every fold, RobustScaler, the binary volatility-regime median
     threshold, ensemble blend weights, probability threshold, and selective
     conviction cutoffs are fitted strictly on train/val indices — never test.
  4. Reports 100%-coverage OOS metrics (with per-fold accuracies), val-calibrated
     selective conviction gating at 80%/70%/60%/50% target coverage, strictly
     non-overlapping (step = H) block metrics, and continuous log-volatility
     regression (OOS R^2 and Spearman rank correlation).

Output:
  results/breakthrough_70_volatility.json (finite JSON, allow_nan=False)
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

os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".mpl_cache"))
os.environ.setdefault("KERAS_HOME", str(ROOT / ".mpl_cache" / "keras"))
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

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

from src.advanced_targets import make_purged_walkforward_splits


HORIZONS = [5, 10, 20]
SELECTIVE_COVERAGES = [80, 70, 60, 50]
ANNUALIZE = math.sqrt(252.0)
EWMA_LAMBDA = 0.94
DATA_PATH = ROOT / "raw_data" / "prices" / "AAPL_ohlcv_extended.csv"
OUT_JSON = ROOT / "results" / "breakthrough_70_volatility.json"

MODEL_NAMES = [
    "Always-Majority (Train Mode)",
    "HAR-RV Persistence",
    "LogisticRegression (L2)",
    "HistGradientBoosting",
    "LSTM-VolRegime (32->16)",
    "Hybrid Stacked Ensemble (LSTM + LR + HGB)",
]


# ===========================================================================
# Strictly Causal Volatility & Cross-Asset Feature Builder
# ===========================================================================
def build_causal_vol_features(
    df: pd.DataFrame,
    target_col: str = "Close",
    use_ohlc: bool | None = None,
) -> tuple[pd.DataFrame, list[str]]:
    """
    Build strictly causal volatility, range-estimator, implied-risk, and
    cross-asset features (all quantities observed at or before session close t).

    Parameters
    ----------
    df : pd.DataFrame
        OHLCV + cross-asset DataFrame (e.g. AAPL_ohlcv_extended.csv).
    target_col : str
        Column representing the target asset close series ('Close', 'SPY_Close',
        or 'QQQ_Close').
    use_ohlc : bool | None
        Whether to compute OHLC range estimators (Parkinson, Garman-Klass,
        ATR(14)/Close). Defaults to True iff target_col == 'Close' and
        Open/High/Low columns are present.

    Returns
    -------
    (features_df, feature_cols)
        NaN-dropped DataFrame aligned to original datetime index containing
        `target_close` plus all causal feature columns.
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
    feat["target_lr1"] = lr1

    # HAR-RV(1, 5, 22) + intermediate 10D/20D realized volatility (annualized)
    rv1 = lr1.abs() * ANNUALIZE
    rv5 = np.sqrt(sq_r.rolling(5, min_periods=5).mean()) * ANNUALIZE
    rv10 = np.sqrt(sq_r.rolling(10, min_periods=10).mean()) * ANNUALIZE
    rv20 = np.sqrt(sq_r.rolling(20, min_periods=20).mean()) * ANNUALIZE
    rv22 = np.sqrt(sq_r.rolling(22, min_periods=22).mean()) * ANNUALIZE

    feat["har_rv_1"] = rv1
    feat["har_rv_5"] = rv5
    feat["har_rv_10"] = rv10
    feat["har_rv_20"] = rv20
    feat["har_rv_22"] = rv22

    # Log-volatility transforms stabilize variance for linear & neural models
    feat["log_rv_1"] = np.log(rv1.clip(lower=1e-4))
    feat["log_rv_5"] = np.log(rv5.clip(lower=1e-4))
    feat["log_rv_22"] = np.log(rv22.clip(lower=1e-4))

    # RiskMetrics EWMA realized volatility (lambda = 0.94 -> alpha = 0.06)
    ewma_var = sq_r.ewm(alpha=1.0 - EWMA_LAMBDA, adjust=False, min_periods=1).mean()
    ewma_vol = np.sqrt(ewma_var) * ANNUALIZE
    feat["ewma_vol_94"] = ewma_vol
    feat["log_ewma_vol_94"] = np.log(ewma_vol.clip(lower=1e-4))

    # Bollinger Band (20) bandwidth: (4 * sigma_20) / SMA_20
    sma20 = close.rolling(20, min_periods=20).mean().clip(lower=1e-8)
    std20 = close.rolling(20, min_periods=20).std(ddof=0)
    feat["bb20_bandwidth"] = (4.0 * std20) / sma20

    feature_cols = [
        "har_rv_1",
        "har_rv_5",
        "har_rv_10",
        "har_rv_20",
        "har_rv_22",
        "log_rv_1",
        "log_rv_5",
        "log_rv_22",
        "ewma_vol_94",
        "log_ewma_vol_94",
        "bb20_bandwidth",
    ]

    # OHLC range estimators (strictly causal)
    if use_ohlc:
        open_p = raw["Open"].astype(float).clip(lower=1e-8)
        high_p = raw["High"].astype(float).clip(lower=1e-8)
        low_p = raw["Low"].astype(float).clip(lower=1e-8)

        log_hl = np.log(high_p / low_p)
        log_co = np.log(close / open_p)

        # Parkinson high-low range estimator
        pk_var = (log_hl ** 2) / (4.0 * math.log(2.0))
        pk5 = np.sqrt(pk_var.rolling(5, min_periods=5).mean()) * ANNUALIZE
        pk22 = np.sqrt(pk_var.rolling(22, min_periods=22).mean()) * ANNUALIZE
        feat["parkinson_vol_5"] = pk5
        feat["parkinson_vol_22"] = pk22
        feat["log_parkinson_22"] = np.log(pk22.clip(lower=1e-4))

        # Garman-Klass OHLC estimator (daily variance clipped >= 0)
        gk_var = (0.5 * (log_hl ** 2) - (2.0 * math.log(2.0) - 1.0) * (log_co ** 2)).clip(
            lower=0.0
        )
        gk5 = np.sqrt(gk_var.rolling(5, min_periods=5).mean()) * ANNUALIZE
        gk22 = np.sqrt(gk_var.rolling(22, min_periods=22).mean()) * ANNUALIZE
        feat["garman_klass_vol_5"] = gk5
        feat["garman_klass_vol_22"] = gk22
        feat["log_garman_klass_22"] = np.log(gk22.clip(lower=1e-4))

        # Wilder ATR(14) / Close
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

    # Short/long volatility term structure ratio (strictly causal)
    feat["rv_ratio_5_22"] = rv5 / rv22.clip(lower=1e-4)
    feature_cols.append("rv_ratio_5_22")

    # Implied Volatility (VIX) level, changes, and implied-vs-realized risk premium
    if "VIX_Close" in raw.columns:
        vix = raw["VIX_Close"].astype(float).clip(lower=1e-4)
        feat["vix_level"] = vix
        feat["log_vix"] = np.log(vix)
        feat["vix_chg_5d"] = vix - vix.shift(5)
        feat["vix_chg_20d"] = vix - vix.shift(20)
        feat["vix_rv20_ratio"] = (vix / 100.0) / rv20.clip(lower=1e-4)
        feature_cols.extend(
            ["vix_level", "log_vix", "vix_chg_5d", "vix_chg_20d", "vix_rv20_ratio"]
        )

    # Cross-asset SPY & QQQ 5D/20D realized volatility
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

    # Treasury 10Y yield 5D change
    if "TNX_Close" in raw.columns:
        tnx = raw["TNX_Close"].astype(float)
        feat["tnx_chg_5d"] = tnx - tnx.shift(5)
        feature_cols.append("tnx_chg_5d")

    feat = feat.replace([np.inf, -np.inf], np.nan).dropna(subset=feature_cols + ["target_close", "target_lr1"]).copy()
    return feat, feature_cols


# ===========================================================================
# Helpers: Target Construction, Sequences, Metrics, Calibration
# ===========================================================================
def _compute_forward_rv(log_returns: np.ndarray, horizon: int) -> np.ndarray:
    """
    Compute forward H-day annualized realized volatility at each index t:
      rv_fwd[t] = sqrt(mean(r[t+1 : t+horizon+1]^2)) * sqrt(252)
    Entries with t + horizon >= len(log_returns) are left as 0.0 (never indexed
    by make_purged_walkforward_splits).
    """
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
    """Preserve scientific precision for ultra-small p-values (< 1e-10)."""
    if not math.isfinite(p):
        return 1.0
    if p == 0.0:
        return 0.0
    if p < 1e-6:
        return float(f"{p:.3e}")
    return round(float(p), 6)


def _calibrate_threshold(y_val: np.ndarray, p_val: np.ndarray) -> float:
    """Select probability threshold strictly on inner validation maximizing BalAcc."""
    best_t = 0.50
    best_score = -1.0
    has_both = len(np.unique(y_val)) == 2
    for t in np.linspace(0.30, 0.70, 41):
        pred = (p_val >= t).astype(int)
        if has_both:
            score = float(balanced_accuracy_score(y_val, pred))
        else:
            score = float(np.mean(pred == y_val))
        score -= 0.004 * abs(t - 0.50)
        if score > best_score:
            best_score = score
            best_t = float(t)
    return round(best_t, 4)


def _find_best_blend_weights(
    y_val: np.ndarray,
    probs_val_list: list[np.ndarray],
) -> tuple[float, float, float]:
    """Simplex grid search strictly on inner validation for [LSTM, LR, HGB]."""
    best_w = (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0)
    best_score = -1.0
    has_both = len(np.unique(y_val)) == 2
    grid = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
    for w0 in grid:
        for w1 in grid:
            w2 = round(1.0 - w0 - w1, 2)
            if w2 < -1e-9 or w2 > 0.8001:
                continue
            w2 = max(0.0, w2)
            blend = w0 * probs_val_list[0] + w1 * probs_val_list[1] + w2 * probs_val_list[2]
            if has_both:
                auc = float(roc_auc_score(y_val, blend))
                # Tiny entropy/diversification tie-breaker toward blended weights
                score = auc - 0.0005 * (w0 ** 2 + w1 ** 2 + w2 ** 2)
            else:
                score = -float(np.mean((y_val - blend) ** 2))
            if score > best_score:
                best_score = score
                best_w = (round(w0, 2), round(w1, 2), round(w2, 2))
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
            "F1_HighVol": 0.0,
            "Actual_HighVol_Rate_pct": 0.0,
            "HighVol_Pred_Share_pct": 0.0,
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
        "F1_HighVol": round(f1, 4),
        "Actual_HighVol_Rate_pct": round(100.0 * pos_rate, 2),
        "HighVol_Pred_Share_pct": round(100.0 * float(np.mean(y_pred)), 2),
        "p_vs_50": _format_p(_binom_p_greater(correct, n, 0.5)),
        "p_vs_base": _format_p(_binom_p_greater(correct, n, maj_rate)),
    }


def _evaluate_selective_gating(
    y_oos_list: list[np.ndarray],
    p_oos_list: list[np.ndarray],
    tau_list: list[float],
    conv_val_list: list[np.ndarray],
    coverages: list[int],
    base_rate: float,
) -> list[dict[str, Any]]:
    """
    Apply val-calibrated conviction gating per fold:
      cutoff_fold = percentile(|p_val - tau_fold|, 100 - target_cov)
      mask_fold   = |p_test - tau_fold| >= cutoff_fold
    Aggregate all gated OOS predictions across folds.
    """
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
            conv_te = np.abs(p_te - tau)
            mask = conv_te >= cutoff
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
                "Actual_HighVol_Rate_pct": m["Actual_HighVol_Rate_pct"],
                "p_vs_50": m["p_vs_50"],
                "p_vs_base": m["p_vs_base"],
            }
        )
    return out


# ===========================================================================
# PyTorch CPU 2-Layer LSTM Volatility Regime Classifier (32 -> 16)
# ===========================================================================
class _LSTMVolRegime(nn.Module):
    def __init__(self, n_features: int, hidden1: int = 32, hidden2: int = 16, dropout: float = 0.25):
        super().__init__()
        self.lstm1 = nn.LSTM(n_features, hidden1, batch_first=True)
        self.ln1 = nn.LayerNorm(hidden1)
        self.drop1 = nn.Dropout(dropout)
        self.lstm2 = nn.LSTM(hidden1, hidden2, batch_first=True)
        self.ln2 = nn.LayerNorm(hidden2)
        self.drop2 = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden2, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, _ = self.lstm1(x)
        h = self.drop1(self.ln1(h))
        h, _ = self.lstm2(h)
        h = self.drop2(self.ln2(h[:, -1, :]))
        return self.fc(h).squeeze(-1)


def _fit_lstm_vol(
    X_tr_seq: np.ndarray,
    y_tr: np.ndarray,
    X_va_seq: np.ndarray,
    y_va: np.ndarray,
    X_te_seq: np.ndarray,
    epochs: int = 10,
    batch_size: int = 128,
    lr: float = 3e-3,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    torch.manual_seed(seed)
    np.random.seed(seed)

    model = _LSTMVolRegime(n_features=X_tr_seq.shape[2], hidden1=32, hidden2=16, dropout=0.25)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-2)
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
            bidx = perm[start : start + batch_size]
            optimizer.zero_grad()
            logits = model(Xtr_t[bidx])
            loss = criterion(logits, ytr_t[bidx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        model.eval()
        with torch.no_grad():
            va_loss = float(criterion(model(Xva_t), yva_t).item())
        if va_loss < best_loss:
            best_loss = va_loss
            best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        p_val = torch.sigmoid(model(Xva_t)).cpu().numpy()
        p_test = torch.sigmoid(model(Xte_t)).cpu().numpy()
    return p_val.astype(np.float64), p_test.astype(np.float64)


# ===========================================================================
# Purged Expanding Walk-Forward Experiment Runner (Per Asset & Horizon)
# ===========================================================================
def run_asset_horizon(
    asset: str,
    df_feat: pd.DataFrame,
    feat_cols: list[str],
    horizon: int,
    initial_train_val: int = 900,
    test_step: int = 280,
    lookback: int = 20,
    epochs: int = 10,
    seed: int = 42,
) -> dict[str, Any]:
    t0 = time.time()
    X_raw = df_feat[feat_cols].astype(float).to_numpy()
    lr1 = df_feat["target_lr1"].astype(float).to_numpy()
    dates = df_feat.index
    n_rows = len(df_feat)

    rv_fwd = _compute_forward_rv(lr1, horizon)

    # Matching-horizon HAR-RV persistence proxy (strictly causal <= t)
    if horizon <= 5:
        pers_col = "har_rv_5"
    elif horizon <= 10:
        pers_col = "har_rv_10"
    else:
        pers_col = "har_rv_22"
    pers_series = df_feat[pers_col].astype(float).to_numpy()

    har_cols = [c for c in ("log_rv_1", "log_rv_5", "log_rv_22", "log_vix") if c in feat_cols]
    har_idx = [feat_cols.index(c) for c in har_cols]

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

    preds_by_model: dict[str, list[np.ndarray]] = {m: [] for m in MODEL_NAMES}
    probs_by_model: dict[str, list[np.ndarray | None]] = {m: [] for m in MODEL_NAMES}
    taus_by_model: dict[str, list[float]] = {m: [] for m in MODEL_NAMES}
    conv_val_by_model: dict[str, list[np.ndarray]] = {m: [] for m in MODEL_NAMES}
    fold_acc_by_model: dict[str, list[float]] = {m: [] for m in MODEL_NAMES}

    cont_true: list[np.ndarray] = []
    cont_har: list[np.ndarray] = []
    cont_ridge_all: list[np.ndarray] = []
    cont_nov_masks: list[np.ndarray] = []

    ensemble_weights_log: list[list[float]] = []

    for sp in splits:
        tr, va, te = sp["train_idx"], sp["val_idx"], sp["test_idx"]
        # Hard purge assertions
        assert int(tr.max()) + horizon <= int(va.min())
        assert int(va.max()) + horizon <= int(te.min())
        assert int(te.max()) + horizon < n_rows

        scaler = RobustScaler()
        scaler.fit(X_raw[tr])
        X_sc = np.clip(scaler.transform(X_raw), -8.0, 8.0).astype(np.float32)

        # Binary volatility regime threshold fitted strictly on train fold
        fold_median = float(np.median(rv_fwd[tr]))
        y_tr = (rv_fwd[tr] > fold_median).astype(int)
        y_va = (rv_fwd[va] > fold_median).astype(int)
        y_te = (rv_fwd[te] > fold_median).astype(int)

        nov = np.zeros(len(te), dtype=bool)
        nov[::horizon] = True
        nov_masks.append(nov)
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

        # 2. HAR-RV Persistence (causal trailing RV > train median of trailing RV)
        pers_med = float(np.median(pers_series[tr]))
        p_pers_pred = (pers_series[te] > pers_med).astype(int)
        preds_by_model["HAR-RV Persistence"].append(p_pers_pred)
        probs_by_model["HAR-RV Persistence"].append(pers_series[te])
        fold_acc_by_model["HAR-RV Persistence"].append(
            round(100.0 * float(np.mean(p_pers_pred == y_te)), 2)
        )

        # 3. LogisticRegression (L2) — C selected strictly on inner val AUC
        has_both_val = len(np.unique(y_va)) == 2
        best_c = 0.1
        best_c_score = -1.0
        best_lr_va = None
        best_lr_te = None
        for c_cand in (0.02, 0.1, 0.5):
            cand = LogisticRegression(C=c_cand, max_iter=1000, random_state=seed)
            cand.fit(X_sc[tr], y_tr)
            p_va_c = cand.predict_proba(X_sc[va])[:, 1]
            score_c = float(roc_auc_score(y_va, p_va_c)) if has_both_val else -float(np.mean((y_va - p_va_c) ** 2))
            if score_c > best_c_score:
                best_c_score = score_c
                best_c = c_cand
                best_lr_va = p_va_c
                best_lr_te = cand.predict_proba(X_sc[te])[:, 1]
        p_lr_va = best_lr_va
        p_lr_te = best_lr_te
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
        hgb_clf = HistGradientBoostingClassifier(
            max_depth=3,
            learning_rate=0.03,
            max_iter=150,
            min_samples_leaf=30,
            l2_regularization=3.0,
            random_state=seed + sp["fold"],
        )
        hgb_clf.fit(X_sc[tr], y_tr)
        p_hgb_va = hgb_clf.predict_proba(X_sc[va])[:, 1]
        p_hgb_te = hgb_clf.predict_proba(X_sc[te])[:, 1]
        tau_hgb = _calibrate_threshold(y_va, p_hgb_va)
        pred_hgb = (p_hgb_te >= tau_hgb).astype(int)
        preds_by_model["HistGradientBoosting"].append(pred_hgb)
        probs_by_model["HistGradientBoosting"].append(p_hgb_te)
        taus_by_model["HistGradientBoosting"].append(tau_hgb)
        conv_val_by_model["HistGradientBoosting"].append(np.abs(p_hgb_va - tau_hgb))
        fold_acc_by_model["HistGradientBoosting"].append(
            round(100.0 * float(np.mean(pred_hgb == y_te)), 2)
        )

        # 5. LSTM-VolRegime (32->16)
        Xtr_seq = _build_sequences(X_sc, tr, lookback)
        Xva_seq = _build_sequences(X_sc, va, lookback)
        Xte_seq = _build_sequences(X_sc, te, lookback)
        p_lstm_va, p_lstm_te = _fit_lstm_vol(
            Xtr_seq,
            y_tr,
            Xva_seq,
            y_va,
            Xte_seq,
            epochs=epochs,
            batch_size=128,
            lr=3e-3,
            seed=seed + 1000 * horizon + 10 * sp["fold"],
        )
        tau_lstm = _calibrate_threshold(y_va, p_lstm_va)
        pred_lstm = (p_lstm_te >= tau_lstm).astype(int)
        preds_by_model["LSTM-VolRegime (32->16)"].append(pred_lstm)
        probs_by_model["LSTM-VolRegime (32->16)"].append(p_lstm_te)
        taus_by_model["LSTM-VolRegime (32->16)"].append(tau_lstm)
        conv_val_by_model["LSTM-VolRegime (32->16)"].append(np.abs(p_lstm_va - tau_lstm))
        fold_acc_by_model["LSTM-VolRegime (32->16)"].append(
            round(100.0 * float(np.mean(pred_lstm == y_te)), 2)
        )

        # 6. Hybrid Stacked Ensemble (LSTM + LR + HGB) — weights & tau fitted on val
        w0, w1, w2 = _find_best_blend_weights(y_va, [p_lstm_va, p_lr_va, p_hgb_va])
        ensemble_weights_log.append([w0, w1, w2])
        p_ens_va = w0 * p_lstm_va + w1 * p_lr_va + w2 * p_hgb_va
        p_ens_te = w0 * p_lstm_te + w1 * p_lr_te + w2 * p_hgb_te
        tau_ens = _calibrate_threshold(y_va, p_ens_va)
        pred_ens = (p_ens_te >= tau_ens).astype(int)
        preds_by_model["Hybrid Stacked Ensemble (LSTM + LR + HGB)"].append(pred_ens)
        probs_by_model["Hybrid Stacked Ensemble (LSTM + LR + HGB)"].append(p_ens_te)
        taus_by_model["Hybrid Stacked Ensemble (LSTM + LR + HGB)"].append(tau_ens)
        conv_val_by_model["Hybrid Stacked Ensemble (LSTM + LR + HGB)"].append(
            np.abs(p_ens_va - tau_ens)
        )
        fold_acc_by_model["Hybrid Stacked Ensemble (LSTM + LR + HGB)"].append(
            round(100.0 * float(np.mean(pred_ens == y_te)), 2)
        )

        # Continuous log-volatility regression (strictly fit on train_idx)
        y_log_tr = np.log(np.clip(rv_fwd[tr], 1e-6, None))
        y_log_te = np.log(np.clip(rv_fwd[te], 1e-6, None))
        har_reg = Ridge(alpha=5.0).fit(X_sc[tr][:, har_idx], y_log_tr)
        ridge_all = Ridge(alpha=20.0).fit(X_sc[tr], y_log_tr)
        cont_true.append(y_log_te)
        cont_har.append(har_reg.predict(X_sc[te][:, har_idx]))
        cont_ridge_all.append(ridge_all.predict(X_sc[te]))
        cont_nov_masks.append(nov)

    # Aggregate OOS
    y_cat = np.concatenate(y_oos_list)
    nov_cat = np.concatenate(nov_masks)
    pos_rate_oos = float(np.mean(y_cat))
    maj_rate_oos = max(pos_rate_oos, 1.0 - pos_rate_oos)
    nov_pos_rate = float(np.mean(y_cat[nov_cat]))
    nov_maj_rate = max(nov_pos_rate, 1.0 - nov_pos_rate)

    models_out: dict[str, Any] = {}
    for mname in MODEL_NAMES:
        pred_cat = np.concatenate(preds_by_model[mname])
        prob_cat = (
            None if probs_by_model[mname][0] is None else np.concatenate(probs_by_model[mname])
        )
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

        if mname in conv_val_by_model and conv_val_by_model[mname]:
            entry["selective_gating"] = _evaluate_selective_gating(
                y_oos_list=y_oos_list,
                p_oos_list=[p for p in probs_by_model[mname] if p is not None],
                tau_list=taus_by_model[mname],
                conv_val_list=conv_val_by_model[mname],
                coverages=SELECTIVE_COVERAGES,
                base_rate=maj_rate_oos,
            )

        models_out[mname] = entry

    # Continuous log-volatility metrics
    yt = np.concatenate(cont_true)
    ph = np.concatenate(cont_har)
    pr = np.concatenate(cont_ridge_all)
    cnov = np.concatenate(cont_nov_masks)
    cont_metrics = {
        "har_rv_vix_R2_OOS": round(float(r2_score(yt, ph)), 4),
        "har_rv_vix_Spearman_r": round(float(stats.spearmanr(yt, ph).statistic), 4),
        "har_rv_vix_RMSE": round(float(np.sqrt(np.mean((yt - ph) ** 2))), 4),
        "har_rv_vix_NonOverlap_R2_OOS": round(float(r2_score(yt[cnov], ph[cnov])), 4),
        "ridge_all_R2_OOS": round(float(r2_score(yt, pr)), 4),
        "ridge_all_Spearman_r": round(float(stats.spearmanr(yt, pr).statistic), 4),
        "ridge_all_RMSE": round(float(np.sqrt(np.mean((yt - pr) ** 2))), 4),
        "ridge_all_NonOverlap_R2_OOS": round(float(r2_score(yt[cnov], pr[cnov])), 4),
    }

    mean_w = np.mean(np.array(ensemble_weights_log), axis=0)
    elapsed = round(time.time() - t0, 1)

    ens_full = models_out["Hybrid Stacked Ensemble (LSTM + LR + HGB)"]["full_oos"]
    print(
        f"  [{asset:4s} | H={horizon:2d}D] N={len(y_cat):4d} (NonOv={int(np.sum(nov_cat)):3d}) | "
        f"LR={models_out['LogisticRegression (L2)']['full_oos']['Acc_pct']:5.2f}% | "
        f"HGB={models_out['HistGradientBoosting']['full_oos']['Acc_pct']:5.2f}% | "
        f"LSTM={models_out['LSTM-VolRegime (32->16)']['full_oos']['Acc_pct']:5.2f}% | "
        f"Ens={ens_full['Acc_pct']:5.2f}% (Bal={ens_full['BalAcc_pct']:5.2f}%, "
        f"AUC={ens_full['ROC_AUC']}) | HAR R2={cont_metrics['har_rv_vix_R2_OOS']:.3f} "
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
        "mean_ensemble_weights_lstm_lr_hgb": [round(float(x), 3) for x in mean_w],
        "folds": fold_meta,
        "continuous_log_vol": cont_metrics,
        "models": models_out,
        "runtime_sec": elapsed,
    }


def _collect_achieved_70_plus(results_by_asset: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    """
    Collect every configuration strictly hitting:
      Acc_pct >= 70.0 AND BalAcc_pct >= 70.0 AND ROC_AUC >= 0.75
      AND N_OOS >= 200 AND p_vs_50 < 1e-10
    """
    hits: list[dict[str, Any]] = []
    for asset, h_map in results_by_asset.items():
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
                ):
                    hits.append(
                        {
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
                            "p_vs_50": fm["p_vs_50"],
                            "p_vs_base": fm["p_vs_base"],
                            "per_fold_acc_pct": fm["per_fold_acc_pct"],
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
                    ):
                        hits.append(
                            {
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
                                "p_vs_50": sb["p_vs_50"],
                                "p_vs_base": sb["p_vs_base"],
                            }
                        )

    hits.sort(
        key=lambda r: (
            0 if r["asset"] == "AAPL" else (1 if r["asset"] == "SPY" else 2),
            0 if r["coverage_mode"] == "100%_full_oos" else 1,
            -r["BalAcc_pct"],
            -r["Acc_pct"],
        )
    )
    return hits


def main() -> None:
    t_start = time.time()
    torch.set_num_threads(2)

    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Missing dataset: {DATA_PATH}")

    raw_df = pd.read_csv(DATA_PATH, index_col=0, parse_dates=True)
    raw_df.index = pd.to_datetime(raw_df.index).tz_localize(None).normalize()
    raw_df = raw_df.sort_index()
    print(
        f"[Volatility Breakthrough] Loaded {DATA_PATH.name} shape={raw_df.shape} "
        f"({raw_df.index.min().date()} -> {raw_df.index.max().date()})",
        flush=True,
    )

    asset_specs = [
        ("AAPL", "Close", True),
        ("SPY", "SPY_Close", False),
        ("QQQ", "QQQ_Close", False),
    ]

    results_by_asset: dict[str, dict[str, Any]] = {}
    feature_lists: dict[str, list[str]] = {}

    for asset, col, use_ohlc in asset_specs:
        df_feat, feat_cols = build_causal_vol_features(raw_df, target_col=col, use_ohlc=use_ohlc)
        feature_lists[asset] = feat_cols
        print(
            f"\n[Asset: {asset}] target_col={col} | use_ohlc={use_ohlc} | "
            f"rows={len(df_feat)} | features={len(feat_cols)}",
            flush=True,
        )
        asset_out: dict[str, Any] = {}
        for h in HORIZONS:
            asset_out[f"{h}D"] = run_asset_horizon(
                asset=asset,
                df_feat=df_feat,
                feat_cols=feat_cols,
                horizon=h,
                initial_train_val=900,
                test_step=280,
                lookback=20,
                epochs=10,
                seed=42,
            )
        results_by_asset[asset] = asset_out

    achieved = _collect_achieved_70_plus(results_by_asset)
    elapsed = round(time.time() - t_start, 1)

    payload: dict[str, Any] = {
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "runtime_sec": elapsed,
        "dataset": {
            "path": "raw_data/prices/AAPL_ohlcv_extended.csv",
            "rows": int(raw_df.shape[0]),
            "cols": int(raw_df.shape[1]),
            "start_date": str(raw_df.index.min().date()),
            "end_date": str(raw_df.index.max().date()),
        },
        "protocol": {
            "task": "Realized Volatility & Big-Move Risk Regime Classification + Continuous Log-Volatility Regression",
            "horizons_trading_days": HORIZONS,
            "n_folds": 7,
            "initial_train_val": 900,
            "test_step": 280,
            "val_ratio": 0.18,
            "lookback_lstm": 20,
            "epochs_lstm": 10,
            "selective_target_coverages_pct": SELECTIVE_COVERAGES,
            "anti_leakage_guarantees": [
                "All features computed strictly causally (<= t) via build_causal_vol_features(df).",
                "Strict horizon purging enforced via make_purged_walkforward_splits: max(train_idx) + H <= min(val_idx) and max(val_idx) + H <= min(test_idx).",
                "RobustScaler fitted strictly on fold train_idx.",
                "Volatility-regime binary threshold (median forward realized vol) fitted strictly on fold train_idx.",
                "Ensemble blend weights, probability threshold, and selective conviction cutoffs fitted strictly on fold val_idx.",
            ],
            "qualification_criteria": {
                "Acc_pct_min": 70.0,
                "BalAcc_pct_min": 70.0,
                "ROC_AUC_min": 0.75,
                "N_OOS_min": 200,
                "p_vs_50_max": 1e-10,
            },
        },
        "features_by_asset": feature_lists,
        "achieved_70_plus_count": len(achieved),
        "achieved_70_plus": achieved,
        "assets": results_by_asset,
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")

    print("\n" + "=" * 96)
    print(f"VOLATILITY BREAKTHROUGH COMPLETE in {elapsed:.1f}s | Saved: {OUT_JSON}")
    print(f"Configurations hitting Acc>=70%, BalAcc>=70%, ROC-AUC>=0.75, N>=200, p<1e-10: {len(achieved)}")
    print("=" * 96)
    for hit in achieved[:20]:
        print(
            f"  [{hit['asset']:4s} {hit['horizon']:3s}] {hit['model']:42s} | {hit['coverage_mode']:18s} | "
            f"N={hit['N_OOS']:4d} | Acc={hit['Acc_pct']:5.2f}% | Bal={hit['BalAcc_pct']:5.2f}% | "
            f"AUC={hit['ROC_AUC']:.4f} | MCC={hit['MCC']:.4f} | p50={hit['p_vs_50']}"
        )


if __name__ == "__main__":
    main()
