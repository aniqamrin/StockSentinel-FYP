"""
StockSentinel — Honest Accuracy Extensions (Options 1, 2, and 3)
--------------------------------------------------------------------
Implements three scientifically valid, strictly leak-free extensions to the
baseline ~51–55% T+1 directional AAPL problem without violating Semi-Strong EMH:

  Option 1 — High-Confidence Selective Prediction (Abstain / HOLD on noisy days)
      1A. Saved FYP holdout models (Hybrid LSTM+FinBERT & Baseline LSTM-Only, N=154)
      1B. Multi-year leak-free expanding walk-forward on Dataset A (6 folds) &
          Dataset B (7 folds), calibrating conviction thresholds strictly on val.

  Option 2 — Multi-Horizon Trend Direction (H in [1, 5, 10, 20, 40] trading days)
      Strict purged & embargoed expanding walk-forward CV on Dataset B (7 folds)
      enforcing max(train_target_idx) <= min(val_idx) and
      max(val_target_idx) <= min(test_idx). Reports BOTH purged full OOS metrics
      and strictly non-overlapping (step=H) subsample metrics.

  Option 3 — Next-Day (3A) & Next-5-Day (3B) Volatility / Big-Move Risk Regime
      Causal HAR-RV + Parkinson + EWMA + VIX features on Dataset B (7 folds),
      binary threshold = fold train median (never full-dataset). Also reports
      continuous log-volatility OOS R^2 and Spearman correlation.

Outputs (under StockSentinel_FYP/results/):
  - advanced_targets_metrics.json
  - advanced_targets_summary.png (300 DPI, 3 panels)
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

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy import stats
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression, Ridge, RidgeClassifier
from sklearn.metrics import (
    balanced_accuracy_score,
    f1_score,
    matthews_corrcoef,
    r2_score,
    roc_auc_score,
)
from sklearn.preprocessing import RobustScaler

from src.features import SENTIMENT_FEATURES
from src.walkforward import (
    CROSS_ASSET_FEATURES,
    ENHANCED_PRICE_FEATURES,
    load_dataset_a,
    load_dataset_b,
)


COVERAGE_TARGETS = [100, 75, 50, 35, 25, 15]
HORIZONS = [1, 5, 10, 20, 40]


# ===========================================================================
# Purged & Embargoed Chronological Split Helper (strictly zero leakage)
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
    Build expanding chronological walk-forward folds with mandatory target purging.

    For target at row `t` looking forward to `t + horizon`:
      - Every `t` in `train_idx` satisfies `t + horizon <= val_idx[0]`
      - Every `t` in `val_idx`   satisfies `t + horizon <= test_idx[0]`
      - Every `t` in `test_idx`  satisfies `t + horizon < n_rows`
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

        # Total available [min_idx .. cursor - 1]
        total_pre = cursor - min_idx
        val_size = max(40, int(round(total_pre * val_ratio)))
        val_end = cursor - horizon  # last val row whose target settles <= cursor
        val_start = val_end - val_size + 1
        train_end = val_start - horizon  # last train row whose target settles <= val_start

        if train_end - min_idx + 1 < 120 or val_end - val_start + 1 < 20:
            cursor += test_step
            continue

        train_idx = np.arange(min_idx, train_end + 1, dtype=int)
        val_idx = np.arange(val_start, val_end + 1, dtype=int)
        test_idx = np.arange(cursor, test_end + 1, dtype=int)

        # Hard zero-leakage assertions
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
# Utility & Metric Helpers
# ===========================================================================
def _build_sequences(X_2d: np.ndarray, indices: np.ndarray, lookback: int) -> np.ndarray:
    """Build strictly causal (N, lookback, F) sequences ending at each index."""
    n = len(indices)
    f = X_2d.shape[1]
    out = np.empty((n, lookback, f), dtype=np.float32)
    for k, idx in enumerate(indices):
        out[k] = X_2d[idx - lookback + 1 : idx + 1]
    return out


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
    p0_clamped = min(max(float(p0), 1e-6), 1.0 - 1e-6)
    return float(stats.binomtest(int(k), int(n), p=p0_clamped, alternative="greater").pvalue)


def _calibrate_threshold(y_val: np.ndarray, p_val: np.ndarray) -> float:
    """Calibrate probability threshold strictly on inner validation rows."""
    best_t = 0.50
    best_score = -1.0
    for t in np.linspace(0.35, 0.70, 36):
        pred = (p_val >= t).astype(int)
        bal = float(balanced_accuracy_score(y_val, pred))
        # Tiny tie-breaker favoring proximity to 0.50
        score = bal - 0.005 * abs(t - 0.50)
        if score > best_score:
            best_score = score
            best_t = float(t)
    return round(best_t, 4)


def _eval_binary_metrics(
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
            "DirAcc_pct": 0.0,
            "Acc_pct": 0.0,
            "BalAcc_pct": 0.0,
            "ROC_AUC": None,
            "MCC": 0.0,
            "F1_Pos": 0.0,
            "Pos_Pred_Share_pct": 0.0,
            "Actual_Pos_Rate_pct": 0.0,
            "Binom_p_vs_50": 1.0,
            "Binom_p_vs_Majority": 1.0,
        }

    correct = int(np.sum(y_true == y_pred))
    acc = 100.0 * correct / n
    actual_pos_rate = float(np.mean(y_true))
    maj_p = majority_rate if majority_rate is not None else max(actual_pos_rate, 1.0 - actual_pos_rate)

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
        "DirAcc_pct": round(acc, 2),
        "Acc_pct": round(acc, 2),
        "BalAcc_pct": round(bal, 2),
        "ROC_AUC": auc,
        "MCC": mcc,
        "F1_Pos": round(f1, 4),
        "Pos_Pred_Share_pct": round(100.0 * float(np.mean(y_pred)), 2),
        "Actual_Pos_Rate_pct": round(100.0 * actual_pos_rate, 2),
        "Binom_p_vs_50": round(_binom_p_greater(correct, n, 0.5), 6),
        "Binom_p_vs_Majority": round(_binom_p_greater(correct, n, maj_p), 6),
    }


def _find_best_blend_weights(
    y_val: np.ndarray,
    probs_val_list: list[np.ndarray],
) -> tuple[float, float, float]:
    """Coarse simplex grid strictly on inner validation to blend [LSTM, LR, HGB]."""
    best_w = (0.34, 0.33, 0.33)
    best_auc = -1.0
    has_both = len(np.unique(y_val)) == 2
    for w0 in (0.2, 0.34, 0.5, 0.6):
        for w1 in (0.2, 0.33, 0.5):
            w2 = round(1.0 - w0 - w1, 2)
            if w2 < 0.0 or w2 > 0.61:
                continue
            blend = w0 * probs_val_list[0] + w1 * probs_val_list[1] + w2 * probs_val_list[2]
            if has_both:
                score = float(roc_auc_score(y_val, blend))
            else:
                score = -float(np.mean((y_val - blend) ** 2))
            if score > best_auc:
                best_auc = score
                best_w = (w0, w1, w2)
    return best_w


# ===========================================================================
# Lightweight CPU-Fast 2-Layer PyTorch LSTM Classifier (32 -> 16)
# ===========================================================================
class _TwoLayerLSTMClassifier(nn.Module):
    def __init__(self, n_features: int, hidden1: int = 32, hidden2: int = 16, dropout: float = 0.30):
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


def _fit_lstm_classifier(
    X_tr_seq: np.ndarray,
    y_tr: np.ndarray,
    X_va_seq: np.ndarray,
    y_va: np.ndarray,
    X_te_seq: np.ndarray,
    epochs: int = 10,
    batch_size: int = 64,
    lr: float = 2e-3,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Train a 2-layer LSTM (32->16, LayerNorm, Dropout=0.30, AdamW) on CPU."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    model = _TwoLayerLSTMClassifier(n_features=X_tr_seq.shape[2], hidden1=32, hidden2=16, dropout=0.30)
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
            bidx = perm[start : start + batch_size]
            optimizer.zero_grad()
            logits = model(Xtr_t[bidx])
            loss = criterion(logits, ytr_t[bidx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        model.eval()
        with torch.no_grad():
            va_logits = model(Xva_t)
            va_loss = float(criterion(va_logits, yva_t).item())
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
# Option 1: High-Confidence Selective Prediction (Coverage-Accuracy Tradeoff)
# ===========================================================================
def _compute_selective_buckets(
    y_true: np.ndarray,
    p_up: np.ndarray,
    conv_val: np.ndarray,
    conv_test: np.ndarray,
    tau_vec: float | np.ndarray,
    base_rate: float,
    oracle_rank: bool = False,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    n_total = len(y_true)
    pred_dir = (p_up >= tau_vec).astype(int)

    for cov_target in COVERAGE_TARGETS:
        if cov_target >= 100:
            mask = np.ones(n_total, dtype=bool)
            cutoff = 0.0
        elif oracle_rank:
            k = max(5, int(round(n_total * (cov_target / 100.0))))
            order = np.argsort(-conv_test)
            mask = np.zeros(n_total, dtype=bool)
            mask[order[:k]] = True
            cutoff = float(np.min(conv_test[mask]))
        else:
            q = 100.0 - float(cov_target)
            cutoff = float(np.percentile(conv_val, q))
            mask = conv_test >= cutoff

        n_traded = int(np.sum(mask))
        realized_cov = 100.0 * n_traded / max(n_total, 1)
        m = _eval_binary_metrics(
            y_true[mask],
            pred_dir[mask],
            y_prob=p_up[mask] if n_traded > 0 else None,
            majority_rate=base_rate,
        )
        rows.append(
            {
                "target_coverage_pct": int(cov_target),
                "realized_coverage_pct": round(realized_cov, 2),
                "N_traded": n_traded,
                "N_total": n_total,
                "conviction_cutoff": round(cutoff, 4),
                "DirAcc_pct": m["DirAcc_pct"],
                "BalAcc_pct": m["BalAcc_pct"],
                "Actual_Up_Rate_pct": m["Actual_Pos_Rate_pct"],
                "ROC_AUC": m["ROC_AUC"],
                "MCC": m["MCC"],
                "Binom_p_vs_50": m["Binom_p_vs_50"],
                "Binom_p_vs_base": m["Binom_p_vs_Majority"],
            }
        )
    return rows


def run_option1_holdout_1a() -> dict[str, Any]:
    """Option 1A: Saved FYP holdout models on AAPL_sequences.npz (N=154)."""
    import tensorflow as tf

    seq_data = np.load(ROOT / "processed_data" / "AAPL_sequences.npz", allow_pickle=True)
    X_val = seq_data["X_val"]
    y_val = seq_data["y_dir_val"].astype(int)
    X_test = seq_data["X_test"]
    y_test = seq_data["y_dir_test"].astype(int)

    metrics_path = ROOT / "results" / "metrics.json"
    saved_metrics = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else {}

    hyb_model = tf.keras.models.load_model(ROOT / "saved_models" / "AAPL_lstm_sentiment.keras")
    base_model = tf.keras.models.load_model(ROOT / "saved_models" / "AAPL_lstm_only.keras")

    out_h_val = hyb_model.predict([X_val[:, :, :12], X_val[:, -1, 12:]], verbose=0)
    out_h_test = hyb_model.predict([X_test[:, :, :12], X_test[:, -1, 12:]], verbose=0)
    p_h_val = out_h_val["dir_out"].ravel().astype(np.float64)
    p_h_test = out_h_test["dir_out"].ravel().astype(np.float64)
    r_h_val = out_h_val["ret_out"].ravel().astype(np.float64)
    r_h_test = out_h_test["ret_out"].ravel().astype(np.float64)

    out_b_val = base_model.predict(X_val[:, :, :12], verbose=0)
    out_b_test = base_model.predict(X_test[:, :, :12], verbose=0)
    p_b_val = out_b_val["dir_out"].ravel().astype(np.float64)
    p_b_test = out_b_test["dir_out"].ravel().astype(np.float64)

    tau_h = float(
        saved_metrics.get("models", {}).get("LSTM+FinBERT (Hybrid)", {}).get("DirHead_Threshold")
        or _calibrate_threshold(y_val, p_h_val)
    )
    tau_b = float(
        saved_metrics.get("models", {}).get("LSTM-Only (Baseline)", {}).get("DirHead_Threshold")
        or _calibrate_threshold(y_val, p_b_val)
    )
    base_rate = float(np.mean(y_test))

    conv_h_dir_val = np.abs(p_h_val - tau_h)
    conv_h_dir_test = np.abs(p_h_test - tau_h)
    conv_h_joint_val = np.abs(p_h_val - 0.5) + 0.25 * np.abs(r_h_val)
    conv_h_joint_test = np.abs(p_h_test - 0.5) + 0.25 * np.abs(r_h_test)
    conv_b_val = np.abs(p_b_val - tau_b)
    conv_b_test = np.abs(p_b_test - tau_b)

    return {
        "N_val": int(len(y_val)),
        "N_test": int(len(y_test)),
        "test_up_base_rate_pct": round(100.0 * base_rate, 2),
        "hybrid_tau_val": round(tau_h, 4),
        "baseline_tau_val": round(tau_b, 4),
        "hybrid_dirhead_calibrated": _compute_selective_buckets(
            y_test, p_h_test, conv_h_dir_val, conv_h_dir_test, tau_h, base_rate, oracle_rank=False
        ),
        "hybrid_joint_calibrated": _compute_selective_buckets(
            y_test, p_h_test, conv_h_joint_val, conv_h_joint_test, tau_h, base_rate, oracle_rank=False
        ),
        "hybrid_dirhead_oracle_rank_descriptive": _compute_selective_buckets(
            y_test, p_h_test, conv_h_dir_val, conv_h_dir_test, tau_h, base_rate, oracle_rank=True
        ),
        "baseline_dirhead_calibrated": _compute_selective_buckets(
            y_test, p_b_test, conv_b_val, conv_b_test, tau_b, base_rate, oracle_rank=False
        ),
    }


def _run_option1_walkforward_dataset(
    dataset_name: str,
    df: pd.DataFrame,
    feat_cols: list[str],
    initial_train_val: int,
    test_step: int,
    lookback: int = 20,
    epochs: int = 10,
    seed: int = 42,
) -> dict[str, Any]:
    close = df["Close"].astype(float).to_numpy()
    X_raw = df[feat_cols].astype(float).to_numpy()
    n_rows = len(df)
    y_all = np.zeros(n_rows, dtype=int)
    y_all[:-1] = (np.log(close[1:] / np.clip(close[:-1], 1e-8, None)) > 0.0).astype(int)

    splits = make_purged_walkforward_splits(
        n_rows=n_rows,
        initial_train_val=initial_train_val,
        test_step=test_step,
        horizon=1,
        val_ratio=0.18,
        min_idx=lookback - 1,
    )

    oos_y: list[np.ndarray] = []
    oos_p_ens: list[np.ndarray] = []
    oos_p_lstm: list[np.ndarray] = []
    oos_tau: list[np.ndarray] = []
    oos_pass: dict[int, list[np.ndarray]] = {c: [] for c in COVERAGE_TARGETS}

    for sp in splits:
        tr, va, te = sp["train_idx"], sp["val_idx"], sp["test_idx"]
        scaler = RobustScaler()
        scaler.fit(X_raw[tr])
        X_sc = np.clip(scaler.transform(X_raw), -8.0, 8.0).astype(np.float32)

        y_tr, y_va, y_te = y_all[tr], y_all[va], y_all[te]

        # Tabular Logistic + HGB
        lr_clf = LogisticRegression(C=0.1, max_iter=500, random_state=seed)
        lr_clf.fit(X_sc[tr], y_tr)
        p_lr_va = lr_clf.predict_proba(X_sc[va])[:, 1]
        p_lr_te = lr_clf.predict_proba(X_sc[te])[:, 1]

        hgb_clf = HistGradientBoostingClassifier(
            max_depth=3, learning_rate=0.04, max_iter=120, min_samples_leaf=30,
            l2_regularization=2.0, random_state=seed,
        )
        hgb_clf.fit(X_sc[tr], y_tr)
        p_hgb_va = hgb_clf.predict_proba(X_sc[va])[:, 1]
        p_hgb_te = hgb_clf.predict_proba(X_sc[te])[:, 1]

        # Lightweight 2-layer LSTM (32->16, lb=20, 10 epochs)
        Xtr_seq = _build_sequences(X_sc, tr, lookback)
        Xva_seq = _build_sequences(X_sc, va, lookback)
        Xte_seq = _build_sequences(X_sc, te, lookback)
        p_lstm_va, p_lstm_te = _fit_lstm_classifier(
            Xtr_seq, y_tr, Xva_seq, y_va, Xte_seq, epochs=epochs, seed=seed + sp["fold"]
        )

        w0, w1, w2 = _find_best_blend_weights(y_va, [p_lstm_va, p_lr_va, p_hgb_va])
        p_ens_va = w0 * p_lstm_va + w1 * p_lr_va + w2 * p_hgb_va
        p_ens_te = w0 * p_lstm_te + w1 * p_lr_te + w2 * p_hgb_te

        tau = _calibrate_threshold(y_va, p_ens_va)
        conv_va = np.abs(p_ens_va - tau)
        conv_te = np.abs(p_ens_te - tau)

        for c in COVERAGE_TARGETS:
            if c >= 100:
                oos_pass[c].append(np.ones(len(te), dtype=bool))
            else:
                cutoff = float(np.percentile(conv_va, 100.0 - float(c)))
                oos_pass[c].append(conv_te >= cutoff)

        oos_y.append(y_te)
        oos_p_ens.append(p_ens_te)
        oos_p_lstm.append(p_lstm_te)
        oos_tau.append(np.full(len(te), tau, dtype=np.float64))

    y_cat = np.concatenate(oos_y)
    p_ens_cat = np.concatenate(oos_p_ens)
    p_lstm_cat = np.concatenate(oos_p_lstm)
    tau_cat = np.concatenate(oos_tau)
    pred_dir = (p_ens_cat >= tau_cat).astype(int)
    base_rate = float(np.mean(y_cat))

    buckets = []
    for c in COVERAGE_TARGETS:
        mask = np.concatenate(oos_pass[c])
        n_trd = int(np.sum(mask))
        m = _eval_binary_metrics(
            y_cat[mask],
            pred_dir[mask],
            y_prob=p_ens_cat[mask] if n_trd > 0 else None,
            majority_rate=base_rate,
        )
        buckets.append(
            {
                "target_coverage_pct": int(c),
                "realized_coverage_pct": round(100.0 * n_trd / len(y_cat), 2),
                "N_traded": n_trd,
                "N_total": int(len(y_cat)),
                "DirAcc_pct": m["DirAcc_pct"],
                "BalAcc_pct": m["BalAcc_pct"],
                "Actual_Up_Rate_pct": m["Actual_Pos_Rate_pct"],
                "ROC_AUC": m["ROC_AUC"],
                "MCC": m["MCC"],
                "Binom_p_vs_50": m["Binom_p_vs_50"],
                "Binom_p_vs_base": m["Binom_p_vs_Majority"],
            }
        )

    return {
        "dataset": dataset_name,
        "n_folds": len(splits),
        "N_OOS": int(len(y_cat)),
        "oos_up_base_rate_pct": round(100.0 * base_rate, 2),
        "full_coverage_lstm_auc": _safe_float(float(roc_auc_score(y_cat, p_lstm_cat)), 4),
        "full_coverage_ens_auc": _safe_float(float(roc_auc_score(y_cat, p_ens_cat)), 4),
        "calibrated_buckets": buckets,
    }


# ===========================================================================
# Option 2: Multi-Horizon Trend Direction (Purged & Embargoed Walk-Forward)
# ===========================================================================
def run_option2_multi_horizon(
    df_b: pd.DataFrame,
    feat_cols: list[str],
    lookback: int = 20,
    epochs: int = 10,
    seed: int = 42,
) -> dict[str, Any]:
    close = df_b["Close"].astype(float).to_numpy()
    X_raw = df_b[feat_cols].astype(float).to_numpy()
    n_rows = len(df_b)

    horizon_results: dict[str, Any] = {}

    for h in HORIZONS:
        t0 = time.time()
        ret_fwd = np.zeros(n_rows, dtype=np.float64)
        ret_fwd[:-h] = np.log(close[h:] / np.clip(close[:-h], 1e-8, None))
        y_all = (ret_fwd > 0.0).astype(int)

        # Causal prior-H momentum baseline
        mom_pred_all = np.zeros(n_rows, dtype=int)
        mom_pred_all[h:] = (np.log(close[h:] / np.clip(close[:-h], 1e-8, None)) > 0.0).astype(int)

        splits = make_purged_walkforward_splits(
            n_rows=n_rows,
            initial_train_val=900,
            test_step=260,
            horizon=h,
            val_ratio=0.18,
            min_idx=max(lookback - 1, h),
            max_folds=7,
        )

        # Empirical horizon drift SNR over supervised valid rows
        valid_rets = ret_fwd[: n_rows - h]
        mu_h = float(np.mean(valid_rets))
        sig_h = float(np.std(valid_rets, ddof=1))
        snr_h = abs(mu_h) / max(sig_h, 1e-12)
        bayes_drift_pct = 100.0 * float(stats.norm.cdf(snr_h))

        model_preds: dict[str, list[np.ndarray]] = {
            k: []
            for k in (
                "Always-Up (Drift)",
                "Prior-H Momentum",
                "LogisticRegression (L2)",
                "RidgeClassifier",
                "HistGradientBoosting",
                "LSTM-Trend (32->16)",
                "Hybrid Ensemble (LSTM+LR+HGB)",
            )
        }
        model_probs: dict[str, list[np.ndarray | None]] = {k: [] for k in model_preds}
        y_oos_list: list[np.ndarray] = []
        non_ov_masks: list[np.ndarray] = []

        for sp in splits:
            tr, va, te = sp["train_idx"], sp["val_idx"], sp["test_idx"]
            scaler = RobustScaler()
            scaler.fit(X_raw[tr])
            X_sc = np.clip(scaler.transform(X_raw), -8.0, 8.0).astype(np.float32)
            y_tr, y_va, y_te = y_all[tr], y_all[va], y_all[te]

            # Track strictly non-overlapping subsample (step = h inside each test fold)
            nov = np.zeros(len(te), dtype=bool)
            nov[::h] = True
            non_ov_masks.append(nov)
            y_oos_list.append(y_te)

            # Naive baselines
            model_preds["Always-Up (Drift)"].append(np.ones(len(te), dtype=int))
            model_probs["Always-Up (Drift)"].append(None)
            model_preds["Prior-H Momentum"].append(mom_pred_all[te])
            model_probs["Prior-H Momentum"].append(None)

            # Logistic Regression L2
            lr_clf = LogisticRegression(C=0.1, max_iter=500, random_state=seed)
            lr_clf.fit(X_sc[tr], y_tr)
            p_lr_va = lr_clf.predict_proba(X_sc[va])[:, 1]
            p_lr_te = lr_clf.predict_proba(X_sc[te])[:, 1]
            tau_lr = _calibrate_threshold(y_va, p_lr_va)
            model_preds["LogisticRegression (L2)"].append((p_lr_te >= tau_lr).astype(int))
            model_probs["LogisticRegression (L2)"].append(p_lr_te)

            # RidgeClassifier
            rc_clf = RidgeClassifier(alpha=10.0)
            rc_clf.fit(X_sc[tr], y_tr)
            s_rc_te = rc_clf.decision_function(X_sc[te])
            model_preds["RidgeClassifier"].append((s_rc_te >= 0.0).astype(int))
            model_probs["RidgeClassifier"].append(s_rc_te)

            # HistGradientBoosting
            hgb_clf = HistGradientBoostingClassifier(
                max_depth=3, learning_rate=0.04, max_iter=120, min_samples_leaf=30,
                l2_regularization=2.0, random_state=seed,
            )
            hgb_clf.fit(X_sc[tr], y_tr)
            p_hgb_va = hgb_clf.predict_proba(X_sc[va])[:, 1]
            p_hgb_te = hgb_clf.predict_proba(X_sc[te])[:, 1]
            tau_hgb = _calibrate_threshold(y_va, p_hgb_va)
            model_preds["HistGradientBoosting"].append((p_hgb_te >= tau_hgb).astype(int))
            model_probs["HistGradientBoosting"].append(p_hgb_te)

            # LSTM-Trend (32->16, lb=20, 10 epochs)
            Xtr_seq = _build_sequences(X_sc, tr, lookback)
            Xva_seq = _build_sequences(X_sc, va, lookback)
            Xte_seq = _build_sequences(X_sc, te, lookback)
            p_lstm_va, p_lstm_te = _fit_lstm_classifier(
                Xtr_seq, y_tr, Xva_seq, y_va, Xte_seq, epochs=epochs, seed=seed + h + sp["fold"]
            )
            tau_lstm = _calibrate_threshold(y_va, p_lstm_va)
            model_preds["LSTM-Trend (32->16)"].append((p_lstm_te >= tau_lstm).astype(int))
            model_probs["LSTM-Trend (32->16)"].append(p_lstm_te)

            # Hybrid Ensemble (weights calibrated strictly on inner val)
            w0, w1, w2 = _find_best_blend_weights(y_va, [p_lstm_va, p_lr_va, p_hgb_va])
            p_ens_va = w0 * p_lstm_va + w1 * p_lr_va + w2 * p_hgb_va
            p_ens_te = w0 * p_lstm_te + w1 * p_lr_te + w2 * p_hgb_te
            tau_ens = _calibrate_threshold(y_va, p_ens_va)
            model_preds["Hybrid Ensemble (LSTM+LR+HGB)"].append((p_ens_te >= tau_ens).astype(int))
            model_probs["Hybrid Ensemble (LSTM+LR+HGB)"].append(p_ens_te)

        y_cat = np.concatenate(y_oos_list)
        nov_cat = np.concatenate(non_ov_masks)
        up_rate_oos = float(np.mean(y_cat))
        up_rate_nov = float(np.mean(y_cat[nov_cat]))

        models_out: dict[str, Any] = {}
        for mname in model_preds:
            pred_cat = np.concatenate(model_preds[mname])
            prob_cat = (
                None if model_probs[mname][0] is None else np.concatenate(model_probs[mname])
            )
            full_m = _eval_binary_metrics(y_cat, pred_cat, prob_cat, majority_rate=up_rate_oos)
            nov_m = _eval_binary_metrics(
                y_cat[nov_cat],
                pred_cat[nov_cat],
                None if prob_cat is None else prob_cat[nov_cat],
                majority_rate=up_rate_nov,
            )
            models_out[mname] = {
                "N_OOS": full_m["N_OOS"],
                "DirAcc_pct": full_m["DirAcc_pct"],
                "BalAcc_pct": full_m["BalAcc_pct"],
                "ROC_AUC": full_m["ROC_AUC"],
                "MCC": full_m["MCC"],
                "Up_Pred_Share_pct": full_m["Pos_Pred_Share_pct"],
                "Binom_p_vs_50": full_m["Binom_p_vs_50"],
                "Binom_p_vs_AlwaysUp": full_m["Binom_p_vs_Majority"],
                "NonOverlap_N": nov_m["N_OOS"],
                "NonOverlap_DirAcc_pct": nov_m["DirAcc_pct"],
                "NonOverlap_BalAcc_pct": nov_m["BalAcc_pct"],
                "NonOverlap_Binom_p_vs_50": nov_m["Binom_p_vs_50"],
                "NonOverlap_Binom_p_vs_AlwaysUp": nov_m["Binom_p_vs_Majority"],
            }

        horizon_results[f"{h}D"] = {
            "horizon_days": h,
            "n_folds": len(splits),
            "N_OOS": int(len(y_cat)),
            "NonOverlap_N": int(np.sum(nov_cat)),
            "OOS_Up_Base_Rate_pct": round(100.0 * up_rate_oos, 2),
            "Empirical_SNR": round(snr_h, 4),
            "Theoretical_Bayes_Drift_pct": round(bayes_drift_pct, 2),
            "models": models_out,
        }
        print(
            f"  [Option 2 | H={h:2d}D] N={len(y_cat):4d} (NonOv={int(np.sum(nov_cat)):3d}) | "
            f"AlwaysUp={models_out['Always-Up (Drift)']['DirAcc_pct']:5.2f}% | "
            f"LSTM={models_out['LSTM-Trend (32->16)']['DirAcc_pct']:5.2f}% | "
            f"Ens={models_out['Hybrid Ensemble (LSTM+LR+HGB)']['DirAcc_pct']:5.2f}% "
            f"(Bal={models_out['Hybrid Ensemble (LSTM+LR+HGB)']['BalAcc_pct']:5.2f}%) "
            f"| {time.time() - t0:.1f}s",
            flush=True,
        )

    return {
        "dataset": "Dataset_B_2016_2026_Extended",
        "horizons": horizon_results,
    }


# ===========================================================================
# Option 3: Next-Day (3A) & Next-5-Day (3B) Volatility / Big-Move Regime
# ===========================================================================
def _add_causal_volatility_features(
    df_b: pd.DataFrame,
    base_feat_cols: list[str],
) -> tuple[pd.DataFrame, list[str]]:
    """Add strictly causal HAR-RV, Parkinson range vol, EWMA vol, and raw VIX."""
    out = df_b.copy()
    close = out["Close"].astype(float)
    high = out["High"].astype(float)
    low = out["Low"].astype(float)
    prev_close = close.shift(1).clip(lower=1e-8)

    lr1 = np.log(close / prev_close)
    abs_r = lr1.abs()
    sq_r = lr1 ** 2
    hl_sq = (np.log(high.clip(lower=1e-8) / low.clip(lower=1e-8))) ** 2
    pk_scale = 1.0 / (4.0 * math.log(2.0))

    out["abs_ret_1d"] = abs_r
    out["rv_3"] = np.sqrt(sq_r.rolling(3).mean()) * math.sqrt(252.0)
    out["rv_5"] = np.sqrt(sq_r.rolling(5).mean()) * math.sqrt(252.0)
    out["rv_10"] = np.sqrt(sq_r.rolling(10).mean()) * math.sqrt(252.0)
    out["rv_20"] = np.sqrt(sq_r.rolling(20).mean()) * math.sqrt(252.0)
    out["parkinson_vol_5"] = np.sqrt((pk_scale * hl_sq).rolling(5).mean()) * math.sqrt(252.0)
    out["parkinson_vol_20"] = np.sqrt((pk_scale * hl_sq).rolling(20).mean()) * math.sqrt(252.0)
    out["vol_ewma_10"] = np.sqrt(sq_r.ewm(span=10, adjust=False).mean()) * math.sqrt(252.0)

    ext_path = ROOT / "raw_data" / "prices" / "AAPL_ohlcv_extended.csv"
    raw_ext = pd.read_csv(ext_path, index_col=0, parse_dates=True)
    raw_ext.index = pd.to_datetime(raw_ext.index).tz_localize(None).normalize()
    if "VIX_Close" in raw_ext.columns:
        out["vix_level_raw"] = raw_ext["VIX_Close"].astype(float).reindex(out.index).ffill()
    else:
        out["vix_level_raw"] = out["vix_level_z20"]

    vol_extra = [
        "abs_ret_1d",
        "rv_3",
        "rv_5",
        "rv_10",
        "rv_20",
        "parkinson_vol_5",
        "parkinson_vol_20",
        "vol_ewma_10",
        "vix_level_raw",
    ]
    all_cols = list(base_feat_cols) + vol_extra
    out = out.replace([np.inf, -np.inf], np.nan).dropna(subset=all_cols).copy()
    return out, all_cols


def _run_vol_regime_task(
    task_name: str,
    df_vol: pd.DataFrame,
    vol_feat_cols: list[str],
    horizon: int,
    target_series: np.ndarray,
    persistence_series: np.ndarray,
    lookback: int = 20,
    epochs: int = 10,
    seed: int = 42,
    compute_continuous_har: bool = False,
) -> dict[str, Any]:
    X_raw = df_vol[vol_feat_cols].astype(float).to_numpy()
    n_rows = len(df_vol)

    splits = make_purged_walkforward_splits(
        n_rows=n_rows,
        initial_train_val=900,
        test_step=260,
        horizon=horizon,
        val_ratio=0.18,
        min_idx=lookback - 1,
        max_folds=7,
    )

    model_preds: dict[str, list[np.ndarray]] = {
        k: []
        for k in (
            "Always-Majority",
            "HAR-RV Persistence",
            "LogisticRegression (L2)",
            "HistGradientBoosting",
            "LSTM-VolRegime (32->16)",
            "Hybrid Ensemble (LSTM+LR+HGB)",
        )
    }
    model_probs: dict[str, list[np.ndarray | None]] = {k: [] for k in model_preds}
    y_oos_list: list[np.ndarray] = []
    nov_masks: list[np.ndarray] = []
    cont_true: list[np.ndarray] = []
    cont_pred_ridge: list[np.ndarray] = []
    cont_pred_har: list[np.ndarray] = []

    har_idx = [vol_feat_cols.index(c) for c in ("rv_5", "rv_10", "rv_20", "parkinson_vol_5", "vix_level_raw")]

    for sp in splits:
        tr, va, te = sp["train_idx"], sp["val_idx"], sp["test_idx"]
        scaler = RobustScaler()
        scaler.fit(X_raw[tr])
        X_sc = np.clip(scaler.transform(X_raw), -8.0, 8.0).astype(np.float32)

        # Strict fold-train median threshold (never full dataset)
        fold_median = float(np.median(target_series[tr]))
        y_tr = (target_series[tr] > fold_median).astype(int)
        y_va = (target_series[va] > fold_median).astype(int)
        y_te = (target_series[te] > fold_median).astype(int)

        y_oos_list.append(y_te)
        nov = np.zeros(len(te), dtype=bool)
        nov[::horizon] = True
        nov_masks.append(nov)

        # Always-Majority (determined strictly from train fold)
        maj_cls = int(round(float(np.mean(y_tr))))
        model_preds["Always-Majority"].append(np.full(len(te), maj_cls, dtype=int))
        model_probs["Always-Majority"].append(None)

        # HAR-RV Persistence (rv_5 > train median of rv_5)
        pers_med = float(np.median(persistence_series[tr]))
        model_preds["HAR-RV Persistence"].append((persistence_series[te] > pers_med).astype(int))
        model_probs["HAR-RV Persistence"].append(persistence_series[te])

        # Logistic Regression L2
        lr_clf = LogisticRegression(C=0.2, max_iter=500, random_state=seed)
        lr_clf.fit(X_sc[tr], y_tr)
        p_lr_va = lr_clf.predict_proba(X_sc[va])[:, 1]
        p_lr_te = lr_clf.predict_proba(X_sc[te])[:, 1]
        tau_lr = _calibrate_threshold(y_va, p_lr_va)
        model_preds["LogisticRegression (L2)"].append((p_lr_te >= tau_lr).astype(int))
        model_probs["LogisticRegression (L2)"].append(p_lr_te)

        # HistGradientBoosting
        hgb_clf = HistGradientBoostingClassifier(
            max_depth=3, learning_rate=0.04, max_iter=140, min_samples_leaf=25,
            l2_regularization=2.0, random_state=seed,
        )
        hgb_clf.fit(X_sc[tr], y_tr)
        p_hgb_va = hgb_clf.predict_proba(X_sc[va])[:, 1]
        p_hgb_te = hgb_clf.predict_proba(X_sc[te])[:, 1]
        tau_hgb = _calibrate_threshold(y_va, p_hgb_va)
        model_preds["HistGradientBoosting"].append((p_hgb_te >= tau_hgb).astype(int))
        model_probs["HistGradientBoosting"].append(p_hgb_te)

        # LSTM-VolRegime (32->16, lb=20, 10 epochs)
        Xtr_seq = _build_sequences(X_sc, tr, lookback)
        Xva_seq = _build_sequences(X_sc, va, lookback)
        Xte_seq = _build_sequences(X_sc, te, lookback)
        p_lstm_va, p_lstm_te = _fit_lstm_classifier(
            Xtr_seq, y_tr, Xva_seq, y_va, Xte_seq, epochs=epochs, seed=seed + 100 * horizon + sp["fold"]
        )
        tau_lstm = _calibrate_threshold(y_va, p_lstm_va)
        model_preds["LSTM-VolRegime (32->16)"].append((p_lstm_te >= tau_lstm).astype(int))
        model_probs["LSTM-VolRegime (32->16)"].append(p_lstm_te)

        # Hybrid Ensemble
        w0, w1, w2 = _find_best_blend_weights(y_va, [p_lstm_va, p_lr_va, p_hgb_va])
        p_ens_va = w0 * p_lstm_va + w1 * p_lr_va + w2 * p_hgb_va
        p_ens_te = w0 * p_lstm_te + w1 * p_lr_te + w2 * p_hgb_te
        tau_ens = _calibrate_threshold(y_va, p_ens_va)
        model_preds["Hybrid Ensemble (LSTM+LR+HGB)"].append((p_ens_te >= tau_ens).astype(int))
        model_probs["Hybrid Ensemble (LSTM+LR+HGB)"].append(p_ens_te)

        if compute_continuous_har:
            y_log_tr = np.log(np.clip(target_series[tr], 1e-6, None))
            y_log_te = np.log(np.clip(target_series[te], 1e-6, None))
            r_all = Ridge(alpha=20.0).fit(X_sc[tr], y_log_tr)
            r_har = Ridge(alpha=5.0).fit(X_sc[tr][:, har_idx], y_log_tr)
            cont_true.append(y_log_te)
            cont_pred_ridge.append(r_all.predict(X_sc[te]))
            cont_pred_har.append(r_har.predict(X_sc[te][:, har_idx]))

    y_cat = np.concatenate(y_oos_list)
    nov_cat = np.concatenate(nov_masks)
    maj_rate = max(float(np.mean(y_cat)), 1.0 - float(np.mean(y_cat)))
    nov_maj_rate = max(float(np.mean(y_cat[nov_cat])), 1.0 - float(np.mean(y_cat[nov_cat])))

    models_out: dict[str, Any] = {}
    for mname in model_preds:
        pred_cat = np.concatenate(model_preds[mname])
        prob_cat = None if model_probs[mname][0] is None else np.concatenate(model_probs[mname])
        fm = _eval_binary_metrics(y_cat, pred_cat, prob_cat, majority_rate=maj_rate)
        entry: dict[str, Any] = {
            "N_OOS": fm["N_OOS"],
            "Acc_pct": fm["Acc_pct"],
            "BalAcc_pct": fm["BalAcc_pct"],
            "ROC_AUC": fm["ROC_AUC"],
            "MCC": fm["MCC"],
            "F1_HighVol": fm["F1_Pos"],
            "HighVol_Pred_Share_pct": fm["Pos_Pred_Share_pct"],
            "Binom_p_vs_50": fm["Binom_p_vs_50"],
            "Binom_p_vs_Majority": fm["Binom_p_vs_Majority"],
        }
        if horizon > 1:
            nm = _eval_binary_metrics(
                y_cat[nov_cat],
                pred_cat[nov_cat],
                None if prob_cat is None else prob_cat[nov_cat],
                majority_rate=nov_maj_rate,
            )
            entry["NonOverlap_N"] = nm["N_OOS"]
            entry["NonOverlap_Acc_pct"] = nm["Acc_pct"]
            entry["NonOverlap_BalAcc_pct"] = nm["BalAcc_pct"]
            entry["NonOverlap_ROC_AUC"] = nm["ROC_AUC"]
            entry["NonOverlap_Binom_p_vs_50"] = nm["Binom_p_vs_50"]
            entry["NonOverlap_Binom_p_vs_Majority"] = nm["Binom_p_vs_Majority"]
        models_out[mname] = entry

    result: dict[str, Any] = {
        "task": task_name,
        "horizon_days": horizon,
        "n_folds": len(splits),
        "N_OOS": int(len(y_cat)),
        "Actual_HighVol_Rate_pct": round(100.0 * float(np.mean(y_cat)), 2),
        "models": models_out,
    }
    if compute_continuous_har and cont_true:
        yt = np.concatenate(cont_true)
        pr_ridge = np.concatenate(cont_pred_ridge)
        pr_har = np.concatenate(cont_pred_har)
        result["continuous_log_vol"] = {
            "ridge_all_R2_OOS": round(float(r2_score(yt, pr_ridge)), 4),
            "ridge_all_Spearman_r": round(float(stats.spearmanr(yt, pr_ridge).statistic), 4),
            "har_rv_R2_OOS": round(float(r2_score(yt, pr_har)), 4),
            "har_rv_Spearman_r": round(float(stats.spearmanr(yt, pr_har).statistic), 4),
        }
    return result


def run_option3_volatility_regime(
    df_b: pd.DataFrame,
    base_feat_cols: list[str],
    lookback: int = 20,
    epochs: int = 10,
    seed: int = 42,
) -> dict[str, Any]:
    df_vol, vol_feat_cols = _add_causal_volatility_features(df_b, base_feat_cols)
    close = df_vol["Close"].astype(float).to_numpy()
    n_rows = len(df_vol)

    # Next-day absolute return |r_{t+1}|
    abs_r_fwd1 = np.zeros(n_rows, dtype=np.float64)
    abs_r_fwd1[:-1] = np.abs(np.log(close[1:] / np.clip(close[:-1], 1e-8, None)))

    # Next-5-day realized annualized volatility
    lr1 = np.zeros(n_rows, dtype=np.float64)
    lr1[1:] = np.log(close[1:] / np.clip(close[:-1], 1e-8, None))
    rv5_fwd = np.zeros(n_rows, dtype=np.float64)
    for t in range(n_rows - 5):
        rv5_fwd[t] = math.sqrt(float(np.mean(lr1[t + 1 : t + 6] ** 2))) * math.sqrt(252.0)

    pers_rv5 = df_vol["rv_5"].astype(float).to_numpy()

    t0 = time.time()
    task_3a = _run_vol_regime_task(
        "Task_3A_NextDay_BigMove_Regime",
        df_vol,
        vol_feat_cols,
        horizon=1,
        target_series=abs_r_fwd1,
        persistence_series=pers_rv5,
        lookback=lookback,
        epochs=epochs,
        seed=seed,
        compute_continuous_har=False,
    )
    print(
        f"  [Option 3A | H=1D Vol] N={task_3a['N_OOS']} | "
        f"LSTM Acc={task_3a['models']['LSTM-VolRegime (32->16)']['Acc_pct']:.2f}% "
        f"AUC={task_3a['models']['LSTM-VolRegime (32->16)']['ROC_AUC']} | "
        f"Ens Acc={task_3a['models']['Hybrid Ensemble (LSTM+LR+HGB)']['Acc_pct']:.2f}% "
        f"AUC={task_3a['models']['Hybrid Ensemble (LSTM+LR+HGB)']['ROC_AUC']} | {time.time() - t0:.1f}s",
        flush=True,
    )

    t1 = time.time()
    task_3b = _run_vol_regime_task(
        "Task_3B_Next5D_Vol_Regime",
        df_vol,
        vol_feat_cols,
        horizon=5,
        target_series=rv5_fwd,
        persistence_series=pers_rv5,
        lookback=lookback,
        epochs=epochs,
        seed=seed,
        compute_continuous_har=True,
    )
    print(
        f"  [Option 3B | H=5D Vol] N={task_3b['N_OOS']} | "
        f"LSTM Acc={task_3b['models']['LSTM-VolRegime (32->16)']['Acc_pct']:.2f}% "
        f"AUC={task_3b['models']['LSTM-VolRegime (32->16)']['ROC_AUC']} | "
        f"Ens Acc={task_3b['models']['Hybrid Ensemble (LSTM+LR+HGB)']['Acc_pct']:.2f}% "
        f"AUC={task_3b['models']['Hybrid Ensemble (LSTM+LR+HGB)']['ROC_AUC']} | "
        f"HAR R2={task_3b['continuous_log_vol']['har_rv_R2_OOS']} | {time.time() - t1:.1f}s",
        flush=True,
    )

    return {
        "dataset": "Dataset_B_2016_2026_Extended",
        "n_vol_features": len(vol_feat_cols),
        "task_3a_next_day_big_move": task_3a,
        "task_3b_next_5d_vol_regime": task_3b,
    }


# ===========================================================================
# 3-Panel 300 DPI Publication Summary Figure
# ===========================================================================
def save_summary_figure(payload: dict[str, Any], out_path: Path) -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.grid": True,
            "grid.alpha": 0.25,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    fig, axes = plt.subplots(1, 3, figsize=(17.0, 5.2))

    # Panel A — Option 1: Selective Coverage vs DirAcc (Calibrated OOS)
    opt1 = payload["option1_selective"]
    b_hold = opt1["option1a_holdout"]["hybrid_dirhead_calibrated"]
    b_wfb = opt1["option1b_walkforward_dataset_b"]["calibrated_buckets"]
    b_wfa = opt1["option1b_walkforward_dataset_a"]["calibrated_buckets"]

    axes[0].plot(
        [r["realized_coverage_pct"] for r in b_hold],
        [r["DirAcc_pct"] for r in b_hold],
        "o-", lw=2.0, color="#f59e0b", label="1A Holdout Hybrid (N=154)"
    )
    axes[0].plot(
        [r["realized_coverage_pct"] for r in b_wfa],
        [r["DirAcc_pct"] for r in b_wfa],
        "s--", lw=1.7, color="#3b82f6", label="1B WF Dataset A (N=522)"
    )
    axes[0].plot(
        [r["realized_coverage_pct"] for r in b_wfb],
        [r["DirAcc_pct"] for r in b_wfb],
        "^-", lw=2.0, color="#10b981", label="1B WF Dataset B (N=1,890)"
    )
    axes[0].axhline(50.0, color="#64748b", ls=":", lw=1.0, label="50% Coin Flip")
    axes[0].axhspan(60.0, 70.0, color="#10b981", alpha=0.08, label="60-70% Band")
    axes[0].invert_xaxis()
    axes[0].set_xlabel("Realized Trade Coverage (% of Days)")
    axes[0].set_ylabel("Directional Accuracy (%)")
    axes[0].set_title("Option 1: Selective T+1 Prediction\n(Val-Calibrated Conviction Gate)", fontweight="bold")
    axes[0].set_ylim(38, 76)
    axes[0].legend(fontsize=7.5, loc="lower left", frameon=True, facecolor="white")

    # Panel B — Option 2: Multi-Horizon Purged DirAcc & BalAcc vs Always-Up Drift
    horiz_data = payload["option2_multi_horizon"]["horizons"]
    h_labels = [f"{h}D" for h in HORIZONS]
    x = np.arange(len(h_labels))
    always_up = [horiz_data[hl]["models"]["Always-Up (Drift)"]["DirAcc_pct"] for hl in h_labels]
    lstm_acc = [horiz_data[hl]["models"]["LSTM-Trend (32->16)"]["DirAcc_pct"] for hl in h_labels]
    ens_acc = [horiz_data[hl]["models"]["Hybrid Ensemble (LSTM+LR+HGB)"]["DirAcc_pct"] for hl in h_labels]
    ens_bal = [horiz_data[hl]["models"]["Hybrid Ensemble (LSTM+LR+HGB)"]["BalAcc_pct"] for hl in h_labels]

    w = 0.25
    axes[1].bar(x - w, always_up, width=w, color="#f59e0b", alpha=0.88, label="Always-Up (Drift Base)")
    axes[1].bar(x, lstm_acc, width=w, color="#3b82f6", alpha=0.90, label="LSTM-Trend (32->16)")
    axes[1].bar(x + w, ens_acc, width=w, color="#10b981", alpha=0.90, label="Hybrid Ensemble DirAcc")
    axes[1].plot(x + w, ens_bal, "ko--", lw=1.4, markersize=5, label="Ensemble Balanced Acc")
    axes[1].axhspan(60.0, 70.0, color="#10b981", alpha=0.08)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(h_labels)
    axes[1].set_xlabel("Forward Horizon (Trading Days, Strictly Purged)")
    axes[1].set_ylabel("Out-of-Sample Accuracy (%)")
    axes[1].set_title("Option 2: Multi-Horizon Trend Direction\n(Dataset B, 7 Purged WF Folds)", fontweight="bold")
    axes[1].set_ylim(42, 76)
    axes[1].legend(fontsize=7.3, loc="upper left", frameon=True, facecolor="white")

    # Panel C — Option 3B: Next-5-Day High/Low Volatility Regime
    t3b = payload["option3_volatility_regime"]["task_3b_next_5d_vol_regime"]["models"]
    m_order = [
        ("Always-Majority", "Majority"),
        ("HAR-RV Persistence", "HAR-RV\nPersist"),
        ("LogisticRegression (L2)", "Logistic\n(L2)"),
        ("HistGradientBoosting", "HistGB"),
        ("LSTM-VolRegime (32->16)", "LSTM\nVolRegime"),
        ("Hybrid Ensemble (LSTM+LR+HGB)", "Hybrid\nEnsemble"),
    ]
    labels_c = [lbl for _, lbl in m_order]
    acc_c = [t3b[k]["Acc_pct"] for k, _ in m_order]
    bal_c = [t3b[k]["BalAcc_pct"] for k, _ in m_order]
    auc_c = [(t3b[k]["ROC_AUC"] or 0.5) * 100.0 for k, _ in m_order]
    xc = np.arange(len(labels_c))
    wc = 0.26

    axes[2].bar(xc - wc, acc_c, width=wc, color="#3b82f6", alpha=0.92, label="Accuracy (%)")
    axes[2].bar(xc, bal_c, width=wc, color="#10b981", alpha=0.92, label="Balanced Acc (%)")
    axes[2].bar(xc + wc, auc_c, width=wc, color="#f59e0b", alpha=0.92, label="ROC-AUC (x100)")
    axes[2].axhline(65.0, color="#ef4444", ls="--", lw=1.2, label="65% Benchmark")
    axes[2].set_xticks(xc)
    axes[2].set_xticklabels(labels_c, fontsize=7.8)
    axes[2].set_ylabel("Score (%)")
    axes[2].set_title(
        f"Option 3B: Next-5D Volatility Regime\n(HAR R2={payload['option3_volatility_regime']['task_3b_next_5d_vol_regime']['continuous_log_vol']['har_rv_R2_OOS']:.3f})",
        fontweight="bold",
    )
    axes[2].set_ylim(42, 88)
    axes[2].legend(fontsize=7.3, loc="upper left", frameon=True, facecolor="white")

    fig.suptitle(
        "StockSentinel — Honest Leak-Free Accuracy Extensions (Options 1, 2 & 3 on AAPL)",
        fontsize=12.5,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


# ===========================================================================
# Main Entrypoint
# ===========================================================================
def main() -> None:
    t_start = time.time()
    results_dir = ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    print("[Advanced Targets] Loading Dataset A (FinBERT 2016-2020) and Dataset B (Extended 2015-2026)...", flush=True)
    df_a, enh_a = load_dataset_a()
    df_b, enh_b = load_dataset_b()
    feat_a = list(enh_a) + list(SENTIMENT_FEATURES)
    feat_b = list(enh_b)

    print("[Option 1A] Selective prediction on saved FYP holdout (N=154)...", flush=True)
    opt1a = run_option1_holdout_1a()

    print("[Option 1B] Selective prediction walk-forward on Dataset A (6 folds) & Dataset B (7 folds)...", flush=True)
    opt1b_a = _run_option1_walkforward_dataset(
        "Dataset_A_2016_2020_FinBERT", df_a, feat_a, initial_train_val=500, test_step=87, epochs=10, seed=42
    )
    opt1b_b = _run_option1_walkforward_dataset(
        "Dataset_B_2016_2026_Extended", df_b, feat_b, initial_train_val=900, test_step=260, epochs=10, seed=42
    )

    print("[Option 2] Multi-horizon purged walk-forward trend direction (1D, 5D, 10D, 20D, 40D)...", flush=True)
    opt2 = run_option2_multi_horizon(df_b, feat_b, lookback=20, epochs=10, seed=42)

    print("[Option 3] Volatility / big-move risk regime (H=1D & H=5D, strictly causal HAR-RV + LSTM)...", flush=True)
    opt3 = run_option3_volatility_regime(df_b, feat_b, lookback=20, epochs=10, seed=42)

    elapsed = round(time.time() - t_start, 1)
    payload: dict[str, Any] = {
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "runtime_sec": elapsed,
        "methodology_note": (
            "All three extensions enforce strict chronological splits, inner-validation-only threshold "
            "and ensemble-weight calibration, per-fold RobustScaler fitting, and explicit horizon purging "
            "(max(train_target_idx) <= min(val_idx) and max(val_target_idx) <= min(test_idx))."
        ),
        "option1_selective": {
            "option1a_holdout": opt1a,
            "option1b_walkforward_dataset_a": opt1b_a,
            "option1b_walkforward_dataset_b": opt1b_b,
        },
        "option2_multi_horizon": opt2,
        "option3_volatility_regime": opt3,
    }

    json_path = results_dir / "advanced_targets_metrics.json"
    json_path.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")

    fig_path = results_dir / "advanced_targets_summary.png"
    save_summary_figure(payload, fig_path)

    print("\n" + "=" * 96)
    print(f"ADVANCED TARGETS COMPLETE in {elapsed:.1f}s")
    print("=" * 96)
    print("OPTION 1A (Holdout N=154, Hybrid DirHead val-calibrated):")
    for r in opt1a["hybrid_dirhead_calibrated"]:
        print(
            f"  Cov={r['target_coverage_pct']:3d}% (real {r['realized_coverage_pct']:5.1f}%, N={r['N_traded']:3d}) | "
            f"DirAcc={r['DirAcc_pct']:5.2f}% | BalAcc={r['BalAcc_pct']:5.2f}% | p_vs_50={r['Binom_p_vs_50']:.4f}"
        )
    print("OPTION 1B (Walk-Forward Dataset B N=1,820+, Ensemble val-calibrated):")
    for r in opt1b_b["calibrated_buckets"]:
        print(
            f"  Cov={r['target_coverage_pct']:3d}% (real {r['realized_coverage_pct']:5.1f}%, N={r['N_traded']:4d}) | "
            f"DirAcc={r['DirAcc_pct']:5.2f}% | BalAcc={r['BalAcc_pct']:5.2f}% | p_vs_50={r['Binom_p_vs_50']:.4f}"
        )
    print("OPTION 2 (Multi-Horizon Purged Trend Direction, Dataset B):")
    for hl in [f"{h}D" for h in HORIZONS]:
        hd = opt2["horizons"][hl]
        ens = hd["models"]["Hybrid Ensemble (LSTM+LR+HGB)"]
        au = hd["models"]["Always-Up (Drift)"]
        lst = hd["models"]["LSTM-Trend (32->16)"]
        print(
            f"  {hl:3s} | SNR={hd['Empirical_SNR']:.3f} | AlwaysUp={au['DirAcc_pct']:5.2f}% | "
            f"LSTM={lst['DirAcc_pct']:5.2f}% (Bal {lst['BalAcc_pct']:5.2f}%) | "
            f"Ens={ens['DirAcc_pct']:5.2f}% (Bal {ens['BalAcc_pct']:5.2f}%, NonOv={ens['NonOverlap_DirAcc_pct']:5.2f}%)"
        )
    print("OPTION 3B (Next-5D Volatility Regime, Dataset B):")
    for mname, m in opt3["task_3b_next_5d_vol_regime"]["models"].items():
        print(
            f"  {mname:30s} | Acc={m['Acc_pct']:5.2f}% | Bal={m['BalAcc_pct']:5.2f}% | "
            f"AUC={str(m['ROC_AUC']):6s} | NonOv={m.get('NonOverlap_Acc_pct', 'n/a')}"
        )
    print(f"Saved: {json_path}")
    print(f"Saved: {fig_path}")


if __name__ == "__main__":
    main()
