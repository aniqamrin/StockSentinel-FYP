"""
StockSentinel -- 100%-Coverage Supervised Neural Networks for Rule H=10 Regime Persistence
-----------------------------------------------------------------------------------------
Evaluates upgraded, strongly regularized supervised PyTorch neural networks against the
verified baselines (Markov Persistence, Logistic L2, HistGB) on the exact same strictly
causal, horizon-purged expanding walk-forward protocol from `src/breakthrough_70_regime.py`:

  - Regime definition (train-only fitted):
        Risk-On  (1) iff Close > SMA100  AND  RV20 < train_median_RV20
        Risk-Off (0) otherwise
  - Target: y_t = s_{t+H} with H = 10 trading days (100% coverage, ZERO abstention)
  - Splits: 7 expanding chronological folds, INITIAL_TRAIN_VAL=1000, TEST_STEP=235,
            MIN_IDX=260, strict horizon purge (max(train)+H <= min(val), max(val)+H <= min(test))
  - Features: 17 strictly causal features (prefix-invariance verified: max_abs_diff == 0.0)
  - Neural architectures (each 3-seed bagged, with residual linear skip & val early stopping):
      1. RegimeMLP-ResNet       (tabular residual MLP + LayerNorm + linear skip)
      2. RegimeLSTM-Skip        (2-layer causal LSTM over lookback=20 + current-day linear skip)
      3. Regime-TCN-BiGRU-Attn  (multi-scale causal Conv1d + BiGRU + attention + linear skip)
      4. NN-Ensemble            (val-selected blend of the 3 neural networks only)
      5. Hybrid NN+LR           (val-selected blend of NN-Ensemble + Logistic L2)

Also evaluates the same 100%-coverage setup on AAPL Rule H=10 (AAPL-only vs AAPL+SPY
cross-asset features, analogous to using DXY context for XAUUSD).

Designed to run cleanly on Google Colab GPU (or CPU) with zero local CPU load.
"""

from __future__ import annotations

import copy
import json
import math
import os
import random
import time
import warnings
from pathlib import Path
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

torch.set_num_threads(1)
try:
    torch.set_num_interop_threads(1)
except RuntimeError:
    pass
from scipy import stats
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.preprocessing import RobustScaler

warnings.filterwarnings("ignore")

H = 10
N_FOLDS = 7
MIN_IDX = 260
INITIAL_TRAIN_VAL = 1000
TEST_STEP = 235
LOOKBACK = 20
SEEDS = [42, 7, 123]

FEATURES = [
    "ret_1d", "ret_5d", "ret_10d", "ret_20d", "ret_60d",
    "rv_5d", "rv_20d", "rv_60d", "rv_ratio",
    "px_sma50", "px_sma100", "px_sma200", "drawdown_252",
    "vix_log", "vix_z", "vix_chg_5d", "tnx_chg_5d",
]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def build_causal_regime_features(df: pd.DataFrame, close_col: str) -> pd.DataFrame:
    """Strictly causal regime features (every row t depends only on rows <= t)."""
    close = df[close_col].astype(float)
    logc = np.log(close)
    r1 = logc.diff()
    out = pd.DataFrame(index=df.index)
    out["ret_1d"] = r1
    for k in (5, 10, 20, 60):
        out[f"ret_{k}d"] = logc.diff(k)
    for k in (5, 20, 60):
        out[f"rv_{k}d"] = r1.rolling(k, min_periods=k).std() * math.sqrt(252.0)
    out["rv_ratio"] = out["rv_5d"] / out["rv_20d"].replace(0.0, np.nan)
    for k in (50, 100, 200):
        out[f"px_sma{k}"] = close / close.rolling(k, min_periods=k).mean() - 1.0
    out["drawdown_252"] = close / close.rolling(252, min_periods=252).max() - 1.0
    vix = df["VIX_Close"].astype(float)
    out["vix_log"] = np.log(vix)
    v_mean = vix.rolling(252, min_periods=252).mean()
    v_std = vix.rolling(252, min_periods=252).std().replace(0.0, np.nan)
    out["vix_z"] = (vix - v_mean) / v_std
    out["vix_chg_5d"] = np.log(vix).diff(5)
    out["tnx_chg_5d"] = df["TNX_Close"].astype(float).diff(5)
    out = out.replace([np.inf, -np.inf], np.nan)
    return out[FEATURES]


def verify_prefix_invariance(df: pd.DataFrame, close_col: str, cut: int = 800) -> float:
    """Confirm perturbing future rows (> cut) causes zero change to rows <= cut."""
    f1 = build_causal_regime_features(df, close_col).iloc[: cut + 1]
    df2 = df.copy()
    for c in [close_col, "VIX_Close", "TNX_Close"]:
        df2.iloc[cut + 1 :, df2.columns.get_loc(c)] = df2.iloc[cut + 1 :, df2.columns.get_loc(c)] * 1.73 + 5.0
    f2 = build_causal_regime_features(df2, close_col).iloc[: cut + 1]
    diff = (f1 - f2).abs().to_numpy()
    diff = diff[np.isfinite(diff)]
    return float(diff.max()) if diff.size else 0.0


def make_purged_walkforward_splits(
    n_rows: int,
    initial_train_val: int = INITIAL_TRAIN_VAL,
    test_step: int = TEST_STEP,
    horizon: int = H,
    val_ratio: float = 0.18,
    min_idx: int = MIN_IDX,
    max_folds: int | None = N_FOLDS,
) -> list[dict[str, Any]]:
    """Expanding chronological walk-forward splits with strict horizon purging."""
    max_valid_t = n_rows - horizon - 1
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
        splits.append({"fold": fold, "train_idx": train_idx, "val_idx": val_idx, "test_idx": test_idx})
        fold += 1
        cursor += test_step
        if max_folds is not None and len(splits) >= max_folds:
            break
    return splits


def build_sequences(X_2d: np.ndarray, indices: np.ndarray, lookback: int = LOOKBACK) -> np.ndarray:
    """Build strictly causal windows [t-lookback+1 .. t] for each index t."""
    n_feat = X_2d.shape[1]
    out = np.zeros((len(indices), lookback, n_feat), dtype=np.float32)
    for i, t in enumerate(indices):
        start = max(0, t - lookback + 1)
        win = X_2d[start : t + 1]
        out[i, lookback - len(win) :, :] = win
    return out


def _binom_p(k: int, n: int, p0: float) -> float:
    p0 = min(max(float(p0), 1e-6), 1.0 - 1e-6)
    return float(stats.binomtest(int(k), int(n), p0, alternative="greater").pvalue)


def _mcc(y: np.ndarray, p: np.ndarray) -> float:
    tp = float(np.sum((y == 1) & (p == 1)))
    tn = float(np.sum((y == 0) & (p == 0)))
    fp = float(np.sum((y == 0) & (p == 1)))
    fn = float(np.sum((y == 1) & (p == 0)))
    d = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return 0.0 if d == 0 else (tp * tn - fp * fn) / d


def _score(
    y: np.ndarray,
    pred: np.ndarray,
    prob: np.ndarray,
    base_pred: np.ndarray,
    pers_pred: np.ndarray,
    folds: np.ndarray | None = None,
) -> dict[str, Any]:
    n = int(len(y))
    k = int((y == pred).sum())
    acc = k / n
    base_acc = float((y == base_pred).mean())
    pers_acc = float((y == pers_pred).mean())
    out: dict[str, Any] = {
        "N": n,
        "Acc_pct": round(100.0 * acc, 2),
        "BalAcc_pct": round(100.0 * float(balanced_accuracy_score(y, pred)), 2) if len(np.unique(y)) > 1 else None,
        "ROC_AUC": round(float(roc_auc_score(y, prob)), 4) if len(np.unique(y)) > 1 else None,
        "MCC": round(_mcc(y, pred), 4),
        "Base_Acc_pct": round(100.0 * base_acc, 2),
        "Pers_Acc_pct": round(100.0 * pers_acc, 2),
        "Lift_vs_Pers_pp": round(100.0 * (acc - pers_acc), 2),
        "p_vs_50": float(f"{_binom_p(k, n, 0.5):.3e}"),
        "p_vs_base": float(f"{_binom_p(k, n, base_acc):.3e}"),
        "p_vs_pers": float(f"{_binom_p(k, n, pers_acc):.3e}"),
        "Up_Rate_pct": round(100.0 * float(y.mean()), 2),
    }
    if folds is not None:
        out["Per_Fold_Acc_pct"] = [
            round(100.0 * float((y[folds == f] == pred[folds == f]).mean()), 2)
            for f in sorted(set(folds.tolist()))
        ]
    return out


# ===========================================================================
# Supervised PyTorch Neural Network Architectures (with linear skip priors)
# ===========================================================================
class RegimeMLPResNet(nn.Module):
    """Residual tabular MLP with direct linear skip connection."""

    def __init__(self, in_dim: int, hidden: int = 32, dropout: float = 0.35):
        super().__init__()
        self.skip = nn.Linear(in_dim, 1)
        self.in_proj = nn.Linear(in_dim, hidden)
        self.ln1 = nn.LayerNorm(hidden)
        self.fc1 = nn.Linear(hidden, hidden)
        self.ln2 = nn.LayerNorm(hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.drop = nn.Dropout(dropout)
        self.act = nn.SiLU()
        self.head = nn.Linear(hidden, 1)

    def forward(self, x_seq: torch.Tensor, x_tab: torch.Tensor) -> torch.Tensor:
        h = self.drop(self.act(self.ln1(self.in_proj(x_tab))))
        res = self.drop(self.act(self.ln2(self.fc1(h))))
        h = h + self.drop(self.fc2(res))
        return (self.skip(x_tab) + self.head(h)).squeeze(-1)


class RegimeLSTMSkip(nn.Module):
    """2-layer causal LSTM over feature sequence + direct day-t linear skip."""

    def __init__(self, seq_dim: int, tab_dim: int, dropout: float = 0.30):
        super().__init__()
        self.skip = nn.Linear(tab_dim, 1)
        self.lstm = nn.LSTM(
            input_size=seq_dim,
            hidden_size=24,
            num_layers=2,
            batch_first=True,
            dropout=dropout,
        )
        self.ln = nn.LayerNorm(24)
        self.fc = nn.Sequential(
            nn.Linear(24 + tab_dim, 24),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(24, 1),
        )

    def forward(self, x_seq: torch.Tensor, x_tab: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x_seq)
        h = self.ln(out[:, -1, :])
        z = torch.cat([h, x_tab], dim=-1)
        return (self.skip(x_tab) + self.fc(z)).squeeze(-1)


class _CausalConv1d(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, k: int, dilation: int):
        super().__init__()
        self.pad = (k - 1) * dilation
        self.conv = nn.Conv1d(in_ch, out_ch, k, dilation=dilation)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(nn.functional.pad(x, (self.pad, 0)))


class RegimeTCNBiGRUAttn(nn.Module):
    """Multi-scale causal TCN + BiGRU + temporal attention + direct day-t linear skip."""

    def __init__(self, seq_dim: int, tab_dim: int, ch: int = 16, dropout: float = 0.30):
        super().__init__()
        self.skip = nn.Linear(tab_dim, 1)
        self.b1 = _CausalConv1d(seq_dim, ch, k=3, dilation=1)
        self.b2 = _CausalConv1d(seq_dim, ch, k=3, dilation=2)
        self.b3 = _CausalConv1d(seq_dim, ch, k=3, dilation=4)
        self.proj = nn.Linear(ch * 3, 24)
        self.ln1 = nn.LayerNorm(24)
        self.gru = nn.GRU(24, 16, batch_first=True, bidirectional=True)
        self.ln2 = nn.LayerNorm(32)
        self.attn_w = nn.Linear(32, 1)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Sequential(
            nn.Linear(32 + tab_dim, 24),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(24, 1),
        )

    def forward(self, x_seq: torch.Tensor, x_tab: torch.Tensor) -> torch.Tensor:
        xc = x_seq.transpose(1, 2)  # (B, F, L)
        c = torch.cat(
            [
                nn.functional.silu(self.b1(xc)),
                nn.functional.silu(self.b2(xc)),
                nn.functional.silu(self.b3(xc)),
            ],
            dim=1,
        ).transpose(1, 2)
        c = self.drop(self.ln1(self.proj(c)))
        g, _ = self.gru(c)
        g = self.ln2(g)
        alpha = torch.softmax(self.attn_w(g), dim=1)
        ctx = torch.sum(alpha * g, dim=1)
        z = torch.cat([ctx, x_tab], dim=-1)
        return (self.skip(x_tab) + self.head(z)).squeeze(-1)


def _train_one_seed(
    model_cls,
    model_kwargs: dict[str, Any],
    seq_tr: np.ndarray,
    tab_tr: np.ndarray,
    y_tr: np.ndarray,
    seq_va: np.ndarray,
    tab_va: np.ndarray,
    y_va: np.ndarray,
    seq_te: np.ndarray,
    tab_te: np.ndarray,
    seed: int,
    device: torch.device,
    epochs: int = 50,
    batch_size: int = 128,
    lr: float = 2e-3,
    weight_decay: float = 3e-2,
    label_smooth: float = 0.03,
    patience: int = 10,
) -> tuple[np.ndarray, np.ndarray, int]:
    set_seed(seed)
    model = model_cls(**model_kwargs).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)
    crit = nn.BCEWithLogitsLoss()

    t_seq_tr = torch.tensor(seq_tr, dtype=torch.float32, device=device)
    t_tab_tr = torch.tensor(tab_tr, dtype=torch.float32, device=device)
    y_tr_s = y_tr.astype(np.float32) * (1.0 - label_smooth) + 0.5 * label_smooth
    t_y_tr = torch.tensor(y_tr_s, dtype=torch.float32, device=device)

    t_seq_va = torch.tensor(seq_va, dtype=torch.float32, device=device)
    t_tab_va = torch.tensor(tab_va, dtype=torch.float32, device=device)
    t_y_va = torch.tensor(y_va.astype(np.float32), dtype=torch.float32, device=device)
    t_seq_te = torch.tensor(seq_te, dtype=torch.float32, device=device)
    t_tab_te = torch.tensor(tab_te, dtype=torch.float32, device=device)

    best_loss = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    stale = 0
    n_tr = len(y_tr)
    gen = torch.Generator(device="cpu").manual_seed(seed)

    for _ in range(epochs):
        model.train()
        perm = torch.randperm(n_tr, generator=gen).to(device)
        for i in range(0, n_tr, batch_size):
            idx = perm[i : i + batch_size]
            opt.zero_grad()
            logits = model(t_seq_tr[idx], t_tab_tr[idx])
            loss = crit(logits, t_y_tr[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            va_loss = float(crit(model(t_seq_va, t_tab_va), t_y_va).item())
        if va_loss < best_loss - 1e-5:
            best_loss = va_loss
            best_state = copy.deepcopy(model.state_dict())
            stale = 0
        else:
            stale += 1
            if stale >= patience:
                break

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        p_va = torch.sigmoid(model(t_seq_va, t_tab_va)).cpu().numpy()
        p_te = torch.sigmoid(model(t_seq_te, t_tab_te)).cpu().numpy()
    return p_va, p_te, n_params


def _train_bagged_nn(
    model_cls,
    model_kwargs: dict[str, Any],
    seq_tr: np.ndarray,
    tab_tr: np.ndarray,
    y_tr: np.ndarray,
    seq_va: np.ndarray,
    tab_va: np.ndarray,
    y_va: np.ndarray,
    seq_te: np.ndarray,
    tab_te: np.ndarray,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, int]:
    va_list, te_list, n_params = [], [], 0
    for s in SEEDS:
        pv, pt, n_params = _train_one_seed(
            model_cls, model_kwargs, seq_tr, tab_tr, y_tr,
            seq_va, tab_va, y_va, seq_te, tab_te,
            seed=s, device=device,
        )
        va_list.append(pv)
        te_list.append(pt)
    return np.mean(va_list, axis=0), np.mean(te_list, axis=0), n_params


def _best_simplex_blend(y_val: np.ndarray, probs_va: list[np.ndarray], step: float = 0.05) -> np.ndarray:
    """Grid-search simplex weights on validation BCE strictly (no test peeking)."""
    k = len(probs_va)
    P = np.column_stack(probs_va)
    best_w = np.full(k, 1.0 / k)
    best_loss = float("inf")
    rng = np.random.default_rng(42)
    candidates = [best_w]
    for i in range(k):
        e = np.zeros(k)
        e[i] = 1.0
        candidates.append(e)
    candidates.extend(rng.dirichlet(np.ones(k), size=300))
    for w in candidates:
        p = np.clip(P @ w, 1e-6, 1.0 - 1e-6)
        bce = -float(np.mean(y_val * np.log(p) + (1.0 - y_val) * np.log(1.0 - p)))
        if bce < best_loss:
            best_loss = bce
            best_w = w
    return best_w


def run_benchmark(
    label: str,
    F_target: pd.DataFrame,
    F_extra: pd.DataFrame | None = None,
    device: torch.device | None = None,
) -> dict[str, Any]:
    if device is None:
        device = get_device()
    n = len(F_target)
    splits = make_purged_walkforward_splits(n)
    X_raw = F_target.to_numpy() if F_extra is None else np.column_stack([F_target.to_numpy(), F_extra.to_numpy()])
    model_names = [
        "Markov Persistence",
        "Logistic L2",
        "HistGB",
        "RegimeMLP-ResNet (3-seed)",
        "RegimeLSTM-Skip (3-seed)",
        "Regime-TCN-BiGRU-Attn (3-seed)",
        "NN-Ensemble (MLP+LSTM+TCN)",
        "Hybrid NN+LR",
    ]
    store = {m: {"prob": [], "pred": []} for m in model_names}
    y_all, base_all, pers_all, step_all, fold_all = [], [], [], [], []
    param_counts: dict[str, int] = {}

    for sp in splits:
        tr, va, te = sp["train_idx"], sp["val_idx"], sp["test_idx"]
        med_rv20 = float(np.median(F_target["rv_20d"].to_numpy()[tr]))
        s_all = (
            (F_target["px_sma100"].to_numpy() > 0.0)
            & (F_target["rv_20d"].to_numpy() < med_rv20)
        ).astype(int)

        # Markov transition prior (train-only)
        s_tr, ytr = s_all[tr], s_all[tr + H]
        yva, yte = s_all[va + H], s_all[te + H]
        p_on = {s: (float(ytr[s_tr == s].sum()) + 1.0) / (float((s_tr == s).sum()) + 2.0) for s in (0, 1)}
        mk_tr = np.array([p_on[int(s)] for s in s_all[tr]], dtype=np.float32)
        mk_va = np.array([p_on[int(s)] for s in s_all[va]], dtype=np.float32)
        mk_te = np.array([p_on[int(s)] for s in s_all[te]], dtype=np.float32)

        scaler = RobustScaler().fit(X_raw[tr])
        X_scaled_all = np.clip(scaler.transform(X_raw), -6.0, 6.0).astype(np.float32)
        Xtr_s, Xva_s, Xte_s = X_scaled_all[tr], X_scaled_all[va], X_scaled_all[te]

        # Tabular baselines (exact match to breakthrough_70_regime.py)
        lr = LogisticRegression(penalty="l2", C=0.5, max_iter=400, solver="lbfgs")
        lr.fit(Xtr_s, ytr)
        lr_va, lr_te = lr.predict_proba(Xva_s)[:, 1], lr.predict_proba(Xte_s)[:, 1]

        hg = HistGradientBoostingClassifier(
            max_iter=40, max_depth=3, learning_rate=0.08, min_samples_leaf=30,
            l2_regularization=1.0, early_stopping=False, random_state=42,
        )
        hg.fit(Xtr_s, ytr)
        hg_va, hg_te = hg.predict_proba(Xva_s)[:, 1], hg.predict_proba(Xte_s)[:, 1]

        # Augmented tabular input for NN: scaled features + current state s_t + train-only Markov prior
        def _aug(Xs, idx, mk):
            return np.column_stack([Xs, s_all[idx].astype(np.float32), mk]).astype(np.float32)

        tab_tr = _aug(Xtr_s, tr, mk_tr)
        tab_va = _aug(Xva_s, va, mk_va)
        tab_te = _aug(Xte_s, te, mk_te)
        seq_tr = build_sequences(X_scaled_all, tr, LOOKBACK)
        seq_va = build_sequences(X_scaled_all, va, LOOKBACK)
        seq_te = build_sequences(X_scaled_all, te, LOOKBACK)

        mlp_va, mlp_te, p_mlp = _train_bagged_nn(
            RegimeMLPResNet, {"in_dim": tab_tr.shape[1]}, seq_tr, tab_tr, ytr, seq_va, tab_va, yva, seq_te, tab_te, device
        )
        lstm_va, lstm_te, p_lstm = _train_bagged_nn(
            RegimeLSTMSkip, {"seq_dim": seq_tr.shape[2], "tab_dim": tab_tr.shape[1]}, seq_tr, tab_tr, ytr, seq_va, tab_va, yva, seq_te, tab_te, device
        )
        tcn_va, tcn_te, p_tcn = _train_bagged_nn(
            RegimeTCNBiGRUAttn, {"seq_dim": seq_tr.shape[2], "tab_dim": tab_tr.shape[1]}, seq_tr, tab_tr, ytr, seq_va, tab_va, yva, seq_te, tab_te, device
        )
        param_counts = {"RegimeMLP-ResNet": p_mlp, "RegimeLSTM-Skip": p_lstm, "Regime-TCN-BiGRU-Attn": p_tcn}

        # Val-only ensemble blending
        w_nn = _best_simplex_blend(yva, [mlp_va, lstm_va, tcn_va])
        nn_va = w_nn[0] * mlp_va + w_nn[1] * lstm_va + w_nn[2] * tcn_va
        nn_te = w_nn[0] * mlp_te + w_nn[1] * lstm_te + w_nn[2] * tcn_te

        w_hy = _best_simplex_blend(yva, [nn_va, lr_va])
        hy_te = w_hy[0] * nn_te + w_hy[1] * lr_te

        fold_probs = {
            "Markov Persistence": mk_te,
            "Logistic L2": lr_te,
            "HistGB": hg_te,
            "RegimeMLP-ResNet (3-seed)": mlp_te,
            "RegimeLSTM-Skip (3-seed)": lstm_te,
            "Regime-TCN-BiGRU-Attn (3-seed)": tcn_te,
            "NN-Ensemble (MLP+LSTM+TCN)": nn_te,
            "Hybrid NN+LR": hy_te,
        }
        for m, pr in fold_probs.items():
            store[m]["prob"].append(pr)
            store[m]["pred"].append((pr >= 0.5).astype(int))

        majority = int(round(float(ytr.mean())))
        y_all.append(yte)
        base_all.append(np.full(len(te), majority))
        pers_all.append(s_all[te])
        sm = np.zeros(len(te), dtype=bool)
        sm[::H] = True
        step_all.append(sm)
        fold_all.append(np.full(len(te), sp["fold"]))
        import sys
        print(f"[{label}] fold {sp['fold']}/{len(splits)} done", file=sys.stderr, flush=True)

    y = np.concatenate(y_all)
    base = np.concatenate(base_all)
    pers = np.concatenate(pers_all)
    steps = np.concatenate(step_all)
    folds = np.concatenate(fold_all)

    results = {}
    for m in model_names:
        pr = np.concatenate(store[m]["prob"])
        pd_ = np.concatenate(store[m]["pred"])
        results[m] = {
            "oos_100pct_coverage": _score(y, pd_, pr, base, pers, folds),
            "non_overlapping_step_H": _score(y[steps], pd_[steps], pr[steps], base[steps], pers[steps]),
        }

    return {
        "label": label,
        "n_rows": n,
        "n_folds": len(splits),
        "horizon": H,
        "n_features": int(X_raw.shape[1]),
        "device": str(device),
        "nn_param_counts": param_counts,
        "models": results,
    }


def load_data(csv_path: str | Path | None = None) -> pd.DataFrame:
    if csv_path and Path(csv_path).exists():
        return pd.read_csv(csv_path)
    import yfinance as yf

    raw = yf.download(["AAPL", "SPY", "^VIX", "^TNX"], start="2015-05-01", end="2026-12-19", auto_adjust=False, progress=False)
    close = raw["Close"]
    df = pd.DataFrame(
        {
            "Date": close.index.strftime("%Y-%m-%d"),
            "Close": close["AAPL"].values,
            "SPY_Close": close["SPY"].values,
            "VIX_Close": close["^VIX"].values,
            "TNX_Close": close["^TNX"].values,
        }
    ).dropna().reset_index(drop=True)
    return df


def main() -> None:
    t0 = time.time()
    device = get_device()
    csv_path = Path(__file__).resolve().parent.parent / "raw_data" / "prices" / "AAPL_ohlcv_extended.csv"
    df = load_data(csv_path if csv_path.exists() else None)

    spy_diff = verify_prefix_invariance(df, "SPY_Close")
    aapl_diff = verify_prefix_invariance(df, "Close")
    assert spy_diff == 0.0 and aapl_diff == 0.0, f"Leakage detected! spy={spy_diff}, aapl={aapl_diff}"

    F_spy = build_causal_regime_features(df, "SPY_Close")
    F_aapl = build_causal_regime_features(df, "Close")

    out = {
        "device": str(device),
        "prefix_invariance": {"SPY_max_abs_diff": spy_diff, "AAPL_max_abs_diff": aapl_diff},
        "SPY_Rule_H10": run_benchmark("SPY_Rule_H10", F_spy, None, device),
        "AAPL_Rule_H10_Only": run_benchmark("AAPL_Rule_H10_Only", F_aapl, None, device),
        "AAPL_Rule_H10_Plus_SPY": run_benchmark("AAPL_Rule_H10_Plus_SPY", F_aapl, F_spy, device),
        "runtime_sec": round(time.time() - t0, 2),
    }

    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
