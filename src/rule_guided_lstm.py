"""
StockSentinel — Neuro-Symbolic Volatility-Envelope, Microstructure PA & MTF Rule-Guided LSTM
----------------------------------------------------------------------------------------------
Replaces purely plug-and-play Keras inference with a custom differentiable
`AlgorithmicGuidanceLayer(tf.keras.layers.Layer)` wired directly inside the
Dual-Head Functional API graph:

    g_raw        = max_gate * sigmoid(W_g * [h_context, rule_features] + b_g)
    g            = g_raw * has_pattern_mask         # exact 0 when no pattern fires!
    rule_score   = rule_features @ w_rule           # learnable per-pattern weights
    guided_logit = (1 - g) * neural_logit + g * rule_score
    guided_ret   = neural_ret + ret_scale * g * tanh(rule_score)
    guided_prob  = sigmoid(guided_logit)

When `has_pattern_mask == 0`, `g == 0` identically, guaranteeing exact mathematical
fallback to the baseline LSTM output.

Runs:
  - Option A1 (Holdout N=154 + FinBERT): Real Keras `AlgorithmicGuidanceLayer`,
    saved & reloaded at `saved_models/AAPL_rule_guided_lstm.keras`.
  - Option A2 (Dataset A 2016-2020 + FinBERT, 6 folds): Daily T+1 walk-forward ablation
    including Engulfing + causal Support/Resistance/SBR/RBS/Trendlines.
  - Option A3 (Dataset B 2015-2026 + Cross-Asset, 7 folds): Daily T+1 walk-forward ablation.
  - Option B1 (Intraday 4H -> 1H MTF, 6 folds on 730d regular-session 1H bars):
    Causal rolling 4-bar H4 engulfing + 1H candlestick & SR/SBR/RBS/Trendline context,
    strictly separating pure same-day next-1H transitions from overnight gaps.
  - Option B2 (Intraday 4H -> Next H4 Follow-Through, H=4 1H bars, strict horizon=4 purging):
    Tests whether H4 Engulfing & SR/SBR/RBS/Trendline signals predict the next 4-bar H4
    candle direction (`Close[t+4] > Close[t]`), reporting BOTH purged OOS and strictly
    non-overlapping `step=4` follow-through metrics.

Outputs:
  - saved_models/AAPL_rule_guided_lstm.keras
  - results/candlestick_guided_metrics.json
  - results/candlestick_guided_summary.png (300 DPI, 3 panels)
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
import tensorflow as tf
import torch
import torch.nn as nn
from scipy import stats
from sklearn.metrics import balanced_accuracy_score, f1_score, matthews_corrcoef, roc_auc_score
from sklearn.preprocessing import RobustScaler

from src.advanced_targets import make_purged_walkforward_splits
from src.candlestick_rules import (
    DAILY_RULE_FEATURES,
    DEFAULT_1H_CACHE_PATH,
    MTF_RULE_FEATURES,
    compute_candlestick_features,
    compute_intraday_mtf_features,
    fetch_intraday_1h_ohlcv,
)
from src.features import STATIONARY_PRICE_FEATURES, SENTIMENT_FEATURES
from src.walkforward import load_dataset_a, load_dataset_b


# ===========================================================================
# 1. Custom Differentiable Keras Layer (Serializable in .keras format)
# ===========================================================================
@tf.keras.utils.register_keras_serializable(package="StockSentinel")
class AlgorithmicGuidanceLayer(tf.keras.layers.Layer):
    """
    Custom differentiable neuro-symbolic gating layer fusing algorithmic candlestick
    rules directly inside a Dual-Head LSTM network with exact zero-signal fallback.
    """

    def __init__(
        self,
        max_gate: float = 0.50,
        ret_scale: float = 0.35,
        init_rule_weights: list[float] | None = None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.max_gate = float(max_gate)
        self.ret_scale = float(ret_scale)
        self.init_rule_weights = list(init_rule_weights) if init_rule_weights is not None else None

    def build(self, input_shape):
        # input_shape = [neural_logit, neural_ret, h_context, rule_features, has_pattern_mask]
        h_dim = int(input_shape[2][-1])
        r_dim = int(input_shape[3][-1])
        gate_in_dim = h_dim + r_dim

        if self.init_rule_weights is not None and len(self.init_rule_weights) == r_dim:
            prior = np.array(self.init_rule_weights, dtype=np.float32).reshape(r_dim, 1)
        else:
            prior = np.full((r_dim, 1), 0.15, dtype=np.float32)

        def _prior_init(shape, dtype=None):
            return tf.cast(tf.constant(prior), dtype or tf.float32)

        self.rule_weights = self.add_weight(
            name="rule_weights",
            shape=(r_dim, 1),
            initializer=_prior_init,
            regularizer=tf.keras.regularizers.l2(1e-2),
            trainable=True,
        )
        self.gate_kernel = self.add_weight(
            name="gate_kernel",
            shape=(gate_in_dim, 1),
            initializer=tf.keras.initializers.GlorotUniform(seed=42),
            regularizer=tf.keras.regularizers.l2(1e-2),
            trainable=True,
        )
        self.gate_bias = self.add_weight(
            name="gate_bias",
            shape=(1,),
            initializer=tf.keras.initializers.Constant(-0.4),
            trainable=True,
        )
        super().build(input_shape)

    def call(self, inputs):
        neural_logit, neural_ret, h_context, rule_features, has_pattern_mask = inputs
        gate_ctx = tf.concat([h_context, rule_features], axis=-1)
        g_raw = self.max_gate * tf.sigmoid(tf.matmul(gate_ctx, self.gate_kernel) + self.gate_bias)
        # Hard mathematical zero-fallback when no candlestick pattern fires
        g = g_raw * tf.cast(has_pattern_mask, g_raw.dtype)
        rule_score = tf.matmul(rule_features, self.rule_weights)
        guided_logit = (1.0 - g) * neural_logit + g * rule_score
        guided_ret = neural_ret + self.ret_scale * g * tf.tanh(rule_score)
        guided_prob = tf.sigmoid(guided_logit)
        return guided_ret, guided_prob, g, rule_score

    def get_config(self):
        cfg = super().get_config()
        cfg.update(
            {
                "max_gate": self.max_gate,
                "ret_scale": self.ret_scale,
                "init_rule_weights": self.init_rule_weights,
            }
        )
        return cfg


def build_rule_guided_dual_head_lstm(
    seq_shape: tuple[int, int],
    rule_dim: int,
    sent_dim: int | None = 8,
    max_gate: float = 0.50,
    ret_scale: float = 0.35,
    init_rule_weights: list[float] | None = None,
    seed: int = 42,
    lr: float = 1e-3,
) -> tf.keras.Model:
    """Build custom Keras Functional Dual-Head LSTM with internal AlgorithmicGuidanceLayer."""
    tf.keras.utils.set_random_seed(seed)
    reg = tf.keras.regularizers.l2(1e-3)

    seq_in = tf.keras.layers.Input(shape=seq_shape, name="price_sequence")
    rule_in = tf.keras.layers.Input(shape=(rule_dim,), name="rule_features")
    mask_in = tf.keras.layers.Input(shape=(1,), name="has_pattern_mask")

    x = tf.keras.layers.LSTM(64, return_sequences=True, kernel_regularizer=reg, name="lstm_1")(seq_in)
    x = tf.keras.layers.LayerNormalization(name="ln_1")(x)
    x = tf.keras.layers.Dropout(0.30, name="drop_1")(x)
    x = tf.keras.layers.LSTM(32, kernel_regularizer=reg, name="lstm_2")(x)
    x = tf.keras.layers.LayerNormalization(name="ln_2")(x)
    x = tf.keras.layers.Dropout(0.30, name="drop_2")(x)

    model_inputs = [seq_in]
    if sent_dim is not None and sent_dim > 0:
        sent_in = tf.keras.layers.Input(shape=(sent_dim,), name="sentiment_snapshot")
        s = tf.keras.layers.Dense(12, activation="tanh", kernel_regularizer=tf.keras.regularizers.l2(1e-2), name="sent_d1")(sent_in)
        s = tf.keras.layers.Dropout(0.30, name="sent_drop")(s)
        s = tf.keras.layers.Dense(8, activation="tanh", kernel_regularizer=tf.keras.regularizers.l2(1e-2), name="sent_d2")(s)
        fused = tf.keras.layers.Concatenate(name="fusion")([x, s])
        model_inputs.append(sent_in)
    else:
        fused = x
    model_inputs.extend([rule_in, mask_in])

    h = tf.keras.layers.Dense(24, activation="relu", kernel_regularizer=reg, name="shared_dense")(fused)
    neural_ret = tf.keras.layers.Dense(1, activation="linear", name="neural_ret")(h)
    neural_logit = tf.keras.layers.Dense(1, activation="linear", name="neural_logit")(h)

    guided_ret, guided_prob, gate_g, rule_score = AlgorithmicGuidanceLayer(
        max_gate=max_gate,
        ret_scale=ret_scale,
        init_rule_weights=init_rule_weights,
        name="algorithmic_guidance",
    )([neural_logit, neural_ret, h, rule_in, mask_in])

    ret_out = tf.keras.layers.Identity(name="ret_out")(guided_ret)
    dir_out = tf.keras.layers.Identity(name="dir_out")(guided_prob)
    gate_out = tf.keras.layers.Identity(name="gate_g")(gate_g)
    rscore_out = tf.keras.layers.Identity(name="rule_score")(rule_score)

    model = tf.keras.Model(
        inputs=model_inputs,
        outputs={
            "ret_out": ret_out,
            "dir_out": dir_out,
            "gate_g": gate_out,
            "rule_score": rscore_out,
        },
        name="StockSentinel_RuleGuided_LSTM",
    )
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=lr),
        loss={
            "ret_out": tf.keras.losses.Huber(delta=2.0),
            "dir_out": tf.keras.losses.BinaryCrossentropy(),
            "gate_g": "mse",
            "rule_score": "mse",
        },
        loss_weights={"ret_out": 1.0, "dir_out": 1.0, "gate_g": 0.0, "rule_score": 0.0},
    )
    return model


# ===========================================================================
# 2. Helper Metrics & Sequence Builders
# ===========================================================================
def _safe_float(v: float | None, ndigits: int = 4) -> float | None:
    if v is None:
        return None
    fv = float(v)
    return round(fv, ndigits) if math.isfinite(fv) else None


def _binom_p_greater(k: int, n: int, p0: float = 0.5) -> float:
    if n <= 0:
        return 1.0
    p0_c = min(max(float(p0), 1e-6), 1.0 - 1e-6)
    return round(float(stats.binomtest(int(k), int(n), p=p0_c, alternative="greater").pvalue), 6)


def _eval_subset(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    mask: np.ndarray | None = None,
    y_prob: np.ndarray | None = None,
    base_rate: float | None = None,
) -> dict[str, Any]:
    if mask is not None:
        y_t = np.asarray(y_true[mask], dtype=int)
        y_p = np.asarray(y_pred[mask], dtype=int)
        pr = None if y_prob is None else np.asarray(y_prob[mask], dtype=np.float64)
        n_total = int(len(y_true))
    else:
        y_t = np.asarray(y_true, dtype=int)
        y_p = np.asarray(y_pred, dtype=int)
        pr = None if y_prob is None else np.asarray(y_prob, dtype=np.float64)
        n_total = int(len(y_t))

    n = int(len(y_t))
    if n == 0:
        return {
            "N": 0,
            "Coverage_pct": 0.0,
            "DirAcc_pct": None,
            "BalAcc_pct": None,
            "ROC_AUC": None,
            "MCC": None,
            "F1_Up": None,
            "Up_Rate_pct": None,
            "Binom_p_vs_50": 1.0,
            "Binom_p_vs_base": 1.0,
        }

    correct = int(np.sum(y_t == y_p))
    acc = 100.0 * correct / n
    up_r = float(np.mean(y_t))
    br = float(base_rate) if base_rate is not None else max(up_r, 1.0 - up_r)
    if len(np.unique(y_t)) == 2:
        bal = 100.0 * float(balanced_accuracy_score(y_t, y_p))
        auc = _safe_float(float(roc_auc_score(y_t, pr)), 4) if pr is not None else None
        mcc = _safe_float(float(matthews_corrcoef(y_t, y_p)), 4)
    else:
        bal = 50.0
        auc = None
        mcc = 0.0
    return {
        "N": n,
        "Coverage_pct": round(100.0 * n / max(n_total, 1), 2),
        "DirAcc_pct": round(acc, 2),
        "BalAcc_pct": round(bal, 2),
        "ROC_AUC": auc,
        "MCC": mcc,
        "F1_Up": round(float(f1_score(y_t, y_p, zero_division=0)), 4),
        "Up_Rate_pct": round(100.0 * up_r, 2),
        "Binom_p_vs_50": _binom_p_greater(correct, n, 0.5),
        "Binom_p_vs_base": _binom_p_greater(correct, n, br),
    }


def _calibrate_threshold(y_val: np.ndarray, p_val: np.ndarray) -> float:
    best_t, best_s = 0.50, -1.0
    for t in np.linspace(0.35, 0.70, 36):
        pred = (p_val >= t).astype(int)
        bal = float(balanced_accuracy_score(y_val, pred))
        s = bal - 0.005 * abs(t - 0.50)
        if s > best_s:
            best_s = s
            best_t = float(t)
    return round(best_t, 4)


def _build_sequences(X_2d: np.ndarray, indices: np.ndarray, lookback: int) -> np.ndarray:
    out = np.empty((len(indices), lookback, X_2d.shape[1]), dtype=np.float32)
    for k, idx in enumerate(indices):
        out[k] = X_2d[idx - lookback + 1 : idx + 1]
    return out


# ===========================================================================
# 3. CPU-Matched PyTorch Twin of AlgorithmicGuidanceLayer (Walk-Forward)
# ===========================================================================
class _TorchRuleGuidedLSTM(nn.Module):
    def __init__(
        self,
        n_features: int,
        rule_dim: int,
        use_guidance: bool = True,
        max_gate: float = 0.50,
        init_rule_weights: list[float] | None = None,
        hidden1: int = 32,
        hidden2: int = 16,
        dropout: float = 0.30,
    ):
        super().__init__()
        self.use_guidance = use_guidance
        self.max_gate = float(max_gate)
        self.lstm1 = nn.LSTM(n_features, hidden1, batch_first=True)
        self.ln1 = nn.LayerNorm(hidden1)
        self.drop1 = nn.Dropout(dropout)
        self.lstm2 = nn.LSTM(hidden1, hidden2, batch_first=True)
        self.ln2 = nn.LayerNorm(hidden2)
        self.drop2 = nn.Dropout(dropout)
        self.head = nn.Linear(hidden2, 1)

        if use_guidance:
            if init_rule_weights is not None and len(init_rule_weights) == rule_dim:
                prior = torch.tensor(init_rule_weights, dtype=torch.float32).view(rule_dim, 1)
            else:
                prior = torch.full((rule_dim, 1), 0.15, dtype=torch.float32)
            self.rule_weights = nn.Parameter(prior)
            self.gate_proj = nn.Linear(hidden2 + rule_dim, 1)
            nn.init.constant_(self.gate_proj.bias, -0.4)

    def forward(
        self,
        x_seq: torch.Tensor,
        rule_feats: torch.Tensor | None = None,
        has_pattern: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h, _ = self.lstm1(x_seq)
        h = self.drop1(self.ln1(h))
        h, _ = self.lstm2(h)
        h_last = self.drop2(self.ln2(h[:, -1, :]))
        neural_logit = self.head(h_last)

        if not self.use_guidance or rule_feats is None or has_pattern is None:
            zeros = torch.zeros_like(neural_logit)
            return neural_logit.squeeze(-1), zeros.squeeze(-1), zeros.squeeze(-1)

        g_raw = self.max_gate * torch.sigmoid(self.gate_proj(torch.cat([h_last, rule_feats], dim=-1)))
        g = g_raw * has_pattern
        rule_score = torch.matmul(rule_feats, self.rule_weights)
        guided_logit = (1.0 - g) * neural_logit + g * rule_score
        return guided_logit.squeeze(-1), g.squeeze(-1), rule_score.squeeze(-1)


def _fit_torch_model(
    X_tr: np.ndarray,
    R_tr: np.ndarray,
    M_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    R_va: np.ndarray,
    M_va: np.ndarray,
    y_va: np.ndarray,
    X_te: np.ndarray,
    R_te: np.ndarray,
    M_te: np.ndarray,
    use_guidance: bool,
    init_rule_weights: list[float] | None,
    epochs: int = 12,
    batch_size: int = 128,
    lr: float = 2e-3,
    seed: int = 42,
) -> dict[str, Any]:
    torch.manual_seed(seed)
    np.random.seed(seed)

    model = _TorchRuleGuidedLSTM(
        n_features=X_tr.shape[2],
        rule_dim=R_tr.shape[1],
        use_guidance=use_guidance,
        init_rule_weights=init_rule_weights,
    )
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    crit = nn.BCEWithLogitsLoss()

    Xtr_t = torch.tensor(X_tr, dtype=torch.float32)
    Rtr_t = torch.tensor(R_tr, dtype=torch.float32)
    Mtr_t = torch.tensor(M_tr.reshape(-1, 1), dtype=torch.float32)
    ytr_t = torch.tensor(y_tr, dtype=torch.float32)

    Xva_t = torch.tensor(X_va, dtype=torch.float32)
    Rva_t = torch.tensor(R_va, dtype=torch.float32)
    Mva_t = torch.tensor(M_va.reshape(-1, 1), dtype=torch.float32)
    yva_t = torch.tensor(y_va, dtype=torch.float32)

    Xte_t = torch.tensor(X_te, dtype=torch.float32)
    Rte_t = torch.tensor(R_te, dtype=torch.float32)
    Mte_t = torch.tensor(M_te.reshape(-1, 1), dtype=torch.float32)

    n_tr = Xtr_t.shape[0]
    best_loss = float("inf")
    best_state = copy.deepcopy(model.state_dict())

    for _ in range(epochs):
        model.train()
        perm = torch.randperm(n_tr)
        for s in range(0, n_tr, batch_size):
            idx = perm[s : s + batch_size]
            opt.zero_grad()
            logits, _, _ = model(Xtr_t[idx], Rtr_t[idx], Mtr_t[idx])
            loss = crit(logits, ytr_t[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        model.eval()
        with torch.no_grad():
            va_logits, _, _ = model(Xva_t, Rva_t, Mva_t)
            va_loss = float(crit(va_logits, yva_t).item())
        if va_loss < best_loss:
            best_loss = va_loss
            best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        va_l, _, _ = model(Xva_t, Rva_t, Mva_t)
        te_l, te_g, te_rs = model(Xte_t, Rte_t, Mte_t)
        p_va = torch.sigmoid(va_l).cpu().numpy().astype(np.float64)
        p_te = torch.sigmoid(te_l).cpu().numpy().astype(np.float64)
        g_te = te_g.cpu().numpy().astype(np.float64)
        rs_te = te_rs.cpu().numpy().astype(np.float64)

    learned_w = (
        model.rule_weights.detach().cpu().numpy().ravel().astype(float).tolist()
        if use_guidance
        else []
    )
    return {
        "p_val": p_va,
        "p_test": p_te,
        "gate_test": g_te,
        "rscore_test": rs_te,
        "rule_weights": learned_w,
    }


# ===========================================================================
# 4. Option A1: Real Keras Holdout Model (Saved & Reloaded .keras)
# ===========================================================================
def run_option_a1_keras_holdout() -> dict[str, Any]:
    """Train & verify real Keras AlgorithmicGuidanceLayer model on FYP holdout (N=154)."""
    t0 = time.time()
    seq_data = np.load(ROOT / "processed_data" / "AAPL_sequences.npz", allow_pickle=True)
    X_tr = seq_data["X_train"]
    y_ret_tr = seq_data["y_ret_train"]
    y_dir_tr = seq_data["y_dir_train"].astype(np.float32)

    X_va = seq_data["X_val"]
    y_ret_va = seq_data["y_ret_val"]
    y_dir_va = seq_data["y_dir_val"].astype(np.float32)

    X_te = seq_data["X_test"]
    y_ret_te = seq_data["y_ret_test"]
    y_dir_te = seq_data["y_dir_test"].astype(np.float32)

    # Align daily candlestick features to exact sequences using original merged CSV
    merged_v1 = pd.read_csv(ROOT / "data" / "aapl_price_sentiment_merged.csv", parse_dates=["date"])
    ohlcv = merged_v1.set_index("date")[["Open", "High", "Low", "Close", "Volume"]].astype(float).sort_index()
    rules_all = compute_candlestick_features(ohlcv, prefix="")

    feat_csv = pd.read_csv(ROOT / "processed_data" / "AAPL_features.csv", index_col=0, parse_dates=True)
    feat_csv.index = pd.to_datetime(feat_csv.index).normalize()
    sup = feat_csv.dropna(subset=["target_close_next", "target_log_return"]).copy()
    lookback = int(X_tr.shape[1])
    sess_dates = sup.index[lookback - 1 :]

    n_tr, n_va, n_te = len(X_tr), len(X_va), len(X_te)
    assert len(sess_dates) == n_tr + n_va + n_te, (
        f"Alignment mismatch: sess_dates={len(sess_dates)} vs npz={n_tr + n_va + n_te}"
    )

    rules_aligned = rules_all.reindex(sess_dates).fillna(0.0)
    R_all = rules_aligned[DAILY_RULE_FEATURES].to_numpy(dtype=np.float32)
    M_all = rules_aligned["has_pattern"].to_numpy(dtype=np.float32).reshape(-1, 1)
    eng_all = rules_aligned["engulfing_sig"].to_numpy(dtype=np.float64)
    raw_sc_all = rules_aligned["pattern_score_raw"].to_numpy(dtype=np.float64)
    sr_sc_all = rules_aligned["sr_structural_score"].to_numpy(dtype=np.float64)
    has_sr_all = rules_aligned["has_sr_signal"].to_numpy(dtype=np.float64)
    env_re_all = rules_aligned["env_pullback_reentry_sig"].to_numpy(dtype=np.float64)
    env_sc_all = rules_aligned["env_score"].to_numpy(dtype=np.float64)
    has_env_all = rules_aligned["has_env_signal"].to_numpy(dtype=np.float64)
    env_mtf_all = rules_aligned["env_mtf_align_sig"].to_numpy(dtype=np.float64)
    pa_sc_all = rules_aligned["pa_score"].to_numpy(dtype=np.float64)
    has_pa_all = rules_aligned["has_pa_signal"].to_numpy(dtype=np.float64)

    R_tr, R_va, R_te = R_all[:n_tr], R_all[n_tr : n_tr + n_va], R_all[n_tr + n_va :]
    M_tr, M_va, M_te = M_all[:n_tr], M_all[n_tr : n_tr + n_va], M_all[n_tr + n_va :]
    eng_te = eng_all[n_tr + n_va :]
    raw_sc_te = raw_sc_all[n_tr + n_va :]
    sr_sc_te = sr_sc_all[n_tr + n_va :]
    has_sr_te = has_sr_all[n_tr + n_va :]
    env_re_te = env_re_all[n_tr + n_va :]
    env_sc_te = env_sc_all[n_tr + n_va :]
    has_env_te = has_env_all[n_tr + n_va :]
    env_mtf_te = env_mtf_all[n_tr + n_va :]
    pa_sc_te = pa_sc_all[n_tr + n_va :]
    has_pa_te = has_pa_all[n_tr + n_va :]

    init_w = [
        0.25, 0.20, 0.15, 0.15, 0.05, 0.05, 0.05, 0.05,  # candlestick + vol/trend
        0.20, 0.20, 0.25, 0.20,                          # SR / SBR / RBS / TL
        0.35, 0.25, 0.25, 0.18, 0.12, 0.05,              # Daily Volatility-Envelope
        0.05, 0.05, 0.35,                                # W1 / MN bias + MTF code
        0.20, 0.20, 0.20,                                # FVG / BOS-CHoCH / LiqSweep
    ]
    assert len(init_w) == len(DAILY_RULE_FEATURES)
    model = build_rule_guided_dual_head_lstm(
        seq_shape=(lookback, len(STATIONARY_PRICE_FEATURES)),
        rule_dim=len(DAILY_RULE_FEATURES),
        sent_dim=len(SENTIMENT_FEATURES),
        max_gate=0.50,
        ret_scale=0.35,
        init_rule_weights=init_w,
        seed=42,
        lr=1e-3,
    )

    zeros_tr = np.zeros((n_tr, 1), dtype=np.float32)
    zeros_va = np.zeros((n_va, 1), dtype=np.float32)
    cb = [tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)]
    model.fit(
        [X_tr[:, :, :12], X_tr[:, -1, 12:], R_tr, M_tr],
        {"ret_out": y_ret_tr, "dir_out": y_dir_tr, "gate_g": zeros_tr, "rule_score": zeros_tr},
        validation_data=(
            [X_va[:, :, :12], X_va[:, -1, 12:], R_va, M_va],
            {"ret_out": y_ret_va, "dir_out": y_dir_va, "gate_g": zeros_va, "rule_score": zeros_va},
        ),
        epochs=20,
        batch_size=64,
        verbose=0,
        callbacks=cb,
    )

    # Save & verify .keras reload roundtrip
    save_path = ROOT / "saved_models" / "AAPL_rule_guided_lstm.keras"
    save_path.parent.mkdir(parents=True, exist_ok=True)
    model.save(save_path)
    reloaded = tf.keras.models.load_model(
        save_path, custom_objects={"AlgorithmicGuidanceLayer": AlgorithmicGuidanceLayer}
    )

    out_va = reloaded.predict([X_va[:, :, :12], X_va[:, -1, 12:], R_va, M_va], verbose=0)
    out_te = reloaded.predict([X_te[:, :, :12], X_te[:, -1, 12:], R_te, M_te], verbose=0)

    p_va = out_va["dir_out"].ravel().astype(np.float64)
    p_te = out_te["dir_out"].ravel().astype(np.float64)
    r_te = out_te["ret_out"].ravel().astype(np.float64)
    g_te = out_te["gate_g"].ravel().astype(np.float64)

    # Strict zero-fallback check on non-pattern rows
    non_pat_mask = M_te.ravel() == 0.0
    pat_mask = M_te.ravel() > 0.0
    max_g_on_non_pat = float(np.max(np.abs(g_te[non_pat_mask]))) if np.any(non_pat_mask) else 0.0
    mean_g_on_pat = float(np.mean(g_te[pat_mask])) if np.any(pat_mask) else 0.0

    tau = _calibrate_threshold(y_dir_va.astype(int), p_va)
    pred_dir = (p_te >= tau).astype(int)
    pred_ret_dir = (r_te > 0.0).astype(int)
    y_te_int = y_dir_te.astype(int)
    base_rate = float(np.mean(y_te_int))

    rule_dir_te = (raw_sc_te > 0.0).astype(int)
    confl_mask = pat_mask & (pred_dir == rule_dir_te) & (raw_sc_te != 0.0)
    eng_mask = eng_te != 0.0
    sr_any_mask = has_sr_te > 0.0
    sr_dir_mask = sr_sc_te != 0.0
    sr_dir_te = (sr_sc_te > 0.0).astype(int)

    # Compare vs saved baseline Hybrid LSTM+FinBERT
    metrics_json = ROOT / "results" / "metrics.json"
    saved_m = json.loads(metrics_json.read_text(encoding="utf-8")) if metrics_json.exists() else {}
    hyb_m = saved_m.get("models", {}).get("LSTM+FinBERT (Hybrid)", {})

    glayer = reloaded.get_layer("algorithmic_guidance")
    learned_w = glayer.rule_weights.numpy().ravel().astype(float).tolist()

    return {
        "model_path": str(save_path.relative_to(ROOT)),
        "trainable_params": int(reloaded.count_params()),
        "reload_verified": True,
        "N_test": int(n_te),
        "val_threshold": tau,
        "max_gate_on_non_pattern": round(max_g_on_non_pat, 8),
        "mean_gate_on_pattern": round(mean_g_on_pat, 4),
        "learned_rule_weights": {
            DAILY_RULE_FEATURES[i]: round(learned_w[i], 4) for i in range(len(DAILY_RULE_FEATURES))
        },
        "baseline_hybrid_ret_dir_acc_pct": hyb_m.get("Directional_Accuracy_pct"),
        "baseline_hybrid_dirhead_acc_pct": hyb_m.get("DirHead_Directional_Accuracy_pct"),
        "rule_guided_ret_out": _eval_subset(y_te_int, pred_ret_dir, None, r_te, base_rate),
        "rule_guided_dir_out_all": _eval_subset(y_te_int, pred_dir, None, p_te, base_rate),
        "rule_guided_pattern_bars": _eval_subset(y_te_int, pred_dir, pat_mask, p_te, base_rate),
        "rule_guided_engulfing_bars": _eval_subset(y_te_int, pred_dir, eng_mask, p_te, base_rate),
        "rule_guided_sr_bars": _eval_subset(y_te_int, pred_dir, sr_any_mask, p_te, base_rate),
        "sr_rules_only_bars": _eval_subset(y_te_int, sr_dir_te, sr_dir_mask, sr_sc_te, base_rate),
        "env_pullback_reentry_only": _eval_subset(y_te_int, (env_re_te > 0.0).astype(int), env_re_te != 0.0, env_re_te, base_rate),
        "env_regime_setups_only": _eval_subset(y_te_int, (env_sc_te > 0.0).astype(int), (has_env_te > 0.0) & (env_sc_te != 0.0), env_sc_te, base_rate),
        "env_mtf_align_only": _eval_subset(y_te_int, (env_mtf_te > 0.0).astype(int), env_mtf_te != 0.0, env_mtf_te, base_rate),
        "price_action_only": _eval_subset(y_te_int, (pa_sc_te > 0.0).astype(int), (has_pa_te > 0.0) & (pa_sc_te != 0.0), pa_sc_te, base_rate),
        "rule_guided_env_pullback_bars": _eval_subset(y_te_int, pred_dir, env_re_te != 0.0, p_te, base_rate),
        "rule_guided_env_pa_bars": _eval_subset(y_te_int, pred_dir, (has_env_te > 0.0) | (has_pa_te > 0.0), p_te, base_rate),
        "env_lstm_confluence": _eval_subset(y_te_int, pred_dir, (env_sc_te != 0.0) & (pred_dir == (env_sc_te > 0.0).astype(int)), p_te, base_rate),
        "candlestick_rules_only_pattern_bars": _eval_subset(y_te_int, rule_dir_te, pat_mask, raw_sc_te, base_rate),
        "confluence_lstm_and_pattern": _eval_subset(y_te_int, pred_dir, confl_mask, p_te, base_rate),
        "runtime_sec": round(time.time() - t0, 1),
    }


# ===========================================================================
# 5. Option A2 & A3: Daily T+1 Walk-Forward Ablation (Dataset A & Dataset B)
# ===========================================================================
def _run_daily_walkforward_ablation(
    name: str,
    df: pd.DataFrame,
    feat_cols: list[str],
    initial_train_val: int,
    test_step: int,
    lookback: int = 20,
    epochs: int = 10,
    seed: int = 42,
) -> dict[str, Any]:
    t0 = time.time()
    rules_df = compute_candlestick_features(df, prefix="")
    close = df["Close"].astype(float).to_numpy()
    n_rows = len(df)
    y_all = np.zeros(n_rows, dtype=int)
    y_all[:-1] = (np.log(close[1:] / np.clip(close[:-1], 1e-8, None)) > 0.0).astype(int)

    X_raw = df[feat_cols].astype(float).to_numpy()
    R_raw = rules_df[DAILY_RULE_FEATURES].to_numpy(dtype=np.float32)
    M_raw = rules_df["has_pattern"].to_numpy(dtype=np.float32)
    eng_raw = rules_df["engulfing_sig"].to_numpy(dtype=np.float64)
    raw_sc = rules_df["pattern_score_raw"].to_numpy(dtype=np.float64)
    sr_sc_raw = rules_df["sr_structural_score"].to_numpy(dtype=np.float64)
    has_sr_raw = rules_df["has_sr_signal"].to_numpy(dtype=np.float64)
    env_re_raw = rules_df["env_pullback_reentry_sig"].to_numpy(dtype=np.float64)
    env_sc_raw = rules_df["env_score"].to_numpy(dtype=np.float64)
    has_env_raw = rules_df["has_env_signal"].to_numpy(dtype=np.float64)
    env_mtf_raw = rules_df["env_mtf_align_sig"].to_numpy(dtype=np.float64)
    pa_sc_raw = rules_df["pa_score"].to_numpy(dtype=np.float64)
    has_pa_raw = rules_df["has_pa_signal"].to_numpy(dtype=np.float64)

    splits = make_purged_walkforward_splits(
        n_rows=n_rows,
        initial_train_val=initial_train_val,
        test_step=test_step,
        horizon=1,
        val_ratio=0.18,
        min_idx=lookback - 1,
        max_folds=7,
    )

    init_w = [
        0.25, 0.20, 0.15, 0.15, 0.05, 0.05, 0.05, 0.05,
        0.20, 0.20, 0.25, 0.20,
        0.35, 0.25, 0.25, 0.18, 0.12, 0.05,
        0.05, 0.05, 0.35,
        0.20, 0.20, 0.20,
    ]
    assert len(init_w) == len(DAILY_RULE_FEATURES)
    y_list, p_base_list, p_rg_list = [], [], []
    pred_base_list, pred_rg_list, gate_list = [], [], []
    m_list, eng_list, rsc_list, srsc_list, hsr_list = [], [], [], [], []
    bre_list, bsc_list, hb_list, bmtf_list, pasc_list, hpa_list = [], [], [], [], [], []
    w_folds: list[list[float]] = []

    for sp in splits:
        tr, va, te = sp["train_idx"], sp["val_idx"], sp["test_idx"]
        scaler = RobustScaler().fit(X_raw[tr])
        X_sc = np.clip(scaler.transform(X_raw), -8.0, 8.0).astype(np.float32)

        Xtr_s = _build_sequences(X_sc, tr, lookback)
        Xva_s = _build_sequences(X_sc, va, lookback)
        Xte_s = _build_sequences(X_sc, te, lookback)

        out_b = _fit_torch_model(
            Xtr_s, R_raw[tr], M_raw[tr], y_all[tr],
            Xva_s, R_raw[va], M_raw[va], y_all[va],
            Xte_s, R_raw[te], M_raw[te],
            use_guidance=False, init_rule_weights=None, epochs=epochs, seed=seed + sp["fold"],
        )
        out_rg = _fit_torch_model(
            Xtr_s, R_raw[tr], M_raw[tr], y_all[tr],
            Xva_s, R_raw[va], M_raw[va], y_all[va],
            Xte_s, R_raw[te], M_raw[te],
            use_guidance=True, init_rule_weights=init_w, epochs=epochs, seed=seed + sp["fold"],
        )
        tau_b = _calibrate_threshold(y_all[va], out_b["p_val"])
        tau_rg = _calibrate_threshold(y_all[va], out_rg["p_val"])

        y_list.append(y_all[te])
        p_base_list.append(out_b["p_test"])
        p_rg_list.append(out_rg["p_test"])
        pred_base_list.append((out_b["p_test"] >= tau_b).astype(int))
        pred_rg_list.append((out_rg["p_test"] >= tau_rg).astype(int))
        gate_list.append(out_rg["gate_test"])
        m_list.append(M_raw[te])
        eng_list.append(eng_raw[te])
        rsc_list.append(raw_sc[te])
        srsc_list.append(sr_sc_raw[te])
        hsr_list.append(has_sr_raw[te])
        bre_list.append(env_re_raw[te])
        bsc_list.append(env_sc_raw[te])
        hb_list.append(has_env_raw[te])
        bmtf_list.append(env_mtf_raw[te])
        pasc_list.append(pa_sc_raw[te])
        hpa_list.append(has_pa_raw[te])
        w_folds.append(out_rg["rule_weights"])

    y_cat = np.concatenate(y_list)
    pb_cat = np.concatenate(p_base_list)
    prg_cat = np.concatenate(p_rg_list)
    db_cat = np.concatenate(pred_base_list)
    drg_cat = np.concatenate(pred_rg_list)
    g_cat = np.concatenate(gate_list)
    m_cat = np.concatenate(m_list) > 0.0
    eng_cat = np.concatenate(eng_list)
    rsc_cat = np.concatenate(rsc_list)
    srsc_cat = np.concatenate(srsc_list)
    hsr_cat = np.concatenate(hsr_list) > 0.0
    bre_cat = np.concatenate(bre_list)
    bsc_cat = np.concatenate(bsc_list)
    hb_cat = np.concatenate(hb_list) > 0.0
    bmtf_cat = np.concatenate(bmtf_list)
    pasc_cat = np.concatenate(pasc_list)
    hpa_cat = np.concatenate(hpa_list) > 0.0

    base_rate = float(np.mean(y_cat))
    rule_dir = (rsc_cat > 0.0).astype(int)
    sr_dir = (srsc_cat > 0.0).astype(int)
    sr_dir_mask = srsc_cat != 0.0
    bull_eng_mask = eng_cat > 0.0
    bear_eng_mask = eng_cat < 0.0
    any_eng_mask = eng_cat != 0.0
    confl_mask = m_cat & (rsc_cat != 0.0) & (drg_cat == rule_dir)
    env_re_mask = bre_cat != 0.0
    env_all_mask = hb_cat & (bsc_cat != 0.0)
    env_mtf_mask = bmtf_cat != 0.0
    pa_mask = hpa_cat & (pasc_cat != 0.0)
    env_pa_mask = hb_cat | hpa_cat
    env_confl_mask = env_all_mask & (drg_cat == (bsc_cat > 0.0).astype(int))
    mean_w = np.mean(np.array(w_folds), axis=0)

    print(
        f"  [Option A | {name}] N={len(y_cat)} | AlwaysUp={100*base_rate:.2f}% | "
        f"Base={100*np.mean(y_cat==db_cat):.2f}% | RuleGuided={100*np.mean(y_cat==drg_cat):.2f}% | "
        f"EnvReN={int(np.sum(env_re_mask))} | PA_N={int(np.sum(pa_mask))} | {time.time()-t0:.1f}s",
        flush=True,
    )
    return {
        "dataset": name,
        "n_folds": len(splits),
        "N_OOS": int(len(y_cat)),
        "oos_up_base_rate_pct": round(100.0 * base_rate, 2),
        "mean_gate_on_patterns": round(float(np.mean(g_cat[m_cat])) if np.any(m_cat) else 0.0, 4),
        "max_gate_on_non_patterns": round(float(np.max(np.abs(g_cat[~m_cat]))) if np.any(~m_cat) else 0.0, 8),
        "learned_rule_weights_avg": {
            DAILY_RULE_FEATURES[i]: round(float(mean_w[i]), 4) for i in range(len(DAILY_RULE_FEATURES))
        },
        "models": {
            "Always-Up (Base)": _eval_subset(y_cat, np.ones_like(y_cat), None, None, base_rate),
            "Bullish Engulfing Rule Only": _eval_subset(y_cat, np.ones_like(y_cat), bull_eng_mask, None, base_rate),
            "Bearish Engulfing Rule Only": _eval_subset(y_cat, np.zeros_like(y_cat), bear_eng_mask, None, base_rate),
            "All Engulfing Rules Only": _eval_subset(y_cat, (eng_cat > 0.0).astype(int), any_eng_mask, eng_cat, base_rate),
            "SR/SBR/RBS/Trendline Rules Only": _eval_subset(y_cat, sr_dir, sr_dir_mask, srsc_cat, base_rate),
            "LWMA(5/10) Envelope Pullback Re-Entry Only": _eval_subset(y_cat, (bre_cat > 0.0).astype(int), env_re_mask, bre_cat, base_rate),
            "Volatility-Envelope Regime Setups Only": _eval_subset(y_cat, (bsc_cat > 0.0).astype(int), env_all_mask, bsc_cat, base_rate),
            "Cascaded MTF Envelope Alignment Only": _eval_subset(y_cat, (bmtf_cat > 0.0).astype(int), env_mtf_mask, bmtf_cat, base_rate),
            "Microstructure PA (FVG/BOS/Sweep) Only": _eval_subset(y_cat, (pasc_cat > 0.0).astype(int), pa_mask, pasc_cat, base_rate),
            "All Candlestick Rules Only": _eval_subset(y_cat, rule_dir, m_cat, rsc_cat, base_rate),
            "Baseline LSTM (No Rules)": _eval_subset(y_cat, db_cat, None, pb_cat, base_rate),
            "Rule-Guided LSTM (All Bars)": _eval_subset(y_cat, drg_cat, None, prg_cat, base_rate),
            "Rule-Guided LSTM (SR/Trendline Bars)": _eval_subset(y_cat, drg_cat, hsr_cat, prg_cat, base_rate),
            "Rule-Guided LSTM (Envelope Pullback Bars)": _eval_subset(y_cat, drg_cat, env_re_mask, prg_cat, base_rate),
            "Rule-Guided LSTM (Envelope + PA Bars)": _eval_subset(y_cat, drg_cat, env_pa_mask, prg_cat, base_rate),
            "Rule-Guided LSTM (Pattern Bars)": _eval_subset(y_cat, drg_cat, m_cat, prg_cat, base_rate),
            "Envelope + LSTM Confluence": _eval_subset(y_cat, drg_cat, env_confl_mask, prg_cat, base_rate),
            "Confluence-Only (LSTM + Pattern Agree)": _eval_subset(y_cat, drg_cat, confl_mask, prg_cat, base_rate),
        },
    }


# ===========================================================================
# 6. Option B: Intraday 4H -> 1H & 4H -> H4 MTF Rule-Guided LSTM Walk-Forward
# ===========================================================================
def _build_h4_model_table(
    y: np.ndarray,
    pb: np.ndarray,
    prg: np.ndarray,
    db: np.ndarray,
    drg: np.ndarray,
    m: np.ndarray,
    h4e: np.ndarray,
    align: np.ndarray,
    srsc: np.ndarray,
    hsr: np.ndarray,
    env_re: np.ndarray,
    env_sc: np.ndarray,
    env_align: np.ndarray,
    pa_sc: np.ndarray,
    has_env: np.ndarray,
    has_pa: np.ndarray,
) -> dict[str, Any]:
    br = float(np.mean(y)) if len(y) > 0 else 0.5
    h4_bull = h4e > 0.0
    h4_bear = h4e < 0.0
    h4_any = h4e != 0.0
    sr_dir_mask = srsc != 0.0
    sr_dir = (srsc > 0.0).astype(int)
    rule_dir = (align > 0.0).astype(int)
    confl_m = m & (align != 0.0) & (drg == rule_dir)
    bre_m = env_re != 0.0
    ball_m = has_env & (env_sc != 0.0)
    bcode_m = env_align != 0.0
    pa_m = has_pa & (pa_sc != 0.0)
    env_pa_m = has_env | has_pa
    env_confl_m = ball_m & (drg == (env_sc > 0.0).astype(int))
    return {
        "Always-Up (H4 Base)": _eval_subset(y, np.ones_like(y), None, None, br),
        "H4 Bullish Engulfing -> Next H4 Bull": _eval_subset(y, np.ones_like(y), h4_bull, None, br),
        "H4 Bearish Engulfing -> Next H4 Bear": _eval_subset(y, np.zeros_like(y), h4_bear, None, br),
        "H4 Engulfing Only (Combined)": _eval_subset(y, (h4e > 0.0).astype(int), h4_any, h4e, br),
        "H4 SR/SBR/RBS/Trendline Only": _eval_subset(y, sr_dir, sr_dir_mask, srsc, br),
        "LWMA(5/10) Envelope Pullback Re-Entry Only": _eval_subset(y, (env_re > 0.0).astype(int), bre_m, env_re, br),
        "Volatility-Envelope Regime Setups Only": _eval_subset(y, (env_sc > 0.0).astype(int), ball_m, env_sc, br),
        "Cascaded MTF Envelope Alignment Only": _eval_subset(y, (env_align > 0.0).astype(int), bcode_m, env_align, br),
        "Microstructure PA (FVG/BOS/Sweep) Only": _eval_subset(y, (pa_sc > 0.0).astype(int), pa_m, pa_sc, br),
        "Baseline H4 LSTM (No Rules)": _eval_subset(y, db, None, pb, br),
        "Rule-Guided H4->H4 LSTM (All Bars)": _eval_subset(y, drg, None, prg, br),
        "Rule-Guided H4->H4 LSTM (H4 Engulfing Bars)": _eval_subset(y, drg, h4_any, prg, br),
        "Rule-Guided H4->H4 LSTM (SR/Trendline Bars)": _eval_subset(y, drg, hsr, prg, br),
        "Rule-Guided LSTM (Envelope Pullback Bars)": _eval_subset(y, drg, bre_m, prg, br),
        "Rule-Guided LSTM (Envelope + PA Bars)": _eval_subset(y, drg, env_pa_m, prg, br),
        "Envelope + LSTM Confluence": _eval_subset(y, drg, env_confl_m, prg, br),
        "H4 Confluence-Only (Rule + LSTM Agree)": _eval_subset(y, drg, confl_m, prg, br),
    }


def run_option_b_intraday_mtf(
    lookback: int = 24,
    epochs: int = 10,
    seed: int = 42,
) -> dict[str, Any]:
    t0 = time.time()
    raw_res = fetch_intraday_1h_ohlcv("AAPL", period="730d", cache_path=DEFAULT_1H_CACHE_PATH, force_refresh=False)
    df_1h = raw_res["df"]
    if len(df_1h) < 1000:
        raise RuntimeError(f"Insufficient 1H bars for Option B backtest: {len(df_1h)} (error={raw_res['error']})")

    mtf_df, base_cols, rule_cols = compute_intraday_mtf_features(df_1h)
    close = mtf_df["Close"].astype(float).to_numpy()
    n_rows = len(mtf_df)
    y_1h = np.zeros(n_rows, dtype=int)
    y_1h[:-1] = (np.log(close[1:] / np.clip(close[:-1], 1e-8, None)) > 0.0).astype(int)
    same_day = mtf_df["is_same_day_next"].to_numpy(dtype=bool)

    y_h4 = np.zeros(n_rows, dtype=int)
    y_h4[:-4] = (np.log(close[4:] / np.clip(close[:-4], 1e-8, None)) > 0.0).astype(int)

    X_raw = mtf_df[base_cols].astype(float).to_numpy()
    R_raw = mtf_df[rule_cols].astype(float).to_numpy(dtype=np.float32)
    M_raw = mtf_df["has_mtf_pattern"].to_numpy(dtype=np.float32)
    h4_eng = mtf_df["h4_engulfing_sig"].to_numpy(dtype=np.float64)
    align_sc = mtf_df["mtf_engulfing_align"].to_numpy(dtype=np.float64)
    sr_sc = mtf_df["sr_structural_score"].to_numpy(dtype=np.float64)
    has_sr = mtf_df["has_sr_signal"].to_numpy(dtype=np.float64)
    h4_env_re = mtf_df["h4_env_pullback_reentry_sig"].to_numpy(dtype=np.float64)
    mtf_env_sc = mtf_df["mtf_env_score"].to_numpy(dtype=np.float64)
    has_mtf_env = mtf_df["has_mtf_env"].to_numpy(dtype=np.float64)
    env_align_arr = mtf_df["h4_h1_env_mtf_align"].to_numpy(dtype=np.float64)
    pa_sc_arr = mtf_df["h1_pa_score"].to_numpy(dtype=np.float64)
    has_pa_arr = mtf_df["h1_has_pa_signal"].to_numpy(dtype=np.float64)

    init_tv = min(1800, int(n_rows * 0.36))
    step = max(350, int((n_rows - init_tv - lookback - 5) // 6))
    splits = make_purged_walkforward_splits(
        n_rows=n_rows,
        initial_train_val=init_tv,
        test_step=step,
        horizon=1,
        val_ratio=0.18,
        min_idx=lookback - 1,
        max_folds=6,
    )

    init_w = [
        0.30, 0.15, 0.08, 0.22, 0.10, 0.10, 0.05, 0.05, 0.05, 0.25,
        0.18, 0.18, 0.22, 0.18,
        0.35, 0.25, 0.25, 0.05, 0.30, 0.18, 0.12, 0.35, 0.20, 0.20,
    ]
    assert len(init_w) == len(rule_cols)

    # ------------------------------------------------------------------
    # Part B1: 4H -> Next 1H MTF (horizon=1, pure same-day + overnight)
    # ------------------------------------------------------------------
    y_l, pb_l, prg_l, db_l, drg_l, g_l = [], [], [], [], [], []
    m_l, h4e_l, align_l, srsc_l, hsr_l, sd_l = [], [], [], [], [], []
    bre_l, bsc_l, hb_l, bc_l, pas_l, hpa_l = [], [], [], [], [], []
    w_folds: list[list[float]] = []

    for sp in splits:
        tr, va, te = sp["train_idx"], sp["val_idx"], sp["test_idx"]
        tr_sd = tr[same_day[tr]]
        va_sd = va[same_day[va]]
        scaler = RobustScaler().fit(X_raw[tr_sd])
        X_sc = np.clip(scaler.transform(X_raw), -8.0, 8.0).astype(np.float32)

        Xtr_s = _build_sequences(X_sc, tr_sd, lookback)
        Xva_s = _build_sequences(X_sc, va_sd, lookback)
        Xte_s = _build_sequences(X_sc, te, lookback)

        out_b = _fit_torch_model(
            Xtr_s, R_raw[tr_sd], M_raw[tr_sd], y_1h[tr_sd],
            Xva_s, R_raw[va_sd], M_raw[va_sd], y_1h[va_sd],
            Xte_s, R_raw[te], M_raw[te],
            use_guidance=False, init_rule_weights=None, epochs=epochs, batch_size=128, seed=seed + sp["fold"],
        )
        out_rg = _fit_torch_model(
            Xtr_s, R_raw[tr_sd], M_raw[tr_sd], y_1h[tr_sd],
            Xva_s, R_raw[va_sd], M_raw[va_sd], y_1h[va_sd],
            Xte_s, R_raw[te], M_raw[te],
            use_guidance=True, init_rule_weights=init_w, epochs=epochs, batch_size=128, seed=seed + sp["fold"],
        )
        tau_b = _calibrate_threshold(y_1h[va_sd], out_b["p_val"])
        tau_rg = _calibrate_threshold(y_1h[va_sd], out_rg["p_val"])

        y_l.append(y_1h[te])
        pb_l.append(out_b["p_test"])
        prg_l.append(out_rg["p_test"])
        db_l.append((out_b["p_test"] >= tau_b).astype(int))
        drg_l.append((out_rg["p_test"] >= tau_rg).astype(int))
        g_l.append(out_rg["gate_test"])
        m_l.append(M_raw[te])
        h4e_l.append(h4_eng[te])
        align_l.append(align_sc[te])
        srsc_l.append(sr_sc[te])
        hsr_l.append(has_sr[te])
        bre_l.append(h4_env_re[te])
        bsc_l.append(mtf_env_sc[te])
        hb_l.append(has_mtf_env[te])
        bc_l.append(env_align_arr[te])
        pas_l.append(pa_sc_arr[te])
        hpa_l.append(has_pa_arr[te])
        sd_l.append(same_day[te])
        w_folds.append(out_rg["rule_weights"])

    y_all_te = np.concatenate(y_l)
    pb_all = np.concatenate(pb_l)
    prg_all = np.concatenate(prg_l)
    db_all = np.concatenate(db_l)
    drg_all = np.concatenate(drg_l)
    g_all = np.concatenate(g_l)
    m_all = np.concatenate(m_l) > 0.0
    h4e_all = np.concatenate(h4e_l)
    align_all = np.concatenate(align_l)
    srsc_all = np.concatenate(srsc_l)
    hsr_all = np.concatenate(hsr_l) > 0.0
    bre_all = np.concatenate(bre_l)
    bsc_all = np.concatenate(bsc_l)
    hb_all = np.concatenate(hb_l) > 0.0
    bc_all = np.concatenate(bc_l)
    pas_all = np.concatenate(pas_l)
    hpa_all = np.concatenate(hpa_l) > 0.0
    sd_mask = np.concatenate(sd_l)
    ov_mask = ~sd_mask

    ys = y_all_te[sd_mask]
    pbs, prgs = pb_all[sd_mask], prg_all[sd_mask]
    dbs, drgs = db_all[sd_mask], drg_all[sd_mask]
    gs, ms = g_all[sd_mask], m_all[sd_mask]
    h4es, aligns = h4e_all[sd_mask], align_all[sd_mask]
    srscs, hsrs = srsc_all[sd_mask], hsr_all[sd_mask]
    bres, bscs, hbs, bcs, pass_, hpas = (
        bre_all[sd_mask], bsc_all[sd_mask], hb_all[sd_mask],
        bc_all[sd_mask], pas_all[sd_mask], hpa_all[sd_mask],
    )

    br_sd = float(np.mean(ys))
    rule_dir_s = (aligns > 0.0).astype(int)
    sr_dir_s = (srscs > 0.0).astype(int)
    sr_dir_m = srscs != 0.0
    h4_bull_m = h4es > 0.0
    h4_bear_m = h4es < 0.0
    h4_any_m = h4es != 0.0
    confl_m = ms & (aligns != 0.0) & (drgs == rule_dir_s)
    bre_m_s = bres != 0.0
    ball_m_s = hbs & (bscs != 0.0)
    bcode_m_s = bcs != 0.0
    pa_m_s = hpas & (pass_ != 0.0)
    env_pa_m_s = hbs | hpas
    env_confl_m_s = ball_m_s & (drgs == (bscs > 0.0).astype(int))
    mean_w = np.mean(np.array(w_folds), axis=0)

    yo = y_all_te[ov_mask]
    br_ov = float(np.mean(yo)) if len(yo) > 0 else 0.5
    ov_h4_m = h4e_all[ov_mask] != 0.0

    print(
        f"  [Option B1 | 4H->1H Same-Day] N={len(ys)} (Ov={int(np.sum(ov_mask))}) | "
        f"AlwaysUp={100*br_sd:.2f}% | H4EngN={int(np.sum(h4_any_m))} | SR_N={int(np.sum(hsrs))} | "
        f"Base={100*np.mean(ys==dbs):.2f}% | RuleGuided={100*np.mean(ys==drgs):.2f}% | {time.time()-t0:.1f}s",
        flush=True,
    )

    # ------------------------------------------------------------------
    # Part B2: 4H -> Next H4 Follow-Through (H=4 1H bars, strict horizon=4 purging)
    # ------------------------------------------------------------------
    t_h4 = time.time()
    splits_h4 = make_purged_walkforward_splits(
        n_rows=n_rows,
        initial_train_val=init_tv,
        test_step=step,
        horizon=4,
        val_ratio=0.18,
        min_idx=lookback - 1,
        max_folds=6,
    )

    h4_y_l, h4_pb_l, h4_prg_l, h4_db_l, h4_drg_l, h4_g_l = [], [], [], [], [], []
    h4_m_l, h4_eng_l, h4_align_l, h4_srsc_l, h4_hsr_l = [], [], [], [], []
    h4_bre_l, h4_bsc_l, h4_hb_l, h4_bc_l, h4_pas_l, h4_hpa_l = [], [], [], [], [], []
    no_y_l, no_pb_l, no_prg_l, no_db_l, no_drg_l = [], [], [], [], []
    no_m_l, no_eng_l, no_align_l, no_srsc_l, no_hsr_l = [], [], [], [], []
    no_bre_l, no_bsc_l, no_hb_l, no_bc_l, no_pas_l, no_hpa_l = [], [], [], [], [], []
    w_folds_h4: list[list[float]] = []

    for sp in splits_h4:
        tr, va, te = sp["train_idx"], sp["val_idx"], sp["test_idx"]
        scaler = RobustScaler().fit(X_raw[tr])
        X_sc = np.clip(scaler.transform(X_raw), -8.0, 8.0).astype(np.float32)

        Xtr_s = _build_sequences(X_sc, tr, lookback)
        Xva_s = _build_sequences(X_sc, va, lookback)
        Xte_s = _build_sequences(X_sc, te, lookback)

        out_b = _fit_torch_model(
            Xtr_s, R_raw[tr], M_raw[tr], y_h4[tr],
            Xva_s, R_raw[va], M_raw[va], y_h4[va],
            Xte_s, R_raw[te], M_raw[te],
            use_guidance=False, init_rule_weights=None, epochs=epochs, batch_size=128, seed=seed + 100 + sp["fold"],
        )
        out_rg = _fit_torch_model(
            Xtr_s, R_raw[tr], M_raw[tr], y_h4[tr],
            Xva_s, R_raw[va], M_raw[va], y_h4[va],
            Xte_s, R_raw[te], M_raw[te],
            use_guidance=True, init_rule_weights=init_w, epochs=epochs, batch_size=128, seed=seed + 100 + sp["fold"],
        )
        tau_b = _calibrate_threshold(y_h4[va], out_b["p_val"])
        tau_rg = _calibrate_threshold(y_h4[va], out_rg["p_val"])

        pb_f = out_b["p_test"]
        prg_f = out_rg["p_test"]
        db_f = (pb_f >= tau_b).astype(int)
        drg_f = (prg_f >= tau_rg).astype(int)

        h4_y_l.append(y_h4[te])
        h4_pb_l.append(pb_f)
        h4_prg_l.append(prg_f)
        h4_db_l.append(db_f)
        h4_drg_l.append(drg_f)
        h4_g_l.append(out_rg["gate_test"])
        h4_m_l.append(M_raw[te])
        h4_eng_l.append(h4_eng[te])
        h4_align_l.append(align_sc[te])
        h4_srsc_l.append(sr_sc[te])
        h4_hsr_l.append(has_sr[te])
        h4_bre_l.append(h4_env_re[te])
        h4_bsc_l.append(mtf_env_sc[te])
        h4_hb_l.append(has_mtf_env[te])
        h4_bc_l.append(env_align_arr[te])
        h4_pas_l.append(pa_sc_arr[te])
        h4_hpa_l.append(has_pa_arr[te])
        w_folds_h4.append(out_rg["rule_weights"])

        # Strictly non-overlapping step=4 evaluation grid within each test fold
        sl = slice(0, len(te), 4)
        te_no = te[sl]
        no_y_l.append(y_h4[te_no])
        no_pb_l.append(pb_f[sl])
        no_prg_l.append(prg_f[sl])
        no_db_l.append(db_f[sl])
        no_drg_l.append(drg_f[sl])
        no_m_l.append(M_raw[te_no])
        no_eng_l.append(h4_eng[te_no])
        no_align_l.append(align_sc[te_no])
        no_srsc_l.append(sr_sc[te_no])
        no_hsr_l.append(has_sr[te_no])
        no_bre_l.append(h4_env_re[te_no])
        no_bsc_l.append(mtf_env_sc[te_no])
        no_hb_l.append(has_mtf_env[te_no])
        no_bc_l.append(env_align_arr[te_no])
        no_pas_l.append(pa_sc_arr[te_no])
        no_hpa_l.append(has_pa_arr[te_no])

    yh4 = np.concatenate(h4_y_l)
    pb_h4 = np.concatenate(h4_pb_l)
    prg_h4 = np.concatenate(h4_prg_l)
    db_h4 = np.concatenate(h4_db_l)
    drg_h4 = np.concatenate(h4_drg_l)
    g_h4 = np.concatenate(h4_g_l)
    m_h4 = np.concatenate(h4_m_l) > 0.0
    eng_h4 = np.concatenate(h4_eng_l)
    align_h4 = np.concatenate(h4_align_l)
    srsc_h4 = np.concatenate(h4_srsc_l)
    hsr_h4 = np.concatenate(h4_hsr_l) > 0.0
    bre_h4 = np.concatenate(h4_bre_l)
    bsc_h4 = np.concatenate(h4_bsc_l)
    hb_h4 = np.concatenate(h4_hb_l) > 0.0
    bc_h4 = np.concatenate(h4_bc_l)
    pas_h4 = np.concatenate(h4_pas_l)
    hpa_h4 = np.concatenate(h4_hpa_l) > 0.0
    mean_w_h4 = np.mean(np.array(w_folds_h4), axis=0)

    y_no = np.concatenate(no_y_l)
    pb_no = np.concatenate(no_pb_l)
    prg_no = np.concatenate(no_prg_l)
    db_no = np.concatenate(no_db_l)
    drg_no = np.concatenate(no_drg_l)
    m_no = np.concatenate(no_m_l) > 0.0
    eng_no = np.concatenate(no_eng_l)
    align_no = np.concatenate(no_align_l)
    srsc_no = np.concatenate(no_srsc_l)
    hsr_no = np.concatenate(no_hsr_l) > 0.0
    bre_no = np.concatenate(no_bre_l)
    bsc_no = np.concatenate(no_bsc_l)
    hb_no = np.concatenate(no_hb_l) > 0.0
    bc_no = np.concatenate(no_bc_l)
    pas_no = np.concatenate(no_pas_l)
    hpa_no = np.concatenate(no_hpa_l) > 0.0

    h4_models = _build_h4_model_table(
        yh4, pb_h4, prg_h4, db_h4, drg_h4, m_h4, eng_h4, align_h4, srsc_h4, hsr_h4,
        bre_h4, bsc_h4, bc_h4, pas_h4, hb_h4, hpa_h4,
    )
    h4_no_models = _build_h4_model_table(
        y_no, pb_no, prg_no, db_no, drg_no, m_no, eng_no, align_no, srsc_no, hsr_no,
        bre_no, bsc_no, bc_no, pas_no, hb_no, hpa_no,
    )

    print(
        f"  [Option B2 | 4H->H4 Purged H=4] N={len(yh4)} (NonOverlap={len(y_no)}) | "
        f"AlwaysUp={100*np.mean(yh4):.2f}% | H4Eng={h4_models['H4 Engulfing Only (Combined)']['DirAcc_pct']}% | "
        f"Base={h4_models['Baseline H4 LSTM (No Rules)']['DirAcc_pct']}% | "
        f"RuleGuided={h4_models['Rule-Guided H4->H4 LSTM (All Bars)']['DirAcc_pct']}% | {time.time()-t_h4:.1f}s",
        flush=True,
    )

    return {
        "data_source": raw_res["source"],
        "n_raw_1h_bars": int(len(df_1h)),
        "n_supervised_bars": int(n_rows),
        "date_min": str(mtf_df.index.min()),
        "date_max": str(mtf_df.index.max()),
        "n_folds": len(splits),
        "N_same_day_OOS": int(len(ys)),
        "N_overnight_OOS": int(np.sum(ov_mask)),
        "same_day_up_base_rate_pct": round(100.0 * br_sd, 2),
        "mean_gate_on_patterns": round(float(np.mean(gs[ms])) if np.any(ms) else 0.0, 4),
        "max_gate_on_non_patterns": round(float(np.max(np.abs(gs[~ms]))) if np.any(~ms) else 0.0, 8),
        "learned_rule_weights_avg": {
            rule_cols[i]: round(float(mean_w[i]), 4) for i in range(len(rule_cols))
        },
        "same_day_models": {
            "Always-Up (Same-Day 1H Base)": _eval_subset(ys, np.ones_like(ys), None, None, br_sd),
            "H4 Bullish Engulfing -> Next 1H Bull": _eval_subset(ys, np.ones_like(ys), h4_bull_m, None, br_sd),
            "H4 Bearish Engulfing -> Next 1H Bear": _eval_subset(ys, np.zeros_like(ys), h4_bear_m, None, br_sd),
            "H4 Engulfing Rule Only (Combined)": _eval_subset(ys, (h4es > 0.0).astype(int), h4_any_m, h4es, br_sd),
            "SR/SBR/RBS/Trendline Rules Only": _eval_subset(ys, sr_dir_s, sr_dir_m, srscs, br_sd),
            "LWMA(5/10) Envelope Pullback Re-Entry Only": _eval_subset(ys, (bres > 0.0).astype(int), bre_m_s, bres, br_sd),
            "Volatility-Envelope Regime Setups Only": _eval_subset(ys, (bscs > 0.0).astype(int), ball_m_s, bscs, br_sd),
            "Cascaded MTF Envelope Alignment Only": _eval_subset(ys, (bcs > 0.0).astype(int), bcode_m_s, bcs, br_sd),
            "Microstructure PA (FVG/BOS/Sweep) Only": _eval_subset(ys, (pass_ > 0.0).astype(int), pa_m_s, pass_, br_sd),
            "All H4+1H Candlestick Rules Only": _eval_subset(ys, rule_dir_s, ms, aligns, br_sd),
            "Baseline 1H LSTM (No Rules)": _eval_subset(ys, dbs, None, pbs, br_sd),
            "Rule-Guided 4H->1H LSTM (All Same-Day)": _eval_subset(ys, drgs, None, prgs, br_sd),
            "Rule-Guided 4H->1H LSTM (H4 Engulfing)": _eval_subset(ys, drgs, h4_any_m, prgs, br_sd),
            "Rule-Guided 4H->1H LSTM (SR/Trendline)": _eval_subset(ys, drgs, hsrs, prgs, br_sd),
            "Rule-Guided LSTM (Envelope Pullback Bars)": _eval_subset(ys, drgs, bre_m_s, prgs, br_sd),
            "Rule-Guided LSTM (Envelope + PA Bars)": _eval_subset(ys, drgs, env_pa_m_s, prgs, br_sd),
            "Rule-Guided 4H->1H LSTM (All Patterns)": _eval_subset(ys, drgs, ms, prgs, br_sd),
            "Envelope + LSTM Confluence": _eval_subset(ys, drgs, env_confl_m_s, prgs, br_sd),
            "MTF Confluence-Only (Rule + LSTM Agree)": _eval_subset(ys, drgs, confl_m, prgs, br_sd),
        },
        "h4_to_h4_meta": {
            "horizon_1h_bars": 4,
            "purged_gap_bars": 4,
            "n_folds": len(splits_h4),
            "N_purged_OOS": int(len(yh4)),
            "N_non_overlapping_OOS": int(len(y_no)),
            "h4_up_base_rate_pct": round(100.0 * float(np.mean(yh4)), 2),
            "mean_gate_on_patterns": round(float(np.mean(g_h4[m_h4])) if np.any(m_h4) else 0.0, 4),
            "max_gate_on_non_patterns": round(float(np.max(np.abs(g_h4[~m_h4]))) if np.any(~m_h4) else 0.0, 8),
            "learned_rule_weights_avg": {
                rule_cols[i]: round(float(mean_w_h4[i]), 4) for i in range(len(rule_cols))
            },
        },
        "h4_to_h4_models": h4_models,
        "h4_to_h4_non_overlapping": h4_no_models,
        "overnight_gap_summary": {
            "N_overnight": int(len(yo)),
            "Always-Up": _eval_subset(yo, np.ones_like(yo), None, None, br_ov),
            "H4 Engulfing Only": _eval_subset(yo, (h4e_all[ov_mask] > 0.0).astype(int), ov_h4_m, h4e_all[ov_mask], br_ov),
            "Baseline 1H LSTM": _eval_subset(yo, db_all[ov_mask], None, pb_all[ov_mask], br_ov),
            "Rule-Guided 4H->1H LSTM": _eval_subset(yo, drg_all[ov_mask], None, prg_all[ov_mask], br_ov),
        },
    }


# ===========================================================================
# 7. 3-Panel 300 DPI Publication Figure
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
    fig, axes = plt.subplots(1, 3, figsize=(18.6, 5.8), gridspec_kw={"width_ratios": [1.05, 1.25, 0.95]})

    # Panel A — Option A Daily T+1 (Dataset B 2015-2026) + Envelope + PA + SR/TL
    ma = payload["option_a_daily"]["dataset_b_walkforward"]["models"]
    items_a = [
        ("Always-Up (Base)", "Always-Up\nBase"),
        ("All Engulfing Rules Only", "Engulfing\nOnly"),
        ("LWMA(5/10) Envelope Pullback Re-Entry Only", "Env\nRe-Entry"),
        ("Cascaded MTF Envelope Alignment Only", "MTF Env\nAlign"),
        ("Microstructure PA (FVG/BOS/Sweep) Only", "PA: FVG/\nBOS/Swp"),
        ("SR/SBR/RBS/Trendline Rules Only", "SR/SBR/TL\nOnly"),
        ("Baseline LSTM (No Rules)", "Baseline\nLSTM"),
        ("Rule-Guided LSTM (All Bars)", "Rule-Guided\n(All)"),
        ("Rule-Guided LSTM (Envelope Pullback Bars)", "RG LSTM\n(Env Re)"),
    ]
    labels_a = [lbl for _, lbl in items_a]
    vals_a = [ma[k]["DirAcc_pct"] or 0.0 for k, _ in items_a]
    cols_a = ["#f59e0b", "#64748b", "#ec4899", "#a855f7", "#06b6d4", "#0ea5e9", "#3b82f6", "#10b981", "#059669"]
    bars_a = axes[0].bar(labels_a, vals_a, color=cols_a, alpha=0.92, width=0.68)
    axes[0].axhline(50.0, color="#ef4444", ls="--", lw=1.0, label="50% Coin Flip")
    axes[0].set_ylim(38, 66)
    axes[0].set_ylabel("Directional Accuracy (%)")
    axes[0].set_title(
        f"Panel A — Option A: Daily T+1 (Envelope + PA + SR/TL)\n(Dataset B WF, N={payload['option_a_daily']['dataset_b_walkforward']['N_OOS']:,})",
        fontweight="bold",
        fontsize=9.6,
    )
    axes[0].tick_params(axis="x", labelsize=6.6)
    for b, v in zip(bars_a, vals_a):
        axes[0].text(b.get_x() + b.get_width() / 2, v + 0.45, f"{v:.1f}%", ha="center", va="bottom", fontsize=6.6)

    # Panel B — Option B Intraday: H4->1H (Same-Day) vs H4->H4 (Next 4H Purged)
    mb1 = payload["option_b_intraday_mtf"]["same_day_models"]
    mb4 = payload["option_b_intraday_mtf"]["h4_to_h4_models"]
    pairs_b = [
        ("Always-Up\nBase", "Always-Up (Same-Day 1H Base)", "Always-Up (H4 Base)"),
        ("H4 Engulf\nCombined", "H4 Engulfing Rule Only (Combined)", "H4 Engulfing Only (Combined)"),
        ("Env\nRe-Entry", "LWMA(5/10) Envelope Pullback Re-Entry Only", "LWMA(5/10) Envelope Pullback Re-Entry Only"),
        ("MTF Env\nAlign", "Cascaded MTF Envelope Alignment Only", "Cascaded MTF Envelope Alignment Only"),
        ("PA: FVG/\nBOS/Swp", "Microstructure PA (FVG/BOS/Sweep) Only", "Microstructure PA (FVG/BOS/Sweep) Only"),
        ("SR/SBR/TL\nOnly", "SR/SBR/RBS/Trendline Rules Only", "H4 SR/SBR/RBS/Trendline Only"),
        ("Baseline\nLSTM", "Baseline 1H LSTM (No Rules)", "Baseline H4 LSTM (No Rules)"),
        ("Rule-Guided\n(All)", "Rule-Guided 4H->1H LSTM (All Same-Day)", "Rule-Guided H4->H4 LSTM (All Bars)"),
        ("RG LSTM\n(Env Re)", "Rule-Guided LSTM (Envelope Pullback Bars)", "Rule-Guided LSTM (Envelope Pullback Bars)"),
    ]
    x = np.arange(len(pairs_b))
    w = 0.37
    vals_1h = [mb1[k1]["DirAcc_pct"] or 0.0 for _, k1, _ in pairs_b]
    vals_h4 = [mb4[k4]["DirAcc_pct"] or 0.0 for _, _, k4 in pairs_b]
    b1 = axes[1].bar(x - w / 2, vals_1h, width=w, color="#3b82f6", alpha=0.90, label="4H -> Next 1H (Same-Day)")
    b4 = axes[1].bar(x + w / 2, vals_h4, width=w, color="#10b981", alpha=0.92, label="4H -> Next H4 (Purged H=4)")
    axes[1].axhline(50.0, color="#ef4444", ls="--", lw=1.0)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([lbl for lbl, _, _ in pairs_b], fontsize=6.6)
    axes[1].set_ylim(38, 66)
    axes[1].set_title(
        f"Panel B — Option B: Intraday 4H->1H vs 4H->H4\n(730d 1H Bars; N_1H={payload['option_b_intraday_mtf']['N_same_day_OOS']:,}, N_H4={payload['option_b_intraday_mtf']['h4_to_h4_meta']['N_purged_OOS']:,})",
        fontweight="bold",
        fontsize=9.6,
    )
    axes[1].legend(loc="upper right", fontsize=7.5, framealpha=0.88)
    for bar, v in zip(b1, vals_1h):
        axes[1].text(bar.get_x() + bar.get_width() / 2, v + 0.4, f"{v:.1f}", ha="center", va="bottom", fontsize=5.9, color="#1d4ed8")
    for bar, v in zip(b4, vals_h4):
        axes[1].text(bar.get_x() + bar.get_width() / 2, v + 0.4, f"{v:.1f}", ha="center", va="bottom", fontsize=5.9, color="#047857")

    # Panel C — Learned AlgorithmicGuidanceLayer Pattern Weights (Daily vs Intraday)
    wd = payload["option_a_daily"]["dataset_b_walkforward"]["learned_rule_weights_avg"]
    wm = payload["option_b_intraday_mtf"]["h4_to_h4_meta"]["learned_rule_weights_avg"]
    keys_d = [
        "engulfing_sig",
        "env_pullback_reentry_sig",
        "env_band_breakout_sig",
        "env_mtf_align_sig",
        "fvg_fill_sig",
        "bos_choch_sig",
        "sbr_rbs_flip_sig",
    ]
    keys_m = [
        "h4_engulfing_sig",
        "h4_env_pullback_reentry_sig",
        "h4_env_band_breakout_sig",
        "h1_env_pullback_reentry_sig",
        "h4_h1_env_mtf_align",
        "h1_fvg_fill_sig",
        "h1_bos_choch_sig",
    ]
    w_names = ["Daily: " + k.replace("_sig", "").replace("_", " ") for k in keys_d] + [
        "H4: " + k.replace("_sig", "").replace("_", " ") for k in keys_m
    ]
    w_vals = [wd.get(k, 0.0) for k in keys_d] + [wm.get(k, 0.0) for k in keys_m]
    y_pos = np.arange(len(w_names))
    w_cols = ["#10b981" if v >= 0 else "#ef4444" for v in w_vals]
    axes[2].barh(y_pos, w_vals, color=w_cols, alpha=0.90)
    axes[2].axvline(0.0, color="#0f172a", lw=1.0)
    axes[2].set_yticks(y_pos)
    axes[2].set_yticklabels(w_names, fontsize=7.1)
    axes[2].invert_yaxis()
    axes[2].set_xlabel("Learned Weight (avg across WF folds)")
    axes[2].set_title(
        "Panel C — Learned AlgorithmicGuidanceLayer\nVolatility-Envelope, PA & SR/TL Weights",
        fontweight="bold",
        fontsize=9.6,
    )

    fig.suptitle(
        "StockSentinel — Neuro-Symbolic Volatility-Envelope, Microstructure PA & MTF Guided LSTM",
        fontsize=12.4,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


# ===========================================================================
# 8. Main Entrypoint
# ===========================================================================
def main() -> None:
    t_start = time.time()
    results_dir = ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    print("[Rule-Guided LSTM] Option A1: Training real Keras AlgorithmicGuidanceLayer on FYP Holdout...", flush=True)
    opt_a1 = run_option_a1_keras_holdout()
    print(
        f"  [A1 Done] Saved {opt_a1['model_path']} | Params={opt_a1['trainable_params']:,} | "
        f"max_g(non-pat)={opt_a1['max_gate_on_non_pattern']} | "
        f"dir_out(all)={opt_a1['rule_guided_dir_out_all']['DirAcc_pct']}% | "
        f"confl={opt_a1['confluence_lstm_and_pattern']['DirAcc_pct']}% "
        f"(N={opt_a1['confluence_lstm_and_pattern']['N']})",
        flush=True,
    )

    print("[Rule-Guided LSTM] Option A2 & A3: Daily T+1 walk-forward ablations...", flush=True)
    df_a, enh_a = load_dataset_a()
    df_b, enh_b = load_dataset_b()
    opt_a2 = _run_daily_walkforward_ablation(
        "Dataset_A_2016_2020_FinBERT", df_a, list(enh_a) + list(SENTIMENT_FEATURES),
        initial_train_val=500, test_step=87, lookback=20, epochs=10, seed=42,
    )
    opt_a3 = _run_daily_walkforward_ablation(
        "Dataset_B_2015_2026_Extended", df_b, list(enh_b),
        initial_train_val=900, test_step=260, lookback=20, epochs=10, seed=42,
    )

    print("[Rule-Guided LSTM] Option B: Intraday 4H -> 1H MTF walk-forward ablation...", flush=True)
    opt_b = run_option_b_intraday_mtf(lookback=24, epochs=10, seed=42)

    elapsed = round(time.time() - t_start, 1)
    payload: dict[str, Any] = {
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "runtime_sec": elapsed,
        "architecture": {
            "layer_name": "AlgorithmicGuidanceLayer",
            "type": "Custom differentiable Keras Layer with hard zero-fallback mask",
            "engulfing_definition": "Stock-gap-aware body engulfing (prev opp candle, Close engulfs prev Open, Low/Open wraps prev Close)",
            "envelope_channel_definition": "Strictly causal Bollinger–LWMA Volatility-Envelope & Dynamic Channel Framework (BB(20,2), LWMA(5/10) High/Low, EMA(50) macro regime, Overextension, Mean-Reversion Checkpoint, Momentum Depletion, Mid-Envelope Cross, Outer-Band Breakout, Pullback Re-Entry, and phase-strided non-overlapping HTF alignment)",
            "microstructure_pa_definition": "Strictly causal Fair Value Gap (FVG) mitigation, Break of Structure / Change of Character (BOS/CHoCH), and Liquidity Sweep reclamation",
            "sr_sbr_rbs_trendline_definition": "Strictly causal confirmed pivot highs/lows (p=t-k confirmed at t using [p-k..t], k=3), Support/Resistance zones, SBR/RBS role flips, and rising/falling pivot trendlines",
            "mtf_definition": "Causal rolling 4-bar synthetic H4 candles vs immediately preceding non-overlapping 4-bar H4 candle, evaluated on both Next 1H (same-day) and Next H4 (H=4 purged & non-overlapping step=4)",
        },
        "keras_holdout_model": opt_a1,
        "option_a_daily": {
            "dataset_a_walkforward": opt_a2,
            "dataset_b_walkforward": opt_a3,
        },
        "option_b_intraday_mtf": opt_b,
    }

    json_path = results_dir / "candlestick_guided_metrics.json"
    json_path.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")

    png_path = results_dir / "candlestick_guided_summary.png"
    save_summary_figure(payload, png_path)

    print("\n" + "=" * 96)
    print(f"RULE-GUIDED CANDLESTICK LSTM BENCHMARK COMPLETE in {elapsed:.1f}s")
    print("=" * 96)
    print("OPTION A3 (Daily T+1 Dataset B, 7 folds):")
    for k, v in opt_a3["models"].items():
        print(f"  {k:40s} | N={v['N']:4d} | DirAcc={str(v['DirAcc_pct']):>6s}% | Bal={str(v['BalAcc_pct']):>6s}% | p50={v['Binom_p_vs_50']:.4f}")
    print("OPTION B1 (Intraday 4H->1H Same-Day, 6 folds):")
    for k, v in opt_b["same_day_models"].items():
        print(f"  {k:44s} | N={v['N']:4d} | DirAcc={str(v['DirAcc_pct']):>6s}% | Bal={str(v['BalAcc_pct']):>6s}% | p50={v['Binom_p_vs_50']:.4f}")
    print("OPTION B2 (Intraday 4H->H4 Purged H=4, 6 folds):")
    for k, v in opt_b["h4_to_h4_models"].items():
        print(f"  {k:44s} | N={v['N']:4d} | DirAcc={str(v['DirAcc_pct']):>6s}% | Bal={str(v['BalAcc_pct']):>6s}% | p50={v['Binom_p_vs_50']:.4f}")
    print("OPTION B2 (Intraday 4H->H4 Strictly Non-Overlapping step=4):")
    for k, v in opt_b["h4_to_h4_non_overlapping"].items():
        print(f"  {k:44s} | N={v['N']:4d} | DirAcc={str(v['DirAcc_pct']):>6s}% | Bal={str(v['BalAcc_pct']):>6s}% | p50={v['Binom_p_vs_50']:.4f}")
    print(f"Saved: {json_path}")
    print(f"Saved: {png_path}")


if __name__ == "__main__":
    main()
