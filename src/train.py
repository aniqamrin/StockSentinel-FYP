"""
StockSentinel v2 — Regularized Dual-Head Stacked LSTM + Gated FinBERT Fusion
----------------------------------------------------------------------------
Verified & tuned architecture:
  1. Right-sized Stacked 2-Layer LSTM (`64 -> 32`, Dropout 0.30, L2 1e-3, LayerNorm)
     preventing overfitting on ~700–1,200 daily trading sessions.
  2. Balanced Dual-Head Multi-Task Training:
       - Head 1 (`ret_out`): predicts next-day log return in PERCENTAGE POINTS (`r * 100`)
         with Huber(delta=2.0) -> reconstructed USD close `P_t * exp(r_hat / 100)`.
         Scaling to % keeps `ret_out` loss (~0.8) balanced with `dir_out` BCE (~0.69)!
       - Head 2 (`dir_out`): class-balanced BinaryCrossentropy -> calibrated `P(Up)` with
         decision threshold tuned strictly on the validation split.
  3. Clean Gated FinBERT Residual Branch:
       - Hybrid LSTM uses the EXACT SAME 12-feature price LSTM backbone as Baseline, PLUS
         a compact, strongly regularized FinBERT sentiment branch (`Dense(8, tanh, L2=1e-2)`)
         processing the 8 causal FinBERT features (mean score, 3d/5d EMAs, shock delta,
         pos/neg ratios, log volume, has_news). This prevents high-dimensional sentiment
         overfitting and makes the ablation strictly fair (identical price backbone!).
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import balanced_accuracy_score


def set_global_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import tensorflow as tf

        tf.keras.utils.set_random_seed(seed)
    except Exception:
        pass


def build_dual_head_lstm(
    seq_shape: tuple[int, int],
    sent_dim: int | None = None,
    seed: int = 42,
    lr: float = 8e-4,
    l2_reg: float = 1e-3,
    dropout: float = 0.30,
):
    """
    Build the clean, fair-ablation dual-head stacked LSTM:
      - Baseline: 60-day stationary price sequence (60, 12) -> LSTM(64) -> LSTM(32) -> Dual Heads
      - Hybrid  : Identical price LSTM backbone + compact regularized FinBERT sentiment branch
                  (day-t causal FinBERT vector + 5-day sentiment sequence) -> Dual Heads
    100% native Keras layers (zero Lambda layers — Keras 3 safe!).
    """
    import tensorflow as tf
    from tensorflow.keras import layers, losses, models, optimizers, regularizers

    tf.keras.utils.set_random_seed(seed)
    reg = regularizers.l2(l2_reg)
    sent_reg = regularizers.l2(1e-2)

    seq_in = layers.Input(shape=seq_shape, name="price_sequence")
    x = layers.LSTM(64, return_sequences=True, kernel_regularizer=reg, recurrent_regularizer=reg, name="lstm_1")(seq_in)
    x = layers.LayerNormalization(name="ln_1")(x)
    x = layers.Dropout(dropout, name="dropout_1")(x)
    x = layers.LSTM(32, kernel_regularizer=reg, recurrent_regularizer=reg, name="lstm_2")(x)
    x = layers.LayerNormalization(name="ln_2")(x)
    x = layers.Dropout(dropout, name="dropout_2")(x)

    if sent_dim is not None:
        sent_in = layers.Input(shape=(sent_dim,), name="sentiment_snapshot")
        s = layers.Dense(12, activation="tanh", kernel_regularizer=sent_reg, name="sentiment_dense_1")(sent_in)
        s = layers.Dropout(dropout, name="sentiment_dropout")(s)
        s = layers.Dense(8, activation="tanh", kernel_regularizer=sent_reg, name="sentiment_dense_2")(s)
        h = layers.Concatenate(name="price_sentiment_fusion")([x, s])
        inputs = [seq_in, sent_in]
        name = "Hybrid_LSTM_FinBERT"
    else:
        h = x
        inputs = seq_in
        name = "Baseline_LSTM_Only"

    h = layers.Dense(24, activation="relu", kernel_regularizer=reg, name="shared_dense")(h)
    h = layers.Dropout(dropout * 0.5, name="head_dropout")(h)

    # ret_out predicts next-day log return in PERCENTAGE POINTS (e.g. +1.25 = +1.25% log return)
    ret_out = layers.Dense(1, activation="linear", kernel_regularizer=reg, name="ret_out")(h)
    dir_out = layers.Dense(1, activation="sigmoid", kernel_regularizer=reg, name="dir_out")(h)

    model = models.Model(inputs=inputs, outputs={"ret_out": ret_out, "dir_out": dir_out}, name=name)
    model.compile(
        optimizer=optimizers.Adam(learning_rate=lr, clipnorm=1.0),
        loss={
            "ret_out": losses.Huber(delta=2.0),
            "dir_out": losses.BinaryCrossentropy(label_smoothing=0.02),
        },
        loss_weights={"ret_out": 1.0, "dir_out": 0.6},
        metrics={"ret_out": ["mae"], "dir_out": ["accuracy"]},
    )
    return model


def calibrate_threshold_on_val(y_val_true: np.ndarray, p_val: np.ndarray) -> float:
    """Tune decision threshold STRICTLY on validation split to maximize Balanced Accuracy."""
    y_val_true = np.asarray(y_val_true, dtype=int)
    p_val = np.asarray(p_val, dtype=float)
    best_thr, best_bal = 0.5, -1.0
    for thr in np.linspace(0.35, 0.65, 61):
        preds = (p_val >= thr).astype(int)
        up_rate = preds.mean()
        if up_rate < 0.15 or up_rate > 0.85:
            continue
        bal = float(balanced_accuracy_score(y_val_true, preds))
        if bal > best_bal:
            best_bal = bal
            best_thr = float(thr)
    return round(best_thr, 4)


def train_dual_lstm(
    X_tr,
    y_ret_tr,
    y_dir_tr,
    X_va,
    y_ret_va,
    y_dir_va,
    sent_dim: int | None = None,
    epochs: int = 120,
    batch_size: int = 32,
    seed: int = 42,
    save_model_path: str | Path | None = None,
    save_history_path: str | Path | None = None,
    verbose: int = 1,
):
    """Train dual-head LSTM with %-scaled return target & class-balanced direction head."""
    from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

    set_global_seed(seed)
    seq_shape = X_tr[0].shape[1:] if isinstance(X_tr, (tuple, list)) else X_tr.shape[1:]
    model = build_dual_head_lstm(seq_shape=seq_shape, sent_dim=sent_dim, seed=seed)

    # Scale log-returns to percentage points (*100) so Huber loss (~0.8) matches BCE (~0.69)
    y_ret_tr_pct = np.asarray(y_ret_tr, dtype=np.float32) * 100.0
    y_ret_va_pct = np.asarray(y_ret_va, dtype=np.float32) * 100.0

    pos_rate = float(np.mean(y_dir_tr))
    w_up = 0.5 / max(pos_rate, 1e-4)
    w_dn = 0.5 / max(1.0 - pos_rate, 1e-4)
    dir_sw = np.where(y_dir_tr >= 0.5, w_up, w_dn).astype(np.float32)
    ret_sw = np.ones_like(dir_sw, dtype=np.float32)

    cbs = [
        EarlyStopping(monitor="val_loss", patience=15, restore_best_weights=True, verbose=verbose),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=7, min_lr=1e-5, verbose=verbose),
    ]
    history = model.fit(
        X_tr,
        {"ret_out": y_ret_tr_pct, "dir_out": y_dir_tr},
        sample_weight={"ret_out": ret_sw, "dir_out": dir_sw},
        validation_data=(X_va, {"ret_out": y_ret_va_pct, "dir_out": y_dir_va}),
        epochs=epochs,
        batch_size=batch_size,
        shuffle=True,
        callbacks=cbs,
        verbose=verbose,
    )

    val_preds = model.predict(X_va, verbose=0)
    opt_thr = calibrate_threshold_on_val(y_dir_va, val_preds["dir_out"].ravel())

    hist_dict = {k: [float(v) for v in vals] for k, vals in history.history.items()}
    hist_dict["calibrated_threshold"] = opt_thr

    if save_model_path:
        Path(save_model_path).parent.mkdir(parents=True, exist_ok=True)
        model.save(save_model_path)
    if save_history_path:
        Path(save_history_path).parent.mkdir(parents=True, exist_ok=True)
        Path(save_history_path).write_text(json.dumps(hist_dict, indent=2), encoding="utf-8")
    return model, hist_dict, opt_thr


def returns_to_prices(close_t: np.ndarray, pred_log_returns: np.ndarray, is_pct: bool = False) -> np.ndarray:
    """Reconstruct next-day USD closing price from today's close and predicted log return."""
    r = np.asarray(pred_log_returns, dtype=float)
    if is_pct:
        r = r / 100.0
    clipped = np.clip(r, -0.15, 0.15)
    return np.asarray(close_t, dtype=float) * np.exp(clipped)


def train_svr_baseline(
    X_tr_b: np.ndarray,
    y_ret_tr: np.ndarray,
    X_te_b: np.ndarray,
    window_tail: int = 10,
    save_path: str | Path | None = None,
):
    from sklearn.svm import SVR

    svr = SVR(kernel="rbf", C=1.0, epsilon=0.002, gamma="scale")
    svr.fit(X_tr_b[:, -window_tail:, :].reshape(len(X_tr_b), -1), y_ret_tr)
    pred_ret = svr.predict(X_te_b[:, -window_tail:, :].reshape(len(X_te_b), -1))
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(svr, save_path)
    return svr, pred_ret


def train_arima_baseline(
    y_ret_tr: np.ndarray,
    y_ret_va: np.ndarray,
    y_ret_te: np.ndarray,
    save_path: str | Path | None = None,
):
    from statsmodels.tsa.arima.model import ARIMA

    history = np.concatenate([y_ret_tr, y_ret_va]).astype(float)
    fitted = ARIMA(history, order=(1, 0, 1)).fit()
    res = fitted
    preds = np.zeros(len(y_ret_te), dtype=float)
    for i in range(len(y_ret_te)):
        preds[i] = float(res.forecast(steps=1)[0])
        res = res.append([float(y_ret_te[i])], refit=False)
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"order": (1, 0, 1), "params": fitted.params.tolist()}, save_path)
    return fitted, preds
