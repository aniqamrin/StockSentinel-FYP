"""
StockSentinel v2 — Google TimesFM 2.5 Zero-Shot & FinBERT Fusion Benchmark
--------------------------------------------------------------------------
Benchmarks Google Research's Time Series Foundation Model
(`google/timesfm-2.5-200m-pytorch`, 200M params, zero-shot + quantile head)
directly against StockSentinel v2 (Dual-Head LSTM + ProsusAI FinBERT) on the
EXACT SAME 154-session chronological AAPL test window (2019-11-19 -> 2020-06-30).

Evaluates two strictly zero-leakage TimesFM 2.5 variants:
  1. Google TimesFM 2.5 (Zero-Shot): Pure causal rolling 1-step-ahead forecast
     from historical AAPL closing prices up to day t (context <= 512 sessions).
  2. Google TimesFM 2.5 + FinBERT: Residual Ridge fusion trained strictly on
     the preceding 153-day validation window combining TimesFM return signal
     with our 8 causal ProsusAI FinBERT daily sentiment features.

Outputs:
  - results/predictions/AAPL_timesfm_comparison.csv
  - results/timesfm_metrics.json
  - results/timesfm_vs_stocksentinel.png (300 DPI)
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".mpl_cache"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.linear_model import Ridge
from sklearn.metrics import balanced_accuracy_score, mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import RobustScaler

from src.features import SENTIMENT_FEATURES


def _compute_metrics(actual: np.ndarray, prev_close: np.ndarray, pred: np.ndarray) -> dict:
    rmse = float(math.sqrt(mean_squared_error(actual, pred)))
    mae = float(mean_absolute_error(actual, pred))
    mape = float(np.mean(np.abs((actual - pred) / np.maximum(np.abs(actual), 1e-8))) * 100.0)
    r2 = float(r2_score(actual, pred))

    y_true_dir = (actual > prev_close).astype(int)
    y_pred_dir = (pred > prev_close).astype(int)
    dir_acc = float((y_true_dir == y_pred_dir).mean() * 100.0)
    bal_acc = float(balanced_accuracy_score(y_true_dir, y_pred_dir) * 100.0)
    pct_up = float(y_pred_dir.mean() * 100.0)

    # $10,000 Long-Only Paper Trade (10 bps slippage)
    realised_ret = (actual - prev_close) / np.maximum(prev_close, 1e-8)
    pos = y_pred_dir.astype(float)
    prev_pos = np.roll(pos, 1)
    prev_pos[0] = 0.0
    turnover = np.abs(pos - prev_pos)
    strat_ret = pos * realised_ret - turnover * (10.0 / 10000.0)
    eq = 10000.0 * np.cumprod(1.0 + strat_ret)
    run_max = np.maximum.accumulate(np.insert(eq, 0, 10000.0))[1:]
    max_dd = float(np.min((eq / np.maximum(run_max, 1e-9) - 1.0) * 100.0))
    vol = float(np.std(strat_ret, ddof=1))
    sharpe = float((np.mean(strat_ret) / (vol + 1e-9)) * math.sqrt(252.0))

    return {
        "RMSE": round(rmse, 4),
        "MAE": round(mae, 4),
        "MAPE_pct": round(mape, 4),
        "R2": round(r2, 4),
        "DirAcc_pct": round(dir_acc, 2),
        "BalAcc_pct": round(bal_acc, 2),
        "Pct_Up_Pred": round(pct_up, 1),
        "Port_Final_USD": round(float(eq[-1]), 2),
        "Port_Return_pct": round((float(eq[-1]) / 10000.0 - 1.0) * 100.0, 2),
        "Port_Sharpe": round(sharpe, 2),
        "Port_MaxDD_pct": round(max_dd, 2),
    }


def load_timesfm_model():
    import timesfm

    print("[TimesFM] Loading google/timesfm-2.5-200m-pytorch (CPU-safe, torch_compile=False)...", flush=True)
    os.environ["HF_HUB_OFFLINE"] = "1"
    model = timesfm.TimesFM_2p5_200M_torch.from_pretrained(
        "google/timesfm-2.5-200m-pytorch",
        torch_compile=False,
    )
    model.compile(
        timesfm.ForecastConfig(
            max_context=512,
            max_horizon=32,
            normalize_inputs=True,
            use_continuous_quantile_head=True,
            force_flip_invariance=True,
            infer_is_positive=True,
            fix_quantile_crossing=True,
        )
    )
    return model


def batched_rolling_forecast(model, close_series: np.ndarray, target_indices: list[int], max_ctx: int = 512, batch_size: int = 32):
    """
    For each target index `k` (representing day t+1), feed strictly causal prices
    close_series[max(0, k - max_ctx) : k] (ending on Prev_Close at day t).
    """
    preds = np.zeros(len(target_indices), dtype=np.float64)
    q10 = np.zeros(len(target_indices), dtype=np.float64)
    q90 = np.zeros(len(target_indices), dtype=np.float64)

    for start in range(0, len(target_indices), batch_size):
        chunk = target_indices[start : start + batch_size]
        inputs = [close_series[max(0, k - max_ctx) : k].astype(np.float32) for k in chunk]
        point_fc, quant_fc = model.forecast(horizon=1, inputs=inputs)
        point_arr = np.asarray(point_fc, dtype=np.float64)
        quant_arr = np.asarray(quant_fc, dtype=np.float64)

        for j in range(len(chunk)):
            preds[start + j] = float(point_arr[j, 0])
            # TimesFM 2.5 quantile head outputs [mean, q10, q20, ..., q90] -> shape (B, H, 10)
            if quant_arr.ndim == 3 and quant_arr.shape[2] >= 10:
                q10[start + j] = float(quant_arr[j, 0, 1])
                q90[start + j] = float(quant_arr[j, 0, 9])
            elif quant_arr.ndim == 3 and quant_arr.shape[2] >= 2:
                q10[start + j] = float(quant_arr[j, 0, 0])
                q90[start + j] = float(quant_arr[j, 0, -1])
            else:
                q10[start + j] = preds[start + j] * 0.98
                q90[start + j] = preds[start + j] * 1.02

    return preds, q10, q90


def run_benchmark() -> dict:
    t0 = time.time()
    feat_df = pd.read_csv(ROOT / "processed_data" / "AAPL_features.csv", index_col=0, parse_dates=True)
    pred_df = pd.read_csv(ROOT / "results" / "predictions" / "AAPL_test_predictions.csv", index_col=0, parse_dates=True)

    feat_df.index = pd.to_datetime(feat_df.index).normalize()
    pred_df.index = pd.to_datetime(pred_df.index).normalize()

    close_arr = feat_df["Close"].astype(float).to_numpy()
    date_to_pos = {d: i for i, d in enumerate(feat_df.index)}

    # Exact test target positions in feat_df (each row in pred_df is target day t+1)
    test_dates = list(pred_df.index)
    test_positions = [date_to_pos[d] for d in test_dates]

    # Preceding 153 validation positions (strictly before first test date!)
    first_test_pos = test_positions[0]
    val_positions = list(range(max(60, first_test_pos - 153), first_test_pos))
    print(f"[TimesFM] Val sessions: {len(val_positions)} | Test sessions: {len(test_positions)} ({test_dates[0].date()} -> {test_dates[-1].date()})", flush=True)

    # Verify Prev_Close alignment matches 100%
    prev_check = np.array([close_arr[k - 1] for k in test_positions])
    max_diff = float(np.max(np.abs(prev_check - pred_df["Prev_Close"].to_numpy())))
    assert max_diff < 1e-3, f"Prev_Close mismatch: {max_diff}"
    print(f"[PASS] Exact 1-to-1 date & Prev_Close alignment verified (max diff = {max_diff:.6f})", flush=True)

    model = load_timesfm_model()

    print("[TimesFM] Running zero-shot rolling forecasts on Validation (153d) + Test (154d)...", flush=True)
    val_pred, _, _ = batched_rolling_forecast(model, close_arr, val_positions, max_ctx=512, batch_size=32)
    test_pred, test_q10, test_q90 = batched_rolling_forecast(model, close_arr, test_positions, max_ctx=512, batch_size=32)

    # Zero-Leakage TimesFM + FinBERT Residual Fusion (fitted ONLY on Validation window)
    val_prev = np.array([close_arr[k - 1] for k in val_positions])
    val_actual = np.array([close_arr[k] for k in val_positions])
    val_r_actual = 100.0 * np.log(val_actual / val_prev)
    val_r_tfm = 100.0 * np.log(np.maximum(val_pred, 1e-6) / val_prev)
    val_sent = feat_df.iloc[[k - 1 for k in val_positions]][SENTIMENT_FEATURES].to_numpy(dtype=np.float64)

    test_prev = pred_df["Prev_Close"].to_numpy(dtype=np.float64)
    test_actual = pred_df["Actual_Close"].to_numpy(dtype=np.float64)
    test_r_tfm = 100.0 * np.log(np.maximum(test_pred, 1e-6) / test_prev)
    test_sent = feat_df.iloc[[k - 1 for k in test_positions]][SENTIMENT_FEATURES].to_numpy(dtype=np.float64)

    scaler = RobustScaler()
    X_val = np.column_stack([val_r_tfm, scaler.fit_transform(val_sent)])
    X_test = np.column_stack([test_r_tfm, scaler.transform(test_sent)])

    ridge = Ridge(alpha=80.0, random_state=42)
    ridge.fit(X_val, val_r_actual)
    test_r_tfm_hyb = ridge.predict(X_test)
    # Blend conservative residual adjustment onto TimesFM zero-shot return
    test_pred_tfm_finbert = test_prev * np.exp(test_r_tfm_hyb / 100.0)

    # Combine into unified comparison CSV
    comp_df = pred_df.copy()
    comp_df["TimesFM_2p5_ZeroShot"] = np.round(test_pred, 4)
    comp_df["TimesFM_2p5_Q10"] = np.round(test_q10, 4)
    comp_df["TimesFM_2p5_Q90"] = np.round(test_q90, 4)
    comp_df["TimesFM_2p5_Plus_FinBERT"] = np.round(test_pred_tfm_finbert, 4)

    out_csv = ROOT / "results" / "predictions" / "AAPL_timesfm_comparison.csv"
    comp_df.to_csv(out_csv)

    models_map = [
        ("StockSentinel Hybrid (LSTM + FinBERT)", comp_df["LSTM_Plus_FinBERT_Hybrid"].to_numpy()),
        ("Google TimesFM 2.5 (Zero-Shot)", comp_df["TimesFM_2p5_ZeroShot"].to_numpy()),
        ("Google TimesFM 2.5 + FinBERT", comp_df["TimesFM_2p5_Plus_FinBERT"].to_numpy()),
        ("Baseline LSTM-Only", comp_df["LSTM-Only_Baseline"].to_numpy()),
        ("ARIMA (1,0,1) Baseline", comp_df["ARIMA_Baseline"].to_numpy()),
        ("SVR (RBF) Baseline", comp_df["SVR_Baseline"].to_numpy()),
        ("No-Change Benchmark", comp_df["No-Change_Benchmark"].to_numpy()),
    ]

    leaderboard = []
    for name, arr in models_map:
        m = _compute_metrics(test_actual, test_prev, arr)
        leaderboard.append({"Model": name, **m})

    # Paired Wilcoxon test: StockSentinel Hybrid vs Google TimesFM 2.5 Zero-Shot
    err_ss = np.abs(test_actual - comp_df["LSTM_Plus_FinBERT_Hybrid"].to_numpy())
    err_tfm = np.abs(test_actual - comp_df["TimesFM_2p5_ZeroShot"].to_numpy())
    w_stat, w_p = wilcoxon(err_ss, err_tfm)

    # Quantile 80% empirical coverage check
    in_band = float(((test_actual >= test_q10) & (test_actual <= test_q90)).mean() * 100.0)

    payload = {
        "model_id": "google/timesfm-2.5-200m-pytorch",
        "test_start": str(test_dates[0].date()),
        "test_end": str(test_dates[-1].date()),
        "n_test_sessions": len(test_dates),
        "timesfm_q10_q90_coverage_pct": round(in_band, 2),
        "wilcoxon_stocksentinel_vs_timesfm": {"W": round(float(w_stat), 2), "p_value": round(float(w_p), 5)},
        "elapsed_sec": round(time.time() - t0, 2),
        "leaderboard": leaderboard,
    }
    out_json = ROOT / "results" / "timesfm_metrics.json"
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # 300-DPI Comparison Plot
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11.5, 7.2), dpi=300, gridspec_kw={"height_ratios": [2.2, 1.0]})
    fig.patch.set_facecolor("#0a0a0a")
    for ax in (ax1, ax2):
        ax.set_facecolor("#000000")
        ax.tick_params(colors="#d1d5db", labelsize=8.5)
        ax.grid(color="#1f1f1f", lw=0.7)
        for sp in ax.spines.values():
            sp.set_color("#333333")

    ax1.fill_between(comp_df.index, test_q10, test_q90, color="#38bdf8", alpha=0.14, label=f"TimesFM 2.5 P10–P90 Band ({in_band:.1f}% cov.)")
    ax1.plot(comp_df.index, test_actual, color="#ffffff", lw=1.6, label="Actual AAPL Close")
    ax1.plot(comp_df.index, comp_df["LSTM_Plus_FinBERT_Hybrid"], color="#ff9900", lw=1.4, label=f"StockSentinel Hybrid (RMSE ${leaderboard[0]['RMSE']:.4f})")
    ax1.plot(comp_df.index, comp_df["TimesFM_2p5_ZeroShot"], color="#38bdf8", lw=1.2, ls="--", label=f"Google TimesFM 2.5 Zero-Shot (RMSE ${leaderboard[1]['RMSE']:.4f})")
    ax1.plot(comp_df.index, comp_df["TimesFM_2p5_Plus_FinBERT"], color="#00e676", lw=1.1, ls=":", label=f"TimesFM 2.5 + FinBERT (RMSE ${leaderboard[2]['RMSE']:.4f})")
    ax1.set_title("AAPL NEXT-DAY FORECAST: STOCKSENTINEL (LSTM+FINBERT) vs. GOOGLE TIMESFM 2.5 (200M)", color="#ff9900", fontsize=11, fontweight="bold")
    ax1.set_ylabel("AAPL Close (USD)", color="#e5e7eb")
    ax1.yaxis.tick_right()
    ax1.legend(loc="upper left", facecolor="#0a0a0a", edgecolor="#333333", labelcolor="#f2f2f2", fontsize=8.3)

    # Bottom bar chart: MAPE comparison
    names_short = ["StockSentinel\nHybrid", "TimesFM 2.5\nZero-Shot", "TimesFM 2.5\n+ FinBERT", "Baseline\nLSTM-Only", "ARIMA\n(1,0,1)", "SVR\n(RBF)", "No-Change"]
    mapes = [row["MAPE_pct"] for row in leaderboard]
    clrs = ["#ff9900", "#38bdf8", "#00e676", "#94a3b8", "#64748b", "#475569", "#334155"]
    bars = ax2.bar(names_short, mapes, color=clrs, width=0.58)
    for b, v in zip(bars, mapes):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.3f}%", ha="center", va="bottom", color="#f2f2f2", fontsize=8.3, fontweight="bold")
    ax2.set_ylim(min(mapes) - 0.12, max(mapes) + 0.14)
    ax2.set_ylabel("MAPE (%)", color="#e5e7eb")
    ax2.set_title("MEAN ABSOLUTE PERCENTAGE ERROR (MAPE %) — LOWER IS BETTER", color="#ff9900", fontsize=9.8, fontweight="bold")

    plt.tight_layout()
    plt.savefig(ROOT / "results" / "timesfm_vs_stocksentinel.png", dpi=300, facecolor="#0a0a0a")
    plt.close(fig)

    print("\n================ GOOGLE TIMESFM 2.5 vs STOCKSENTINEL LEADERBOARD ================")
    lb_df = pd.DataFrame(leaderboard)
    print(lb_df.to_string(index=False))
    print(f"\nWilcoxon (StockSentinel vs TimesFM 2.5): W={w_stat:.1f}, p={w_p:.5f} | P10-P90 Coverage={in_band:.1f}% | Time={payload['elapsed_sec']}s")
    return payload


if __name__ == "__main__":
    run_benchmark()
