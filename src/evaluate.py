"""
StockSentinel v2 — Comprehensive Price + Direction Evaluation & Thesis Charts
-----------------------------------------------------------------------------
Computes BOTH:
  - Price Forecasting Metrics (Thesis FR7): RMSE (USD), MAE (USD), MAPE (%), R²
  - Directional Classification Metrics (GLM 5.3 + FYP rigor):
      Directional Accuracy (%), Balanced Accuracy (%), F1(Up), ROC-AUC, % Up-Predicted, Confusion Matrix
  - Statistical Significance: Paired Wilcoxon signed-rank test on per-day USD absolute errors
  - Publication-ready 300-DPI figures for Thesis Chapter 4
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score, roc_auc_score


def compute_price_and_dir_metrics(
    actual_close: np.ndarray,
    pred_close: np.ndarray,
    close_t: np.ndarray,
    pred_dir_prob: np.ndarray | None = None,
    threshold: float = 0.5,
) -> dict:
    y_true = np.asarray(actual_close, dtype=float)
    y_pred = np.asarray(pred_close, dtype=float)
    prev = np.asarray(close_t, dtype=float)

    err = y_true - y_pred
    rmse = float(np.sqrt(np.mean(err ** 2)))
    mae = float(np.mean(np.abs(err)))
    mape = float(np.mean(np.abs(err / np.where(y_true == 0, np.nan, y_true))) * 100.0)
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = float(1.0 - np.sum(err ** 2) / ss_tot) if ss_tot > 0 else float("nan")

    y_dir_true = (y_true > prev).astype(int)
    # Compute Directional & Balanced Accuracy directly from the predicted next-day close
    # sign(P_hat_{t+1} - P_t) (i.e. ret_out sign), matching Thesis Section 3.7.2 apples-to-apples!
    y_dir_pred = (y_pred > prev).astype(int)
    if pred_dir_prob is not None:
        probs = np.asarray(pred_dir_prob, dtype=float)
        auc = float(roc_auc_score(y_dir_true, probs)) if len(np.unique(y_dir_true)) > 1 else float("nan")
        y_dh_pred = (probs >= float(threshold)).astype(int)
        dh_dir_acc = round(float(np.mean(y_dh_pred == y_dir_true) * 100.0), 2)
        dh_bal_acc = round(float(balanced_accuracy_score(y_dir_true, y_dh_pred) * 100.0), 2)
        dh_f1_up = round(float(f1_score(y_dir_true, y_dh_pred, zero_division=0)), 4)
        dh_up_share = round(float(np.mean(y_dh_pred) * 100.0), 1)
        dh_cm = confusion_matrix(y_dir_true, y_dh_pred, labels=[0, 1]).tolist()
        dh_thr = round(float(threshold), 4)
    else:
        auc = float("nan")
        dh_dir_acc = None
        dh_bal_acc = None
        dh_f1_up = None
        dh_up_share = None
        dh_cm = None
        dh_thr = None

    dir_acc = float(np.mean(y_dir_pred == y_dir_true) * 100.0)
    bal_acc = float(balanced_accuracy_score(y_dir_true, y_dir_pred) * 100.0)
    f1_up = float(f1_score(y_dir_true, y_dir_pred, zero_division=0))
    up_share = float(np.mean(y_dir_pred) * 100.0)
    cm = confusion_matrix(y_dir_true, y_dir_pred, labels=[0, 1]).tolist()

    return {
        "RMSE": round(rmse, 4),
        "MAE": round(mae, 4),
        "MAPE_pct": round(mape, 4),
        "R2": round(r2, 4),
        "Directional_Accuracy_pct": round(dir_acc, 2),
        "Balanced_Accuracy_pct": round(bal_acc, 2),
        "F1_Up": round(f1_up, 4),
        "ROC_AUC": round(auc, 4) if np.isfinite(auc) else None,
        "Up_Pred_Share_pct": round(up_share, 1),
        "Confusion_Matrix": cm,
        "DirHead_Directional_Accuracy_pct": dh_dir_acc,
        "DirHead_Balanced_Accuracy_pct": dh_bal_acc,
        "DirHead_F1_Up": dh_f1_up,
        "DirHead_Up_Pred_Share_pct": dh_up_share,
        "DirHead_Confusion_Matrix": dh_cm,
        "DirHead_Threshold": dh_thr,
        "N": int(len(y_true)),
    }


def evaluate_all_models(
    target_dates: np.ndarray,
    close_t: np.ndarray,
    actual_close: np.ndarray,
    model_outputs: dict[str, dict],
    results_dir: str | Path = "results",
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """
    `model_outputs` maps model name -> {"pred_close": arr, "dir_prob": arr|None, "threshold": float}.
    """
    rdir = Path(results_dir)
    (rdir / "predictions").mkdir(parents=True, exist_ok=True)

    metrics = {}
    rows = []
    for name, out in model_outputs.items():
        m = compute_price_and_dir_metrics(
            actual_close=actual_close,
            pred_close=out["pred_close"],
            close_t=close_t,
            pred_dir_prob=out.get("dir_prob"),
            threshold=float(out.get("threshold", 0.5)),
        )
        metrics[name] = m
        rows.append(
            {
                "Model": name,
                "RMSE ($)": m["RMSE"],
                "MAE ($)": m["MAE"],
                "MAPE (%)": m["MAPE_pct"],
                "R2": m["R2"],
                "DirAcc (%)": m["Directional_Accuracy_pct"],
                "BalAcc (%)": m["Balanced_Accuracy_pct"],
                "ROC-AUC": m["ROC_AUC"],
                "% Up Pred": m["Up_Pred_Share_pct"],
                "N": m["N"],
            }
        )

    metrics_df = pd.DataFrame(rows)

    ablation = {}
    if "LSTM+FinBERT (Hybrid)" in model_outputs and "LSTM-Only (Baseline)" in model_outputs:
        abs_h = np.abs(actual_close - model_outputs["LSTM+FinBERT (Hybrid)"]["pred_close"])
        abs_b = np.abs(actual_close - model_outputs["LSTM-Only (Baseline)"]["pred_close"])
        try:
            stat, pval = stats.wilcoxon(abs_b, abs_h)
            ablation["wilcoxon_stat"] = round(float(stat), 4)
            ablation["wilcoxon_p_value"] = round(float(pval), 6)
        except Exception as exc:
            ablation["wilcoxon_error"] = str(exc)

        mh, mb = metrics["LSTM+FinBERT (Hybrid)"], metrics["LSTM-Only (Baseline)"]
        ablation["rmse_improvement_usd"] = round(mb["RMSE"] - mh["RMSE"], 4)
        ablation["mae_improvement_usd"] = round(mb["MAE"] - mh["MAE"], 4)
        ablation["dir_acc_gain_pp"] = round(mh["Directional_Accuracy_pct"] - mb["Directional_Accuracy_pct"], 2)
        ablation["bal_acc_gain_pp"] = round(mh["Balanced_Accuracy_pct"] - mb["Balanced_Accuracy_pct"], 2)
        if mh.get("DirHead_Directional_Accuracy_pct") is not None and mb.get("DirHead_Directional_Accuracy_pct") is not None:
            ablation["dirhead_dir_acc_gain_pp"] = round(
                mh["DirHead_Directional_Accuracy_pct"] - mb["DirHead_Directional_Accuracy_pct"], 2
            )
            ablation["dirhead_bal_acc_gain_pp"] = round(
                mh["DirHead_Balanced_Accuracy_pct"] - mb["DirHead_Balanced_Accuracy_pct"], 2
            )
        if mh["ROC_AUC"] is not None and mb["ROC_AUC"] is not None:
            ablation["auc_gain"] = round(mh["ROC_AUC"] - mb["ROC_AUC"], 4)

    payload = {"models": metrics, "ablation_hybrid_vs_baseline": ablation}
    (rdir / "metrics.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    pred_df = pd.DataFrame(
        {
            "Date": pd.to_datetime(target_dates).strftime("%Y-%m-%d"),
            "Prev_Close": np.round(close_t, 4),
            "Actual_Close": np.round(actual_close, 4),
        }
    )
    for name, out in model_outputs.items():
        safe = name.replace(" ", "_").replace("+", "_Plus_").replace("(", "").replace(")", "")
        pred_df[safe] = np.round(out["pred_close"], 4)
    pred_df.to_csv(rdir / "predictions" / "AAPL_test_predictions.csv", index=False)

    save_thesis_figures(target_dates, actual_close, model_outputs, metrics, rdir)
    return metrics_df, pred_df, payload


def save_thesis_figures(
    target_dates: np.ndarray,
    actual_close: np.ndarray,
    model_outputs: dict[str, dict],
    metrics: dict,
    results_dir: Path,
) -> None:
    plt.style.use("seaborn-v0_8-whitegrid")
    dates = pd.to_datetime(target_dates)

    # 1. Actual vs Predicted Test Set
    fig, ax = plt.subplots(figsize=(12, 5.0))
    ax.plot(dates, actual_close, color="#0f172a", lw=2.2, label="Actual AAPL Close")
    styles = {
        "LSTM+FinBERT (Hybrid)": ("#10b981", "-", 1.9),
        "LSTM-Only (Baseline)": ("#3b82f6", "--", 1.5),
        "SVR (Baseline)": ("#f59e0b", ":", 1.3),
        "ARIMA (Baseline)": ("#8b5cf6", "-.", 1.2),
    }
    for name, (col, ls, lw) in styles.items():
        if name in model_outputs:
            ax.plot(dates, model_outputs[name]["pred_close"], color=col, ls=ls, lw=lw, label=name)
    ax.set_title("AAPL Next-Day Closing Price — Actual vs Predicted (Test Set)", fontsize=13, fontweight="bold")
    ax.set_ylabel("Closing Price (USD)")
    ax.legend(frameon=True, facecolor="white")
    fig.tight_layout()
    fig.savefig(results_dir / "AAPL_full_predictions.png", dpi=300)
    plt.close(fig)

    # 2. Confusion Matrices (Baseline LSTM vs Hybrid LSTM+FinBERT)
    if "LSTM-Only (Baseline)" in metrics and "LSTM+FinBERT (Hybrid)" in metrics:
        fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
        for ax, name, cmap in [
            (axes[0], "LSTM-Only (Baseline)", "Blues"),
            (axes[1], "LSTM+FinBERT (Hybrid)", "Greens"),
        ]:
            cm = np.array(metrics[name]["Confusion_Matrix"])
            ax.imshow(cm, cmap=cmap)
            mid_val = (cm.max() + cm.min()) / 2.0
            for (i, j), v in np.ndenumerate(cm):
                ax.text(j, i, str(v), ha="center", va="center", fontsize=13,
                        color="white" if v > mid_val else "#0f172a", fontweight="bold")
            ax.set_xticks([0, 1]); ax.set_xticklabels(["Pred Down", "Pred Up"])
            ax.set_yticks([0, 1]); ax.set_yticklabels(["Actual Down", "Actual Up"])
            ax.set_title(
                f"{name}\nDirAcc: {metrics[name]['Directional_Accuracy_pct']:.2f}% | "
                f"BalAcc: {metrics[name]['Balanced_Accuracy_pct']:.2f}% | AUC: {metrics[name]['ROC_AUC']}"
            )
        fig.tight_layout()
        fig.savefig(results_dir / "confusion_matrices.png", dpi=300)
        plt.close(fig)
