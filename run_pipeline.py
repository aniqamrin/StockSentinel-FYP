"""
StockSentinel v2 — End-to-End Local & Verification Runner
---------------------------------------------------------
Executes the complete StockSentinel v2 pipeline on real AAPL prices + real ProsusAI FinBERT
scored headlines, trains all four thesis models + No-Change benchmark, runs 5-seed robustness,
saves all models/metrics/300-DPI charts, and optionally launches the live Gradio dashboard.

Usage:
  python run_pipeline.py                 # Full train + 5-seed evaluation + charts
  python run_pipeline.py --dashboard     # Also launch live Gradio + Plotly dashboard
  python run_pipeline.py --serve-only    # Load saved models & launch live dashboard immediately
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
_mpl_dir = ROOT / ".mpl_cache"
_keras_dir = _mpl_dir / "keras"
_mpl_dir.mkdir(parents=True, exist_ok=True)
_keras_dir.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(_mpl_dir))
os.environ.setdefault("KERAS_HOME", str(_keras_dir))

import joblib
import numpy as np
import pandas as pd

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data_collection import FinBERTScorer, ensure_project_dirs, fetch_aapl_prices, verify_ohlc_dataframe
from src.evaluate import compute_price_and_dir_metrics, evaluate_all_models
from src.features import (
    SENTIMENT_FEATURES,
    STATIONARY_PRICE_FEATURES,
    align_headlines_cutoff_aware,
    compute_stationary_indicators,
    merge_and_build_sequences,
)
from src.train import (
    returns_to_prices,
    set_global_seed,
    train_arima_baseline,
    train_dual_lstm,
    train_svr_baseline,
)


def load_real_aapl_prices(
    paths: dict[str, Path], start: str = "2015-05-01", end: str = "2024-12-31", offline: bool = False
) -> pd.DataFrame:
    """Load real AAPL OHLCV via cache, yfinance, or embedded real historical snapshot."""
    cache = paths["prices"] / "AAPL_2018_2024.csv"
    if cache.exists() and cache.stat().st_size > 10_000:
        df = pd.read_csv(cache, index_col=0, parse_dates=True)
        df.index = pd.to_datetime(df.index).tz_localize(None).normalize()
        print(f"[prices] Reused cached AAPL prices: {cache} ({len(df):,} sessions)")
        return verify_ohlc_dataframe(df)

    if not offline:
        try:
            df = fetch_aapl_prices("AAPL", start=start, end=end, save_path=cache)
            print(f"[prices] Downloaded live AAPL prices: {df.index.min().date()} -> {df.index.max().date()} ({len(df):,} rows)")
            return df
        except Exception as exc:
            print(f"[prices] Network fetch unavailable ({exc}); decoding embedded real AAPL snapshot...")

    nb_path = ROOT / "notebooks" / "StockSentinel_AAPL_LSTM_FinBERT.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    snap_code = "\n".join(
        "".join(c["source"])
        for c in nb["cells"]
        if c["cell_type"] == "code" and "_EMBEDDED_PRICES_B64" in "".join(c["source"])
    )
    ns: dict = {"pd": pd}
    exec(snap_code, ns)
    df = ns["_embedded_snapshot_df"]("AAPL", start=start, end=end)
    if df is None or len(df) == 0:
        m = pd.read_csv(ROOT / "data" / "aapl_price_sentiment_merged.csv", parse_dates=["date"])
        df = m.set_index("date")[["Open", "High", "Low", "Close", "Volume"]].astype(float)
    df = verify_ohlc_dataframe(df)
    df.to_csv(cache)
    print(f"[prices] Loaded real AAPL snapshot: {df.index.min().date()} -> {df.index.max().date()} ({len(df):,} rows)")
    return df


def run_full_experiment(run_multiseed: bool = True, epochs: int = 120, seed: int = 42, offline: bool = False) -> dict:
    t0 = time.time()
    set_global_seed(seed)
    paths = ensure_project_dirs(ROOT)

    # 1. Load real pre-scored AAPL headlines (1,530 real FinBERT-scored headlines)
    scored_path = ROOT / "data" / "aapl_headlines_scored.csv"
    if not scored_path.exists():
        raise FileNotFoundError(f"Expected {scored_path}")
    scored_df = pd.read_csv(scored_path)
    print(f"[news] Loaded {len(scored_df):,} real FinBERT-scored AAPL headlines from {scored_path.name}")
    news_ts = pd.to_datetime(scored_df["date_east"], errors="coerce", utc=True).dt.tz_localize(None)

    # 2. Load real AAPL prices covering the FULL 2016-2020 news window (zero truncation!)
    merged_v1 = ROOT / "data" / "aapl_price_sentiment_merged.csv"
    if offline and merged_v1.exists():
        m = pd.read_csv(merged_v1, parse_dates=["date"])
        price_win = verify_ohlc_dataframe(
            m.set_index("date")[["Open", "High", "Low", "Close", "Volume"]].astype(float)
        )
        price_win.to_csv(paths["prices"] / "AAPL_2018_2024.csv")
        print(
            f"[prices] Loaded full 2016-2020 real AAPL OHLCV from verified dataset: "
            f"{price_win.index.min().date()} -> {price_win.index.max().date()} ({len(price_win):,} rows)"
        )
    else:
        price_full = load_real_aapl_prices(paths, start="2015-05-01", end="2024-12-31", offline=offline)
        win_start = max(price_full.index.min(), news_ts.min() - pd.Timedelta(days=120))
        win_end = min(price_full.index.max(), news_ts.max() + pd.Timedelta(days=5))
        price_win = price_full.loc[win_start:win_end].copy()

    # 3. Cutoff-aware alignment (recovers weekend & holiday headlines!)
    tdates = pd.DatetimeIndex(price_win.index).normalize()
    naive_days = news_ts.dt.normalize()
    naive_matched = int(naive_days.isin(tdates).sum())
    daily_sent = align_headlines_cutoff_aware(scored_df, price_win.index)
    daily_sent.to_csv(paths["sentiment"] / "AAPL_sentiment.csv")
    total_mapped = int(daily_sent["headline_count"].sum())
    recovered = max(0, total_mapped - naive_matched)
    print(
        f"[align] Mapped {total_mapped:,} headlines to {int(daily_sent['has_news'].sum())} trading days "
        f"(recovered {recovered:,} weekend/holiday headlines dropped in v1!)"
    )

    # 4. Scale-invariant stationary technical indicators + 60-day sequences + train-only RobustScaler
    tech_df = compute_stationary_indicators(price_win)
    bundle = merge_and_build_sequences(
        tech_df=tech_df,
        daily_sent_df=daily_sent,
        lookback=60,
        splits=(0.70, 0.15, 0.15),
        save_dir=paths["processed"],
    )
    print(
        f"[features] Sequences ready | Train={bundle['split_sizes']['train']} "
        f"| Val={bundle['split_sizes']['val']} | Test={bundle['split_sizes']['test']}"
    )
    print(
        f"[features] Test window: {pd.Timestamp(bundle['target_dates_te'][0]).date()} -> "
        f"{pd.Timestamp(bundle['target_dates_te'][-1]).date()} | "
        f"Test UP rate: {bundle['y_dir_te'].mean()*100:.1f}%"
    )

    # 5. Train Baseline LSTM-Only & Hybrid LSTM + FinBERT (seed 42)
    print("\n[train] 1/4 Training Baseline LSTM-Only (12 stationary price features)...")
    base_model, base_hist, base_thr = train_dual_lstm(
        bundle["X_tr_b"], bundle["y_ret_tr"], bundle["y_dir_tr"],
        bundle["X_va_b"], bundle["y_ret_va"], bundle["y_dir_va"],
        sent_dim=None, epochs=epochs, batch_size=32, seed=seed,
        save_model_path=paths["models"] / "AAPL_lstm_only.keras",
        save_history_path=paths["history"] / "AAPL_lstm_only_history.json",
        verbose=0,
    )
    print(f"[train] Baseline done | epochs={len(base_hist['loss'])} | val_thr={base_thr}")

    print("[train] 2/4 Training Hybrid LSTM + FinBERT (exact same price backbone + gated 8-feature FinBERT branch)...")
    hyb_model, hyb_hist, hyb_thr = train_dual_lstm(
        [bundle["X_tr_b"], bundle["S_tr"]], bundle["y_ret_tr"], bundle["y_dir_tr"],
        [bundle["X_va_b"], bundle["S_va"]], bundle["y_ret_va"], bundle["y_dir_va"],
        sent_dim=bundle["S_tr"].shape[1], epochs=epochs, batch_size=32, seed=seed,
        save_model_path=paths["models"] / "AAPL_lstm_sentiment.keras",
        save_history_path=paths["history"] / "AAPL_lstm_sentiment_history.json",
        verbose=0,
    )
    print(f"[train] Hybrid done   | epochs={len(hyb_hist['loss'])} | val_thr={hyb_thr}")

    print("[train] 3/4 Training SVR (RBF) baseline...")
    _, svr_ret = train_svr_baseline(
        bundle["X_tr_b"], bundle["y_ret_tr"], bundle["X_te_b"],
        save_path=paths["models"] / "AAPL_svr.pkl",
    )

    print("[train] 4/4 Training ARIMA(1,0,1) baseline...")
    _, arima_ret = train_arima_baseline(
        bundle["y_ret_tr"], bundle["y_ret_va"], bundle["y_ret_te"],
        save_path=paths["models"] / "AAPL_arima.pkl",
    )

    # 6. Evaluate all models on identical test dates
    out_b = base_model.predict(bundle["X_te_b"], verbose=0)
    out_h = hyb_model.predict([bundle["X_te_b"], bundle["S_te"]], verbose=0)

    model_outputs = {
        "LSTM+FinBERT (Hybrid)": {
            "pred_close": returns_to_prices(bundle["close_t_te"], out_h["ret_out"].ravel(), is_pct=True),
            "dir_prob": out_h["dir_out"].ravel(),
            "threshold": hyb_thr,
        },
        "LSTM-Only (Baseline)": {
            "pred_close": returns_to_prices(bundle["close_t_te"], out_b["ret_out"].ravel(), is_pct=True),
            "dir_prob": out_b["dir_out"].ravel(),
            "threshold": base_thr,
        },
        "SVR (Baseline)": {
            "pred_close": returns_to_prices(bundle["close_t_te"], svr_ret),
            "dir_prob": None,
            "threshold": 0.5,
        },
        "ARIMA (Baseline)": {
            "pred_close": returns_to_prices(bundle["close_t_te"], arima_ret),
            "dir_prob": None,
            "threshold": 0.5,
        },
        "No-Change Benchmark": {
            "pred_close": bundle["close_t_te"],
            "dir_prob": None,
            "threshold": 0.5,
        },
    }

    metrics_df, pred_df, payload = evaluate_all_models(
        target_dates=bundle["target_dates_te"],
        close_t=bundle["close_t_te"],
        actual_close=bundle["actual_close_te"],
        model_outputs=model_outputs,
        results_dir=paths["results"],
    )

    print("\n" + "=" * 106)
    print("STOCKSENTINEL v2 — VERIFIED EXPERIMENTAL RESULTS (IDENTICAL CHRONOLOGICAL TEST SET)")
    print("=" * 106)
    print(metrics_df.to_string(index=False))
    print("-" * 106)
    abl = payload["ablation_hybrid_vs_baseline"]
    print(
        f"Ablation (Hybrid vs Baseline LSTM): "
        f"RMSE Δ={abl.get('rmse_improvement_usd', 0):+.4f} USD | "
        f"DirAcc Δ={abl.get('dir_acc_gain_pp', 0):+.2f} pp | "
        f"BalAcc Δ={abl.get('bal_acc_gain_pp', 0):+.2f} pp | "
        f"AUC Δ={abl.get('auc_gain', 0):+.4f} | "
        f"Wilcoxon p={abl.get('wilcoxon_p_value')}"
    )
    print("=" * 106)

    # 7. Optional 5-seed robustness check
    if run_multiseed:
        print("\n[multiseed] Running 5-seed robustness verification [42, 7, 123, 2024, 555]...")
        seed_rows = []
        for sd in [42, 7, 123, 2024, 555]:
            if sd == seed:
                mb_s = payload["models"]["LSTM-Only (Baseline)"]
                mh_s = payload["models"]["LSTM+FinBERT (Hybrid)"]
            else:
                bm, _, bt = train_dual_lstm(
                    bundle["X_tr_b"], bundle["y_ret_tr"], bundle["y_dir_tr"],
                    bundle["X_va_b"], bundle["y_ret_va"], bundle["y_dir_va"],
                    sent_dim=None, epochs=epochs, batch_size=32, seed=sd, verbose=0,
                )
                hm, _, ht = train_dual_lstm(
                    [bundle["X_tr_b"], bundle["S_tr"]], bundle["y_ret_tr"], bundle["y_dir_tr"],
                    [bundle["X_va_b"], bundle["S_va"]], bundle["y_ret_va"], bundle["y_dir_va"],
                    sent_dim=bundle["S_tr"].shape[1], epochs=epochs, batch_size=32, seed=sd, verbose=0,
                )
                ob = bm.predict(bundle["X_te_b"], verbose=0)
                oh = hm.predict([bundle["X_te_b"], bundle["S_te"]], verbose=0)
                mb_s = compute_price_and_dir_metrics(
                    bundle["actual_close_te"], returns_to_prices(bundle["close_t_te"], ob["ret_out"].ravel(), is_pct=True),
                    bundle["close_t_te"], ob["dir_out"].ravel(), bt,
                )
                mh_s = compute_price_and_dir_metrics(
                    bundle["actual_close_te"], returns_to_prices(bundle["close_t_te"], oh["ret_out"].ravel(), is_pct=True),
                    bundle["close_t_te"], oh["dir_out"].ravel(), ht,
                )
            seed_rows.append({
                "seed": sd,
                "base_rmse": mb_s["RMSE"], "hyb_rmse": mh_s["RMSE"],
                "base_dir_acc": mb_s["Directional_Accuracy_pct"], "hyb_dir_acc": mh_s["Directional_Accuracy_pct"],
                "base_bal_acc": mb_s["Balanced_Accuracy_pct"], "hyb_bal_acc": mh_s["Balanced_Accuracy_pct"],
                "base_auc": mb_s["ROC_AUC"], "hyb_auc": mh_s["ROC_AUC"],
                "base_up_share": mb_s["Up_Pred_Share_pct"], "hyb_up_share": mh_s["Up_Pred_Share_pct"],
            })
            print(
                f"  seed {sd:4d} | RMSE: base=${mb_s['RMSE']:.3f} vs hyb=${mh_s['RMSE']:.3f} | "
                f"DirAcc: base={mb_s['Directional_Accuracy_pct']:.1f}% vs hyb={mh_s['Directional_Accuracy_pct']:.1f}% | "
                f"BalAcc: base={mb_s['Balanced_Accuracy_pct']:.1f}% vs hyb={mh_s['Balanced_Accuracy_pct']:.1f}% | "
                f"AUC: base={mb_s['ROC_AUC']:.4f} vs hyb={mh_s['ROC_AUC']:.4f}"
            )
        ms_df = pd.DataFrame(seed_rows)
        ms_df.to_csv(paths["results"] / "multiseed_robustness.csv", index=False)
        print("\n[multiseed] 5-Seed Summary:")
        print(f"  RMSE   : Baseline ${ms_df['base_rmse'].mean():.3f} ± {ms_df['base_rmse'].std():.3f} | Hybrid ${ms_df['hyb_rmse'].mean():.3f} ± {ms_df['hyb_rmse'].std():.3f}")
        print(f"  DirAcc : Baseline {ms_df['base_dir_acc'].mean():.2f}% ± {ms_df['base_dir_acc'].std():.2f}% | Hybrid {ms_df['hyb_dir_acc'].mean():.2f}% ± {ms_df['hyb_dir_acc'].std():.2f}%")
        print(f"  BalAcc : Baseline {ms_df['base_bal_acc'].mean():.2f}% ± {ms_df['base_bal_acc'].std():.2f}% | Hybrid {ms_df['hyb_bal_acc'].mean():.2f}% ± {ms_df['hyb_bal_acc'].std():.2f}%")
        print(f"  AUC    : Baseline {ms_df['base_auc'].mean():.4f} ± {ms_df['base_auc'].std():.4f} | Hybrid {ms_df['hyb_auc'].mean():.4f} ± {ms_df['hyb_auc'].std():.4f}")

    meta = {
        "recovered_headlines": recovered,
        "base_threshold": base_thr,
        "hybrid_threshold": hyb_thr,
        "runtime_sec": round(time.time() - t0, 1),
    }
    (paths["results"] / "run_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"\n[done] Full StockSentinel v2 run completed in {meta['runtime_sec']}s.")
    return {
        "bundle": bundle,
        "base_model": base_model,
        "hyb_model": hyb_model,
        "hyb_thr": hyb_thr,
        "metrics_df": metrics_df,
        "pred_df": pred_df,
        "payload": payload,
        "pred_csv_path": paths["predictions"] / "AAPL_test_predictions.csv",
        "recovered": recovered,
    }


def serve_saved_dashboard(share: bool = False, open_edge: bool = False) -> None:
    print("[serve] Loading TensorFlow & saved Keras models...", flush=True)
    import tensorflow as tf
    from src.dashboard import launch_dashboard

    paths = ensure_project_dirs(ROOT)
    merged_df = pd.read_csv(paths["processed"] / "AAPL_features.csv", index_col=0, parse_dates=True)
    scalers = joblib.load(paths["processed"] / "AAPL_scaler.pkl")
    base_model = tf.keras.models.load_model(paths["models"] / "AAPL_lstm_only.keras")
    hyb_model = tf.keras.models.load_model(paths["models"] / "AAPL_lstm_sentiment.keras")
    payload = json.loads((paths["results"] / "metrics.json").read_text(encoding="utf-8"))
    meta = json.loads((paths["results"] / "run_meta.json").read_text(encoding="utf-8"))
    pred_csv = paths["predictions"] / "AAPL_test_predictions.csv"
    pred_df = pd.read_csv(pred_csv)

    rows = []
    for name, m in payload["models"].items():
        rows.append({
            "Model": name, "RMSE ($)": m["RMSE"], "MAE ($)": m["MAE"], "MAPE (%)": m["MAPE_pct"],
            "R2": m["R2"], "DirAcc (%)": m["Directional_Accuracy_pct"],
            "BalAcc (%)": m["Balanced_Accuracy_pct"], "ROC-AUC": m["ROC_AUC"],
            "% Up Pred": m["Up_Pred_Share_pct"], "N": m["N"],
        })
    metrics_df = pd.DataFrame(rows)
    print("[serve] Loading cached ProsusAI/finbert...", flush=True)
    finbert = FinBERTScorer("ProsusAI/finbert")
    print("[serve] Starting Bloomberg Terminal Gradio UI on http://127.0.0.1:7860 ...", flush=True)
    launch_dashboard(
        merged_df=merged_df,
        price_scaler=scalers["price_scaler"],
        sent_scaler=scalers["sent_scaler"],
        baseline_model=base_model,
        hybrid_model=hyb_model,
        hybrid_threshold=float(meta["hybrid_threshold"]),
        finbert_scorer=finbert,
        metrics_df=metrics_df,
        pred_df=pred_df,
        metrics_payload=payload,
        pred_csv_path=pred_csv,
        lookback=60,
        recovered_headlines=int(meta.get("recovered_headlines", 0)),
        share=share,
        open_edge=open_edge,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-multiseed", action="store_true")
    ap.add_argument("--offline", action="store_true")
    ap.add_argument("--dashboard", action="store_true")
    ap.add_argument("--serve-only", action="store_true")
    ap.add_argument("--share", action="store_true")
    ap.add_argument("--open-edge", action="store_true")
    args = ap.parse_args()

    if args.serve_only:
        serve_saved_dashboard(share=args.share, open_edge=args.open_edge)
    else:
        res = run_full_experiment(run_multiseed=not args.no_multiseed, offline=args.offline)
        if args.dashboard:
            from src.dashboard import launch_dashboard

            finbert = FinBERTScorer("ProsusAI/finbert")
            launch_dashboard(
                merged_df=res["bundle"]["merged_df"],
                price_scaler=res["bundle"]["price_scaler"],
                sent_scaler=res["bundle"]["sent_scaler"],
                baseline_model=res["base_model"],
                hybrid_model=res["hyb_model"],
                hybrid_threshold=res["hyb_thr"],
                finbert_scorer=finbert,
                metrics_df=res["metrics_df"],
                pred_df=res["pred_df"],
                metrics_payload=res["payload"],
                pred_csv_path=res["pred_csv_path"],
                lookback=60,
                recovered_headlines=res["recovered"],
                share=args.share,
            )
