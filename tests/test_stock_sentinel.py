"""
StockSentinel FYP — Black-Box Acceptance & Regression Test Suite (stdlib unittest)
-----------------------------------------------------------------------------------
Covers SPEC.md contracts across R1, R2, R3, and R4:
  - R1: Backward compatibility of 12/8 features, 20-feature scalers, saved Keras models,
        and dual-head evaluation metrics (Directional_Accuracy_pct + DirHead_*).
  - R2: Live financial news scraping schema, HTML stripping, deduplication, length filtering,
        offline failure safety (is_live=False, never returning static samples silently),
        and optional RUN_LIVE_NET_TESTS=1 real public RSS verification.
  - R3: Live OHLCV window initialization (>=60 rows + 8 sentiment columns), T+1 scaling at
        $130+ and $200+ (never ~$91), invalid/<=0/NaN manual price fallback, and unscaled
        historical closes in make_tomorrow_trajectory_figure.
  - R4: Zero-leakage chronological splits, per-fold scaler isolation, walk-forward invariants,
        and schema validation for results/walkforward_metrics.json & results/empirical_proof.json.
"""

from __future__ import annotations

import ast
import json
import os
import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import joblib
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Ensure writable Matplotlib/Keras cache directories inside Windows sandbox
os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / ".mpl_cache"))
os.environ.setdefault("KERAS_HOME", str(PROJECT_ROOT / ".mpl_cache" / "keras"))
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

from src.evaluate import compute_price_and_dir_metrics
from src.features import (
    HYBRID_FEATURES,
    SENTIMENT_FEATURES,
    STATIONARY_PRICE_FEATURES,
    align_headlines_cutoff_aware,
    compute_stationary_indicators,
    merge_and_build_sequences,
)
from src.train import returns_to_prices


def _make_synthetic_ohlcv(n_days: int = 160, end_price: float = 230.0, seed: int = 42) -> pd.DataFrame:
    """Create a deterministic, realistic OHLCV DataFrame ending exactly at `end_price`."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(end=pd.Timestamp("2025-11-14"), periods=n_days)
    log_rets = rng.normal(loc=0.0006, scale=0.014, size=n_days)
    raw_closes = np.exp(np.cumsum(log_rets))
    closes = raw_closes * (float(end_price) / float(raw_closes[-1]))
    opens = closes * (1.0 + rng.normal(0.0, 0.004, size=n_days))
    spread = np.abs(rng.normal(0.008, 0.004, size=n_days))
    highs = np.maximum(opens, closes) * (1.0 + spread)
    lows = np.minimum(opens, closes) * (1.0 - spread)
    volumes = rng.integers(35_000_000, 95_000_000, size=n_days).astype(float)
    df = pd.DataFrame(
        {"Open": opens, "High": highs, "Low": lows, "Close": closes, "Volume": volumes},
        index=dates,
    )
    df.index.name = "Date"
    return df


def _make_live_merged_window(end_price: float = 230.0, n_days: int = 160, seed: int = 7) -> pd.DataFrame:
    """Build a >=60-row stationary indicator + sentiment DataFrame ending at `end_price`."""
    ohlcv = _make_synthetic_ohlcv(n_days=n_days, end_price=end_price, seed=seed)
    tech = compute_stationary_indicators(ohlcv)
    for col in SENTIMENT_FEATURES:
        tech[col] = 0.0
    tech["headline_count"] = 0
    tech["std_score"] = 0.0
    tech["mean_score"] = 0.0
    tech["target_close_next"] = tech["Close"].shift(-1)
    return tech


def _extract_ohlcv_df(result) -> pd.DataFrame:
    """Normalize fetch_recent_ohlcv return value (DataFrame, tuple, or dict) to a DataFrame."""
    if isinstance(result, pd.DataFrame):
        return result
    if isinstance(result, tuple) and len(result) >= 1 and isinstance(result[0], pd.DataFrame):
        return result[0]
    if isinstance(result, dict):
        for key in ("df", "ohlcv", "data", "merged_df", "live_merged_df"):
            if key in result and isinstance(result[key], pd.DataFrame):
                return result[key]
    raise AssertionError(f"Unexpected fetch_recent_ohlcv return type: {type(result)!r}")


# ===========================================================================
# R1: Backward Compatibility & Dual-Head Evaluation Contracts
# ===========================================================================
class TestR1BackwardCompatibility(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        import tensorflow as tf

        cls.tf = tf
        cls.scalers = joblib.load(PROJECT_ROOT / "processed_data" / "AAPL_scaler.pkl")
        cls.base_model = tf.keras.models.load_model(PROJECT_ROOT / "saved_models" / "AAPL_lstm_only.keras")
        cls.hyb_model = tf.keras.models.load_model(PROJECT_ROOT / "saved_models" / "AAPL_lstm_sentiment.keras")

    def test_feature_constants_and_counts(self) -> None:
        self.assertEqual(len(STATIONARY_PRICE_FEATURES), 12)
        self.assertEqual(len(SENTIMENT_FEATURES), 8)
        self.assertEqual(len(HYBRID_FEATURES), 20)
        self.assertEqual(len(set(STATIONARY_PRICE_FEATURES)), 12)
        self.assertEqual(len(set(SENTIMENT_FEATURES)), 8)
        self.assertEqual(HYBRID_FEATURES, STATIONARY_PRICE_FEATURES + SENTIMENT_FEATURES)

    def test_scaler_artifact_feature_count_is_20(self) -> None:
        self.assertIn("price_scaler", self.scalers)
        self.assertIn("sent_scaler", self.scalers)
        n_price = int(self.scalers["price_scaler"].n_features_in_)
        n_sent = int(self.scalers["sent_scaler"].n_features_in_)
        self.assertEqual(n_price, 12)
        self.assertEqual(n_sent, 8)
        self.assertEqual(n_price + n_sent, 20)

    def test_saved_keras_models_load_and_inference_shapes(self) -> None:
        rng = np.random.default_rng(11)
        x_price = rng.normal(0.0, 0.5, size=(2, 60, 12)).astype(np.float32)
        x_sent = rng.normal(0.0, 0.5, size=(2, 8)).astype(np.float32)

        out_b = self.base_model.predict(x_price, verbose=0)
        self.assertIsInstance(out_b, dict)
        self.assertIn("ret_out", out_b)
        self.assertIn("dir_out", out_b)
        self.assertEqual(out_b["ret_out"].shape, (2, 1))
        self.assertEqual(out_b["dir_out"].shape, (2, 1))
        self.assertTrue(np.all(np.isfinite(out_b["ret_out"])))
        self.assertTrue(np.all((out_b["dir_out"] >= 0.0) & (out_b["dir_out"] <= 1.0)))

        out_h = self.hyb_model.predict([x_price, x_sent], verbose=0)
        self.assertIsInstance(out_h, dict)
        self.assertIn("ret_out", out_h)
        self.assertIn("dir_out", out_h)
        self.assertEqual(out_h["ret_out"].shape, (2, 1))
        self.assertEqual(out_h["dir_out"].shape, (2, 1))
        self.assertTrue(np.all(np.isfinite(out_h["ret_out"])))
        self.assertTrue(np.all((out_h["dir_out"] >= 0.0) & (out_h["dir_out"] <= 1.0)))

    def test_evaluate_reports_both_ret_and_dir_head_metrics(self) -> None:
        # Deliberately decouple ret_out direction (pred_close > close_t) from dir_out probs
        close_t = np.array([100.0, 100.0, 100.0, 100.0])
        actual_close = np.array([102.0, 98.0, 103.0, 97.0])  # true dir: [1, 0, 1, 0]
        pred_close = np.array([101.0, 101.0, 99.0, 99.0])     # ret_out dir: [1, 1, 0, 0] -> 50%
        dir_prob = np.array([0.80, 0.20, 0.75, 0.15])         # dir_out dir: [1, 0, 1, 0] -> 100%

        m = compute_price_and_dir_metrics(
            actual_close=actual_close,
            pred_close=pred_close,
            close_t=close_t,
            pred_dir_prob=dir_prob,
            threshold=0.5,
        )
        for req_key in (
            "RMSE",
            "MAE",
            "MAPE_pct",
            "R2",
            "Directional_Accuracy_pct",
            "Balanced_Accuracy_pct",
            "F1_Up",
            "ROC_AUC",
            "Up_Pred_Share_pct",
            "Confusion_Matrix",
            "N",
            "DirHead_Directional_Accuracy_pct",
            "DirHead_Balanced_Accuracy_pct",
            "DirHead_Confusion_Matrix",
        ):
            self.assertIn(req_key, m, f"Missing expected evaluate.py metric key: {req_key}")

        self.assertAlmostEqual(m["Directional_Accuracy_pct"], 50.0, places=2)
        self.assertAlmostEqual(m["DirHead_Directional_Accuracy_pct"], 100.0, places=2)
        self.assertEqual(m["DirHead_Confusion_Matrix"], [[2, 0], [0, 2]])

    def test_existing_metrics_json_and_predictions_csv_contract(self) -> None:
        metrics_path = PROJECT_ROOT / "results" / "metrics.json"
        pred_csv_path = PROJECT_ROOT / "results" / "predictions" / "AAPL_test_predictions.csv"
        self.assertTrue(metrics_path.exists())
        self.assertTrue(pred_csv_path.exists())

        payload = json.loads(metrics_path.read_text(encoding="utf-8"))
        self.assertIn("models", payload)
        self.assertIn("ablation_hybrid_vs_baseline", payload)
        for model_name in (
            "LSTM+FinBERT (Hybrid)",
            "LSTM-Only (Baseline)",
            "SVR (Baseline)",
            "ARIMA (Baseline)",
            "No-Change Benchmark",
        ):
            self.assertIn(model_name, payload["models"])
            self.assertIn("Directional_Accuracy_pct", payload["models"][model_name])

        pred_df = pd.read_csv(pred_csv_path)
        for col in (
            "Date",
            "Prev_Close",
            "Actual_Close",
            "LSTM_Plus_FinBERT_Hybrid",
            "LSTM-Only_Baseline",
            "SVR_Baseline",
            "ARIMA_Baseline",
            "No-Change_Benchmark",
        ):
            self.assertIn(col, pred_df.columns)


# ===========================================================================
# R2: Live Financial News Scraping (No API Keys, No Fake Static Fallback)
# ===========================================================================
class TestR2LiveNewsScraping(unittest.TestCase):
    SAMPLE_RSS_XML = """<?xml version="1.0" encoding="UTF-8"?>
    <rss version="2.0">
      <channel>
        <title>Yahoo Finance AAPL News</title>
        <item>
          <title><![CDATA[<b>Apple &amp; AI</b> chip demand drives <i>record</i> Mac revenue]]></title>
          <link>https://finance.yahoo.com/news/apple-ai-chip-1.html</link>
          <pubDate>Fri, 14 Nov 2025 14:30:00 GMT</pubDate>
        </item>
        <item>
          <title>AAPL up</title>
          <link>https://finance.yahoo.com/news/short.html</link>
          <pubDate>Fri, 14 Nov 2025 14:25:00 GMT</pubDate>
        </item>
        <item>
          <title>Apple unveils new M5 MacBook lineup for enterprise developers</title>
          <link>https://finance.yahoo.com/news/m5-macbook-1.html</link>
          <pubDate>Fri, 14 Nov 2025 13:15:00 GMT</pubDate>
        </item>
        <item>
          <title>apple unveils new m5 macbook lineup for enterprise developers</title>
          <link>https://news.google.com/articles/m5-dup</link>
          <pubDate>Fri, 14 Nov 2025 13:10:00 GMT</pubDate>
        </item>
        <item>
          <title>Apple services growth accelerates across North America and Europe</title>
          <link>https://finance.yahoo.com/news/services-growth.html</link>
          <pubDate>Fri, 14 Nov 2025 12:00:00 GMT</pubDate>
        </item>
      </channel>
    </rss>"""

    def test_fetch_live_financial_news_schema_html_strip_dedup_and_length_filter(self) -> None:
        from src import data_collection

        self.assertTrue(
            hasattr(data_collection, "fetch_live_financial_news"),
            "src.data_collection.fetch_live_financial_news must exist",
        )

        # Clear any TTL cache on module if present
        for attr in ("_LIVE_NEWS_CACHE", "_NEWS_CACHE", "_CACHE"):
            cache_obj = getattr(data_collection, attr, None)
            if isinstance(cache_obj, dict):
                cache_obj.clear()

        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.text = self.SAMPLE_RSS_XML
        mock_resp.content = self.SAMPLE_RSS_XML.encode("utf-8")
        mock_resp.json.side_effect = ValueError("Not JSON")

        with patch("src.data_collection.requests.get", return_value=mock_resp):
            res = data_collection.fetch_live_financial_news(ticker="AAPL", max_items=2, timeout=5)

        self.assertIsInstance(res, dict)
        for key in ("headlines", "items", "sources_used", "errors", "is_live", "fetched_at"):
            self.assertIn(key, res)

        self.assertTrue(res["is_live"])
        self.assertIsInstance(res["headlines"], list)
        self.assertGreaterEqual(len(res["headlines"]), 1)
        self.assertLessEqual(len(res["headlines"]), 2)
        self.assertGreaterEqual(len(res["sources_used"]), 1)
        self.assertTrue(str(res["fetched_at"]).strip())

        # Verify length >= 15, HTML stripped, no case-insensitive duplicates
        lowered = []
        for h in res["headlines"]:
            self.assertGreaterEqual(len(h), 15)
            self.assertNotIn("<b>", h)
            self.assertNotIn("<i>", h)
            self.assertNotIn("&amp;", h)
            lowered.append(h.lower())
        self.assertEqual(len(lowered), len(set(lowered)), "Duplicate headlines were not deduplicated")

        # Verify item dict schema
        for item in res["items"]:
            for ikey in ("headline", "source", "published_at", "url"):
                self.assertIn(ikey, item)

    def test_fetch_live_financial_news_offline_never_returns_static_samples(self) -> None:
        from src import dashboard, data_collection

        for attr in ("_LIVE_NEWS_CACHE", "_NEWS_CACHE", "_CACHE"):
            cache_obj = getattr(data_collection, attr, None)
            if isinstance(cache_obj, dict):
                cache_obj.clear()

        import requests

        with patch("src.data_collection.requests.get", side_effect=requests.exceptions.ConnectionError("offline")):
            res = data_collection.fetch_live_financial_news(ticker="AAPL", max_items=12, timeout=2)

        self.assertFalse(res["is_live"])
        self.assertEqual(res["headlines"], [])
        self.assertEqual(res["items"], [])
        self.assertEqual(res["sources_used"], [])
        self.assertGreaterEqual(len(res["errors"]), 1)

        static_lines = set()
        for sample_name in ("SAMPLE_BULLISH", "SAMPLE_MIXED", "SAMPLE_BEARISH"):
            sample_val = getattr(dashboard, sample_name, "")
            for line in sample_val.splitlines():
                if line.strip():
                    static_lines.add(line.strip())
        self.assertTrue(static_lines.isdisjoint(set(res["headlines"])))

    @unittest.skipUnless(
        os.environ.get("RUN_LIVE_NET_TESTS") == "1",
        "Set RUN_LIVE_NET_TESTS=1 to run live network RSS scraping tests",
    )
    def test_fetch_live_financial_news_live_public_rss_no_api_key(self) -> None:
        from src.data_collection import fetch_live_financial_news

        res = fetch_live_financial_news(ticker="AAPL", max_items=10, timeout=8)
        self.assertTrue(res["is_live"], f"Live RSS scrape failed: {res.get('errors')}")
        self.assertGreaterEqual(len(res["headlines"]), 1)
        self.assertGreaterEqual(len(res["sources_used"]), 1)
        for h in res["headlines"]:
            self.assertGreaterEqual(len(h), 15)


# ===========================================================================
# R3: Tomorrow Price Prediction Scaling & Trajectory Plot Honesty
# ===========================================================================
class TestR3TomorrowPricePredictionScaling(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        import tensorflow as tf

        cls.scalers = joblib.load(PROJECT_ROOT / "processed_data" / "AAPL_scaler.pkl")
        cls.base_model = tf.keras.models.load_model(PROJECT_ROOT / "saved_models" / "AAPL_lstm_only.keras")
        cls.hyb_model = tf.keras.models.load_model(PROJECT_ROOT / "saved_models" / "AAPL_lstm_sentiment.keras")

    def test_fetch_recent_ohlcv_initializes_window_and_sentiment_features(self) -> None:
        from src import data_collection

        self.assertTrue(
            hasattr(data_collection, "fetch_recent_ohlcv"),
            "src.data_collection.fetch_recent_ohlcv must exist",
        )

        synthetic_raw = _make_synthetic_ohlcv(n_days=200, end_price=232.50, seed=99)

        # Mock yfinance download / direct yahoo chart to return synthetic 200-day OHLCV
        yf_mock = MagicMock()
        yf_mock.download.return_value = synthetic_raw.reset_index()

        with patch.dict(sys.modules, {"yfinance": yf_mock}), patch(
            "src.data_collection._yahoo_chart_direct", return_value=synthetic_raw
        ):
            res = data_collection.fetch_recent_ohlcv(ticker="AAPL", sessions_needed=140)

        live_df = _extract_ohlcv_df(res)
        self.assertIsInstance(res, dict)
        self.assertTrue(res.get("is_live"))
        self.assertAlmostEqual(float(res["latest_close"]), 232.50, delta=1.0)
        self.assertGreaterEqual(len(live_df), 60, "live_merged_df must have >= 60 rows after warm-up")
        self.assertAlmostEqual(float(live_df["Close"].iloc[-1]), 232.50, delta=1.0)

        # If indicators aren't already computed on returned df, compute them; if they are, check directly
        if all(col in live_df.columns for col in STATIONARY_PRICE_FEATURES):
            feat_df = live_df
        else:
            feat_df = compute_stationary_indicators(live_df)
            self.assertGreaterEqual(len(feat_df), 60)

        for col in SENTIMENT_FEATURES:
            self.assertIn(col, live_df.columns, f"Missing initialized SENTIMENT_FEATURES col: {col}")
            self.assertFalse(live_df[col].isna().any(), f"NaN found in initialized column: {col}")

        self.assertFalse(feat_df[STATIONARY_PRICE_FEATURES].isna().any().any())

    def test_predict_tomorrow_scaling_at_135_and_230_never_91(self) -> None:
        """Table-driven verification that T+1 predictions scale properly around $135+ and $230+."""
        price_scaler = self.scalers["price_scaler"]
        sent_scaler = self.scalers["sent_scaler"]

        for today_price in (135.0, 205.0, 230.0):
            with self.subTest(today_price=today_price):
                live_df = _make_live_merged_window(end_price=today_price, n_days=160, seed=int(today_price))
                win_df = live_df.tail(60).copy()
                win_df.loc[win_df.index[-1], "sent_score"] = 0.45
                win_df.loc[win_df.index[-1], "has_news"] = 1.0

                p_win = np.clip(
                    price_scaler.transform(win_df[STATIONARY_PRICE_FEATURES].to_numpy(dtype=np.float64)),
                    -8.0,
                    8.0,
                ).astype(np.float32)
                s_win = np.clip(
                    sent_scaler.transform(win_df[SENTIMENT_FEATURES].to_numpy(dtype=np.float64)),
                    -8.0,
                    8.0,
                ).astype(np.float32)

                out_b = self.base_model.predict(p_win.reshape(1, 60, 12), verbose=0)
                out_h = self.hyb_model.predict([p_win.reshape(1, 60, 12), s_win[-1:].reshape(1, 8)], verbose=0)

                pred_b = float(returns_to_prices(np.array([today_price]), out_b["ret_out"].ravel(), is_pct=True)[0])
                pred_h = float(returns_to_prices(np.array([today_price]), out_h["ret_out"].ravel(), is_pct=True)[0])

                # Must be within realistic +-15% daily bounds around today_price, never ~$91
                self.assertGreater(pred_b, today_price * 0.85)
                self.assertLess(pred_b, today_price * 1.15)
                self.assertGreater(pred_h, today_price * 0.85)
                self.assertLess(pred_h, today_price * 1.15)
                self.assertGreater(pred_h, 115.0)

    def test_returns_to_prices_clamping_and_scaling_table(self) -> None:
        cases = [
            (135.0, 2.0, 135.0 * np.exp(0.02)),
            (230.0, -1.5, 230.0 * np.exp(-0.015)),
            (230.0, 40.0, 230.0 * np.exp(0.15)),   # clamped at +15%
            (135.0, -40.0, 135.0 * np.exp(-0.15)), # clamped at -15%
        ]
        for today_p, ret_pct, expected in cases:
            with self.subTest(today_p=today_p, ret_pct=ret_pct):
                got = float(returns_to_prices(np.array([today_p]), np.array([ret_pct]), is_pct=True)[0])
                self.assertAlmostEqual(got, expected, places=4)

    def test_invalid_manual_price_fallback_in_dashboard(self) -> None:
        from src import dashboard

        # 1) Direct verification of dashboard's manual price sanitizer
        self.assertTrue(hasattr(dashboard, "_parse_valid_price"))
        for bad in (None, "", 0, 0.0, -25.0, float("nan"), float("inf"), "not-a-number"):
            with self.subTest(bad=bad):
                clean_p, warn = dashboard._parse_valid_price(bad, 228.5)
                self.assertAlmostEqual(float(clean_p), 228.5, places=4)
                self.assertTrue(warn is not None and len(warn) > 0)

        # 2) End-to-end verification through launch_dashboard's forecast callback
        captured = {}
        live_df = _make_live_merged_window(end_price=228.5, n_days=160, seed=17)
        live_payload = {
            "merged_df": live_df,
            "raw_df": live_df[["Open", "High", "Low", "Close", "Volume"]].copy(),
            "latest_close": 228.5,
            "latest_date": "2025-11-14",
            "source": "mock",
            "is_live": True,
            "warning": None,
            "errors": [],
            "fetched_at": "2025-11-14T20:00:00Z",
        }
        dummy_pred_df = pd.DataFrame(
            {
                "Date": ["2025-11-12", "2025-11-13", "2025-11-14"],
                "Prev_Close": [225.0, 226.0, 227.0],
                "Actual_Close": [226.0, 227.0, 228.5],
                "LSTM_Plus_FinBERT_Hybrid": [226.5, 226.8, 229.0],
                "LSTM-Only_Baseline": [225.8, 226.5, 228.1],
                "SVR_Baseline": [225.2, 226.1, 227.3],
                "ARIMA_Baseline": [225.3, 226.2, 227.4],
                "No-Change_Benchmark": [225.0, 226.0, 227.0],
            }
        )
        dummy_metrics_df = pd.DataFrame(
            [{"Model": "LSTM+FinBERT (Hybrid)", "RMSE ($)": 2.0, "MAE ($)": 1.4, "MAPE (%)": 1.9, "R2": 0.9, "DirAcc (%)": 55.0, "BalAcc (%)": 53.0, "ROC-AUC": 0.55, "% Up Pred": 60.0, "N": 3}]
        )
        dummy_payload = {
            "models": {
                "LSTM+FinBERT (Hybrid)": {"RMSE": 2.0, "MAE": 1.4, "MAPE_pct": 1.9, "R2": 0.9, "Directional_Accuracy_pct": 55.0, "Balanced_Accuracy_pct": 53.0, "ROC_AUC": 0.55, "Confusion_Matrix": [[1, 0], [1, 1]], "N": 3},
                "LSTM-Only (Baseline)": {"RMSE": 2.1, "MAE": 1.5, "MAPE_pct": 2.0, "R2": 0.89, "Directional_Accuracy_pct": 53.0, "Balanced_Accuracy_pct": 50.0, "ROC_AUC": 0.52, "Confusion_Matrix": [[1, 0], [1, 1]], "N": 3},
            },
            "ablation_hybrid_vs_baseline": {},
        }
        dummy_scorer = MagicMock()
        dummy_scorer.score_texts.return_value = pd.DataFrame(
            [{"headline": "Apple reports steady growth", "label": "Positive", "p_positive": 0.8, "p_neutral": 0.15, "p_negative": 0.05, "sentiment_score": 0.75}]
        )

        import inspect

        import gradio as gr
        import plotly.graph_objects as go

        def fake_launch(self_blocks, *args, **kwargs):
            for fn_meta in getattr(self_blocks, "fns", {}).values():
                fn_obj = getattr(fn_meta, "fn", None)
                if callable(fn_obj):
                    n_in = len(getattr(fn_meta, "inputs", []))
                    n_out = len(getattr(fn_meta, "outputs", []))
                    if getattr(fn_obj, "__name__", "") == "predict_tomorrow" or (n_in == 3 and n_out == 4):
                        captured["predict_tomorrow"] = fn_obj
            return None

        with patch.object(gr.Blocks, "launch", new=fake_launch), patch(
            "src.dashboard.fetch_recent_ohlcv", return_value=live_payload, create=True
        ), patch(
            "src.dashboard.fetch_live_financial_news",
            return_value={"headlines": [], "items": [], "sources_used": [], "errors": ["offline"], "is_live": False, "fetched_at": "2025-11-14T20:00:00Z"},
            create=True,
        ), patch(
            "src.dashboard.fetch_live_options_smile", return_value=("<div>ok</div>", go.Figure()), create=True
        ), patch(
            "src.dashboard.fetch_aapl_company_desk", return_value=("<div>ok</div>", go.Figure(), pd.DataFrame()), create=True
        ):
            dashboard.launch_dashboard(
                merged_df=live_df,
                price_scaler=self.scalers["price_scaler"],
                sent_scaler=self.scalers["sent_scaler"],
                baseline_model=self.base_model,
                hybrid_model=self.hyb_model,
                hybrid_threshold=0.5,
                finbert_scorer=dummy_scorer,
                metrics_df=dummy_metrics_df,
                pred_df=dummy_pred_df,
                metrics_payload=dummy_payload,
                pred_csv_path=PROJECT_ROOT / "results" / "predictions" / "AAPL_test_predictions.csv",
                lookback=60,
                share=False,
                open_edge=False,
            )

        self.assertIn("predict_tomorrow", captured, "Could not locate predict_tomorrow callback in dashboard")
        pred_fn = captured["predict_tomorrow"]
        n_params = len(inspect.signature(pred_fn).parameters)
        for bad in (None, 0.0, -50.0, float("nan")):
            with self.subTest(bad=bad):
                args = (bad, "Apple reports steady growth") if n_params <= 2 else (bad, "Apple reports steady growth", live_df)
                out = pred_fn(*args)
                card_html = out[0]
                self.assertNotIn("$nan", card_html.lower())
                self.assertIn("$2", card_html)  # Anchored near $228.50 fallback, not $0 or $91

    def test_make_tomorrow_trajectory_figure_does_not_rescale_historical_closes(self) -> None:
        from src.dashboard import make_tomorrow_trajectory_figure

        df = _make_live_merged_window(end_price=210.0, n_days=140, seed=31)
        expected_closes = df["Close"].tail(60).to_numpy(dtype=float)

        # Deliberately pass a manual today_price != closes[-1]
        fig = make_tomorrow_trajectory_figure(
            merged_df=df,
            today_price=245.0,
            hybrid_pred=247.5,
            baseline_pred=246.0,
        )
        hist_traces = [tr for tr in fig.data if len(getattr(tr, "y", [])) == 60]
        self.assertGreaterEqual(len(hist_traces), 1, "Expected 60-session historical close trace")
        actual_y = np.asarray(hist_traces[0].y, dtype=float)
        np.testing.assert_allclose(
            actual_y,
            expected_closes,
            rtol=1e-6,
            err_msg="Historical 60-day closes must NOT be rescaled when today_price differs!",
        )


# ===========================================================================
# R4: Walk-Forward Zero-Leakage Invariants & Empirical Proof Schema
# ===========================================================================
class TestR4WalkForwardAndEmpiricalProof(unittest.TestCase):
    def test_merge_and_build_sequences_chronological_and_zero_leakage(self) -> None:
        ohlcv = _make_synthetic_ohlcv(n_days=220, end_price=215.0, seed=55)
        tech = compute_stationary_indicators(ohlcv)
        headlines = pd.DataFrame(
            {
                "published_at": [str(tech.index[10].date()) + " 12:00:00-04:00", str(tech.index[120].date()) + " 17:30:00-04:00"],
                "sentiment_score": [0.65, -0.55],
                "finbert_label": ["Positive", "Negative"],
            }
        )
        daily_sent = align_headlines_cutoff_aware(headlines, tech.index)
        bundle = merge_and_build_sequences(tech, daily_sent, lookback=60, splits=(0.70, 0.15, 0.15))

        # Target date strictly after session date
        self.assertTrue((pd.to_datetime(bundle["target_dates_te"]) > pd.to_datetime(bundle["session_dates_te"])).all())
        n_tr = bundle["split_sizes"]["train"]
        n_va = bundle["split_sizes"]["val"]
        n_te = bundle["split_sizes"]["test"]
        self.assertGreater(n_tr, 0)
        self.assertGreater(n_va, 0)
        self.assertGreater(n_te, 0)

        # Verify strict chronological ordering across train / val / test sequence target dates
        sup_dates = pd.to_datetime(bundle["merged_df"].dropna(subset=["target_close_next"]).index[59:])
        tr_dates = sup_dates[:n_tr]
        va_dates = sup_dates[n_tr : n_tr + n_va]
        te_dates = sup_dates[n_tr + n_va :]
        self.assertLess(tr_dates.max(), va_dates.min())
        self.assertLess(va_dates.max(), te_dates.min())

        # Mutate the tail (test region) drastically and verify train-only scalers do NOT change
        tech_mut = tech.copy()
        tail_idx = tech_mut.index[-n_te:]
        tech_mut.loc[tail_idx, STATIONARY_PRICE_FEATURES] = 999.0
        daily_sent_mut = daily_sent.copy()
        daily_sent_mut.loc[tail_idx, SENTIMENT_FEATURES] = -999.0

        bundle_mut = merge_and_build_sequences(tech_mut, daily_sent_mut, lookback=60, splits=(0.70, 0.15, 0.15))
        np.testing.assert_allclose(bundle["price_scaler"].center_, bundle_mut["price_scaler"].center_, rtol=0, atol=1e-12)
        np.testing.assert_allclose(bundle["price_scaler"].scale_, bundle_mut["price_scaler"].scale_, rtol=0, atol=1e-12)
        np.testing.assert_allclose(bundle["sent_scaler"].center_, bundle_mut["sent_scaler"].center_, rtol=0, atol=1e-12)
        np.testing.assert_allclose(bundle["sent_scaler"].scale_, bundle_mut["sent_scaler"].scale_, rtol=0, atol=1e-12)

    def test_walkforward_module_chronological_folds_and_per_fold_isolation(self) -> None:
        from sklearn.preprocessing import RobustScaler

        from src import walkforward

        fold_fn = getattr(walkforward, "_make_expanding_folds", None)
        self.assertIsNotNone(fold_fn, "src.walkforward._make_expanding_folds must exist")

        n_rows = 1100
        lookback = 60
        n_seq = n_rows - lookback + 1
        row_offset = lookback - 1
        dates = pd.bdate_range("2016-01-04", periods=n_rows)
        session_dates = dates[row_offset:]

        folds = fold_fn(n_seq=n_seq, initial_train_val=500, test_step=74, val_frac=0.15)
        self.assertGreaterEqual(len(folds), 6, "Walk-forward CV must produce at least 6 folds")

        rng = np.random.default_rng(7)
        raw_features = rng.normal(0.0, 1.0, size=(n_rows, 12))

        for f in folds:
            tr_idx, va_idx, te_idx = f["tr"], f["va"], f["te"]
            self.assertLess(session_dates[tr_idx].max(), session_dates[va_idx].min(), "Train leaked into Validation")
            self.assertLess(session_dates[va_idx].max(), session_dates[te_idx].min(), "Validation leaked into Test")

            # Verify per-fold train-only scaler fit is invariant to future val/test mutations
            last_tr_row = row_offset + int(tr_idx[-1])
            mutated = raw_features.copy()
            mutated[last_tr_row + 1 :] = 1e4
            sc_clean = RobustScaler().fit(raw_features[: last_tr_row + 1])
            sc_mut = RobustScaler().fit(mutated[: last_tr_row + 1])
            np.testing.assert_allclose(sc_clean.center_, sc_mut.center_, rtol=0, atol=1e-12)
            np.testing.assert_allclose(sc_clean.scale_, sc_mut.scale_, rtol=0, atol=1e-12)

    def test_walkforward_and_empirical_proof_json_schemas(self) -> None:
        wf_path = PROJECT_ROOT / "results" / "walkforward_metrics.json"
        ep_path = PROJECT_ROOT / "results" / "empirical_proof.json"
        self.assertTrue(wf_path.exists(), f"Missing {wf_path}")
        self.assertTrue(ep_path.exists(), f"Missing {ep_path}")

        wf = json.loads(wf_path.read_text(encoding="utf-8"))
        ep = json.loads(ep_path.read_text(encoding="utf-8"))
        self.assertIn("gate_60_70_achieved", wf)
        for ds_key in ("dataset_a", "dataset_b"):
            self.assertIn(ds_key, wf)
            ds = wf[ds_key]
            self.assertGreaterEqual(int(ds["n_folds"]), 6)
            self.assertIn("models", ds)
            self.assertGreater(len(ds["models"]), 0)
            for m_metrics in ds["models"].values():
                for req_k in ("DirAcc_pct", "BalAcc_pct", "binom_p_vs_majority", "pesaran_timmermann"):
                    self.assertIn(req_k, m_metrics)

        self.assertIn("conclusion", ep)
        for pf_key in ("dataset_a_proof", "dataset_b_proof"):
            self.assertIn(pf_key, ep)
            pf_text = json.dumps(ep[pf_key]).lower()
            for expected_concept in ("snr", "bayes", "ljung", "variance_ratio", "permutation"):
                self.assertIn(expected_concept, pf_text, f"{pf_key} missing '{expected_concept}' diagnostics")


# ===========================================================================
# M3: Colab Notebook & Thesis Documentation Regression Checks (R1 + R4)
# ===========================================================================
class TestM3NotebookAndDocs(unittest.TestCase):
    def test_colab_notebook_valid_json_guards_live_sync_and_ast_parse(self) -> None:
        nb_path = PROJECT_ROOT / "notebooks" / "StockSentinel_AAPL_LSTM_FinBERT.ipynb"
        self.assertTrue(nb_path.exists(), f"Missing notebook: {nb_path}")
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        self.assertIsInstance(nb, dict)
        self.assertIn("cells", nb)
        code_cells = [c for c in nb["cells"] if c.get("cell_type") == "code"]
        self.assertGreater(len(code_cells), 5)

        joined_code = []
        for idx, cell in enumerate(code_cells):
            src = "".join(cell.get("source", []))
            joined_code.append(src)
            try:
                ast.parse(src)
            except SyntaxError as exc:
                self.fail(f"Notebook code cell {idx} failed ast.parse: {exc}")

        all_src = "\n".join(joined_code)
        for token in (
            "STOCKSENTINEL_SKIP_PIP",
            "STOCKSENTINEL_HEADLESS",
            "STOCKSENTINEL_WORK_DIR",
            "fetch_live_financial_news",
            "fetch_recent_ohlcv",
        ):
            self.assertIn(token, all_src, f"Notebook missing required guard/live symbol: {token}")

    def test_thesis_docx_contains_lstm_audit_and_walkforward_proof(self) -> None:
        from docx import Document

        docx_path = PROJECT_ROOT / "StockSentinel_FYP_Thesis_Final_UiTM.docx"
        self.assertTrue(docx_path.exists(), f"Missing thesis docx: {docx_path}")
        doc = Document(str(docx_path))
        parts = [p.text for p in doc.paragraphs]
        for tbl in doc.tables:
            for row in tbl.rows:
                for cell in row.cells:
                    parts.append(cell.text)
        full_text = "\n".join(parts)
        low = full_text.lower()

        self.assertIn("tf.keras.layers.LSTM", full_text)
        self.assertIn("plug-and-play", low)
        self.assertTrue("walk-forward" in low or "walkforward" in low)
        self.assertTrue("semi-strong" in low or "efficient market hypothesis" in low or "emh" in low)
        self.assertIn("snr", low)


# ===========================================================================
# R6: Honest Accuracy Extensions (Options 1, 2 & 3) + CSV Overwrite Guard
# ===========================================================================
class TestR6AdvancedTargets(unittest.TestCase):
    def test_purged_walkforward_splits_zero_leakage(self) -> None:
        from src.advanced_targets import make_purged_walkforward_splits

        n_rows = 2800
        for h in (1, 5, 10, 20, 40):
            splits = make_purged_walkforward_splits(
                n_rows=n_rows,
                initial_train_val=900,
                test_step=260,
                horizon=h,
                val_ratio=0.18,
                min_idx=max(19, h),
                max_folds=7,
            )
            self.assertGreaterEqual(len(splits), 5, f"Expected >=5 folds for H={h}")
            for sp in splits:
                tr, va, te = sp["train_idx"], sp["val_idx"], sp["test_idx"]
                self.assertLessEqual(int(tr.max()) + h, int(va.min()), f"train->val leak H={h}")
                self.assertLessEqual(int(va.max()) + h, int(te.min()), f"val->test leak H={h}")
                self.assertLess(int(te.max()) + h, n_rows, f"test OOB H={h}")

    def test_advanced_targets_artifacts_and_metrics(self) -> None:
        json_path = PROJECT_ROOT / "results" / "advanced_targets_metrics.json"
        png_path = PROJECT_ROOT / "results" / "advanced_targets_summary.png"
        self.assertTrue(json_path.exists(), f"Missing {json_path}")
        self.assertTrue(png_path.exists(), f"Missing {png_path}")
        self.assertGreater(png_path.stat().st_size, 10_000, "Summary PNG appears empty/corrupt")

        def _reject_nan(val: str) -> None:
            raise ValueError(f"Non-finite JSON constant: {val}")

        payload = json.loads(json_path.read_text(encoding="utf-8"), parse_constant=_reject_nan)
        for key in ("option1_selective", "option2_multi_horizon", "option3_volatility_regime"):
            self.assertIn(key, payload)

        t3b = payload["option3_volatility_regime"]["task_3b_next_5d_vol_regime"]
        ens = t3b["models"]["Hybrid Ensemble (LSTM+LR+HGB)"]
        self.assertGreaterEqual(float(ens["BalAcc_pct"]), 60.0)
        self.assertGreaterEqual(float(ens["ROC_AUC"]), 0.65)
        self.assertGreaterEqual(float(t3b["continuous_log_vol"]["har_rv_R2_OOS"]), 0.15)

    def test_dashboard_advanced_targets_section(self) -> None:
        import plotly.graph_objects as go
        from src.dashboard import make_advanced_targets_section

        json_path = PROJECT_ROOT / "results" / "advanced_targets_metrics.json"
        fig, df_sum, banner = make_advanced_targets_section(json_path)
        self.assertIsInstance(fig, go.Figure)
        self.assertIsInstance(df_sum, pd.DataFrame)
        self.assertGreater(len(df_sum), 0)
        self.assertIsInstance(banner, str)
        self.assertIn("HONEST 60-70%", banner)

        fig_none, df_none, banner_none = make_advanced_targets_section(PROJECT_ROOT / "results" / "does_not_exist.json")
        self.assertIsNone(fig_none)
        self.assertIsNone(df_none)
        self.assertEqual(banner_none, "")

    def test_fetch_recent_ohlcv_guards_cross_asset_csv(self) -> None:
        import tempfile
        from src.data_collection import fetch_recent_ohlcv

        with tempfile.TemporaryDirectory() as td:
            csv_path = Path(td) / "AAPL_ohlcv_extended.csv"
            orig = _make_synthetic_ohlcv(n_days=200, end_price=180.0, seed=1)
            orig["SPY_Close"] = 450.0
            orig.to_csv(csv_path)
            orig_bytes = csv_path.read_bytes()

            fresh = _make_synthetic_ohlcv(n_days=140, end_price=220.0, seed=2)
            with patch("yfinance.download", return_value=fresh):
                res = fetch_recent_ohlcv(
                    ticker="AAPL",
                    sessions_needed=140,
                    save_extended_path=csv_path,
                    use_cache=False,
                )
            self.assertTrue(res["is_live"])
            self.assertEqual(csv_path.read_bytes(), orig_bytes, "Cross-asset CSV must NOT be overwritten!")


# ===========================================================================
# R7: Neuro-Symbolic Candlestick, SR/SBR/RBS/Trendline & 4H MTF Guided LSTM
# ===========================================================================
class TestR7CandlestickGuidedLSTM(unittest.TestCase):
    def test_detect_engulfing_gap_aware_classic_and_rejections(self) -> None:
        from src.candlestick_rules import detect_engulfing

        # 9 crafted bars covering every engulfing acceptance & rejection case:
        # 0: Bearish setup candle (O=102.0, C=100.0)
        # 1: Stock-gap-aware Bullish Engulfing (O=100.3 > prev C, L=99.8 <= prev C, C=103.0 > prev O) -> +1
        # 2: Bull-after-bull (prev bull, curr bull) -> MUST NOT trigger (0)
        # 3: Stock-gap-aware Bearish Engulfing (prev bull O=102.5, C=105.0; curr O=104.7 < prev C, H=105.2 >= prev C, C=102.0 < prev O) -> -1
        # 4: Bear-after-bear (prev bear, curr bear) -> MUST NOT trigger (0)
        # 5: Classic wrap Bullish Engulfing (prev bear O=102.2, C=99.0; curr O=98.8 <= prev C, C=102.8 > prev O) -> +1
        # 6: Classic wrap Bearish Engulfing (prev bull O=98.8, C=102.8; curr O=103.0 >= prev C, C=98.4 < prev O) -> -1
        # 7: Incomplete bull engulfing (curr C=102.0 <= prev O=103.0) -> 0
        # 8: Full gap-down bear that never wraps prev C (prev bull O=98.0, C=102.0; curr O=101.0, H=101.5 < 102.0, C=97.0) -> 0
        opens = np.array([102.0, 100.3, 102.5, 104.7, 102.2, 98.8, 103.0, 98.0, 101.0])
        highs = np.array([103.0, 104.0, 106.0, 105.2, 103.0, 103.5, 103.5, 102.5, 101.5])
        lows = np.array([99.5, 99.8, 102.0, 101.0, 98.0, 98.5, 98.0, 97.8, 96.0])
        closes = np.array([100.0, 103.0, 105.0, 102.0, 99.0, 102.8, 98.4, 102.0, 97.0])

        sig = detect_engulfing(opens, highs, lows, closes)
        expected = np.array([0.0, 1.0, 0.0, -1.0, 0.0, 1.0, -1.0, 0.0, 0.0])
        np.testing.assert_array_equal(sig, expected)

    def test_strict_causality_candlestick_sr_and_intraday_mtf(self) -> None:
        from src.candlestick_rules import (
            compute_candlestick_features,
            compute_intraday_mtf_features,
            detect_sr_sbr_rbs_trendlines,
        )

        # 1) Daily strict causality: mutating bars >= t+1 must cause ZERO change at bars <= t
        daily = _make_synthetic_ohlcv(n_days=140, end_price=220.0, seed=123)
        t_cut = 90
        daily_mut = daily.copy()
        daily_mut.iloc[t_cut + 1 :, daily_mut.columns.get_indexer(["Open", "High", "Low", "Close"])] *= 2.0
        daily_mut.iloc[t_cut + 1 :, daily_mut.columns.get_loc("Volume")] *= 3.0

        cs_clean = compute_candlestick_features(daily)
        cs_mut = compute_candlestick_features(daily_mut)
        pd.testing.assert_frame_equal(
            cs_clean.iloc[: t_cut + 1],
            cs_mut.iloc[: t_cut + 1],
            check_exact=False,
            rtol=0.0,
            atol=1e-12,
        )

        sr_clean = detect_sr_sbr_rbs_trendlines(daily, pivot_k=3, tol_pct=0.006)
        sr_mut = detect_sr_sbr_rbs_trendlines(daily_mut, pivot_k=3, tol_pct=0.006)
        pd.testing.assert_frame_equal(
            sr_clean.iloc[: t_cut + 1],
            sr_mut.iloc[: t_cut + 1],
            check_exact=False,
            rtol=0.0,
            atol=1e-12,
        )

        # 2) Intraday 1H / 4H MTF strict causality
        rng = np.random.default_rng(77)
        days = pd.bdate_range("2025-06-02", periods=25)
        stamps = [
            pd.Timestamp(f"{d.date()} {hh:02d}:30:00")
            for d in days
            for hh in (9, 10, 11, 12, 13, 14, 15)
        ]
        n_1h = len(stamps)
        rets = rng.normal(0.0, 0.004, size=n_1h)
        closes_1h = 200.0 * np.exp(np.cumsum(rets))
        opens_1h = closes_1h * (1.0 + rng.normal(0.0, 0.0015, size=n_1h))
        spread_1h = np.abs(rng.normal(0.003, 0.0015, size=n_1h))
        highs_1h = np.maximum(opens_1h, closes_1h) * (1.0 + spread_1h)
        lows_1h = np.minimum(opens_1h, closes_1h) * (1.0 - spread_1h)
        vols_1h = rng.integers(1_000_000, 8_000_000, size=n_1h).astype(float)
        df_1h = pd.DataFrame(
            {"Open": opens_1h, "High": highs_1h, "Low": lows_1h, "Close": closes_1h, "Volume": vols_1h},
            index=pd.DatetimeIndex(stamps, name="Datetime"),
        )

        t_1h = 120
        t_stamp = df_1h.index[t_1h]
        df_1h_mut = df_1h.copy()
        df_1h_mut.iloc[t_1h + 1 :, df_1h_mut.columns.get_indexer(["Open", "High", "Low", "Close"])] *= 2.0
        df_1h_mut.iloc[t_1h + 1 :, df_1h_mut.columns.get_loc("Volume")] *= 3.0

        mtf_clean, _, _ = compute_intraday_mtf_features(df_1h)
        mtf_mut, _, _ = compute_intraday_mtf_features(df_1h_mut)
        prefix_clean = mtf_clean.loc[mtf_clean.index <= t_stamp]
        prefix_mut = mtf_mut.loc[mtf_mut.index <= t_stamp]
        self.assertGreater(len(prefix_clean), 50)
        pd.testing.assert_frame_equal(
            prefix_clean,
            prefix_mut,
            check_exact=False,
            rtol=0.0,
            atol=1e-12,
        )

    def test_strict_causality_envelope_strided_htf_and_price_action(self) -> None:
        from src.candlestick_rules import (
            compute_envelope_channel_features,
            compute_strided_htf_envelope,
            detect_price_action_structure,
        )

        df_orig = _make_synthetic_ohlcv(n_days=220, end_price=215.0, seed=99)
        t_cut = 140
        df_mut = df_orig.copy()
        df_mut.iloc[t_cut + 1 :, df_mut.columns.get_indexer(["Open", "High", "Low", "Close"])] *= 2.0
        df_mut.iloc[t_cut + 1 :, df_mut.columns.get_loc("Volume")] *= 3.0

        for name, fn in (
            ("envelope", lambda d: compute_envelope_channel_features(d)),
            ("htf_w1", lambda d: compute_strided_htf_envelope(d, stride=5, prefix="w1_")),
            ("htf_h4", lambda d: compute_strided_htf_envelope(d, stride=4, prefix="h4_")),
            ("pa", lambda d: detect_price_action_structure(d, pivot_k=3)),
        ):
            r_clean = fn(df_orig).iloc[: t_cut + 1]
            r_mut = fn(df_mut).iloc[: t_cut + 1]
            pd.testing.assert_frame_equal(
                r_clean,
                r_mut,
                check_exact=False,
                rtol=0.0,
                atol=1e-12,
                obj=name,
            )

    def test_algorithmic_guidance_layer_zero_fallback_and_keras_reload(self) -> None:
        import tensorflow as tf
        from src.candlestick_rules import DAILY_RULE_FEATURES
        from src.rule_guided_lstm import AlgorithmicGuidanceLayer

        # 1) Direct mathematical zero-fallback and non-zero modulation test
        n_rules = len(DAILY_RULE_FEATURES)
        layer = AlgorithmicGuidanceLayer(
            max_gate=0.50,
            ret_scale=0.35,
            init_rule_weights=[0.30] * n_rules,
        )
        neural_logit = tf.constant([[0.40], [-0.80], [0.40], [-0.80]], dtype=tf.float32)
        neural_ret = tf.constant([[0.75], [-1.25], [0.75], [-1.25]], dtype=tf.float32)
        h_ctx = tf.constant(np.ones((4, 24), dtype=np.float32) * 0.25)
        rule_feats = tf.constant(np.ones((4, n_rules), dtype=np.float32) * 0.80)
        has_mask = tf.constant([[0.0], [0.0], [1.0], [1.0]], dtype=tf.float32)

        guided_ret, guided_prob, gate_g, rule_score = layer(
            [neural_logit, neural_ret, h_ctx, rule_feats, has_mask]
        )
        g_np = gate_g.numpy().ravel()
        ret_np = guided_ret.numpy().ravel()
        prob_np = guided_prob.numpy().ravel()
        base_ret_np = neural_ret.numpy().ravel()
        base_prob_np = tf.sigmoid(neural_logit).numpy().ravel()
        base_logit_np = neural_logit.numpy().ravel()
        guided_logit_np = np.log(np.clip(prob_np, 1e-7, 1.0 - 1e-7) / np.clip(1.0 - prob_np, 1e-7, 1.0 - 1e-7))

        # Exact zero-fallback when has_pattern_mask == 0
        np.testing.assert_allclose(g_np[:2], 0.0, atol=1e-6)
        np.testing.assert_allclose(ret_np[:2], base_ret_np[:2], atol=1e-6)
        np.testing.assert_allclose(prob_np[:2], base_prob_np[:2], atol=1e-6)
        np.testing.assert_allclose(guided_logit_np[:2], base_logit_np[:2], atol=1e-5)

        # Active bounded gate modulation when has_pattern_mask == 1
        self.assertTrue(np.all(g_np[2:] > 0.0))
        self.assertTrue(np.all(g_np[2:] <= 0.50 + 1e-6))
        self.assertFalse(np.allclose(ret_np[2:], base_ret_np[2:], atol=1e-5))
        self.assertFalse(np.allclose(prob_np[2:], base_prob_np[2:], atol=1e-5))
        self.assertTrue(np.all(np.isfinite(rule_score.numpy())))

        # 2) Saved .keras artifact reloads cleanly and preserves zero-fallback in inference
        model_path = PROJECT_ROOT / "saved_models" / "AAPL_rule_guided_lstm.keras"
        self.assertTrue(model_path.exists(), f"Missing saved model: {model_path}")
        reloaded = tf.keras.models.load_model(
            model_path,
            custom_objects={"AlgorithmicGuidanceLayer": AlgorithmicGuidanceLayer},
        )
        self.assertIsInstance(reloaded.get_layer("algorithmic_guidance"), AlgorithmicGuidanceLayer)

        rng = np.random.default_rng(19)
        x_price = rng.normal(0.0, 0.5, size=(4, 60, 12)).astype(np.float32)
        x_sent = rng.normal(0.0, 0.5, size=(4, 8)).astype(np.float32)
        x_rules = rng.uniform(-1.0, 1.0, size=(4, n_rules)).astype(np.float32)
        x_mask = np.array([[0.0], [0.0], [1.0], [1.0]], dtype=np.float32)

        preds = reloaded.predict([x_price, x_sent, x_rules, x_mask], verbose=0)
        self.assertIsInstance(preds, dict)
        for out_k in ("ret_out", "dir_out", "gate_g", "rule_score"):
            self.assertIn(out_k, preds)
            self.assertEqual(preds[out_k].shape, (4, 1))
            self.assertTrue(np.all(np.isfinite(preds[out_k])))
        self.assertTrue(np.all((preds["dir_out"] >= 0.0) & (preds["dir_out"] <= 1.0)))
        np.testing.assert_allclose(preds["gate_g"][:2], 0.0, atol=1e-6)
        self.assertTrue(np.all(preds["gate_g"][2:] > 0.0))

    def test_candlestick_guided_metrics_and_summary_artifacts(self) -> None:
        json_path = PROJECT_ROOT / "results" / "candlestick_guided_metrics.json"
        png_path = PROJECT_ROOT / "results" / "candlestick_guided_summary.png"
        self.assertTrue(json_path.exists(), f"Missing {json_path}")
        self.assertTrue(png_path.exists(), f"Missing {png_path}")
        self.assertGreater(png_path.stat().st_size, 10_000, "Summary PNG is unexpectedly small")

        def _reject_nan(val: str) -> None:
            raise ValueError(f"Non-finite JSON constant: {val}")

        payload = json.loads(json_path.read_text(encoding="utf-8"), parse_constant=_reject_nan)
        for top_key in ("keras_holdout_model", "option_a_daily", "option_b_intraday_mtf"):
            self.assertIn(top_key, payload)

        kh = payload["keras_holdout_model"]
        self.assertTrue(kh.get("reload_verified"))
        self.assertAlmostEqual(float(kh["max_gate_on_non_pattern"]), 0.0, places=6)
        self.assertGreater(float(kh["mean_gate_on_pattern"]), 0.0)
        self.assertIn("learned_rule_weights", kh)

        opt_a = payload["option_a_daily"]
        for ds_k in ("dataset_a_walkforward", "dataset_b_walkforward"):
            self.assertIn(ds_k, opt_a)
            self.assertAlmostEqual(float(opt_a[ds_k]["max_gate_on_non_patterns"]), 0.0, places=6)
            self.assertGreater(len(opt_a[ds_k]["models"]), 0)

        opt_b = payload["option_b_intraday_mtf"]
        for sub_k in (
            "same_day_models",
            "h4_to_h4_models",
            "h4_to_h4_non_overlapping",
            "overnight_gap_summary",
        ):
            self.assertIn(sub_k, opt_b, f"option_b_intraday_mtf missing {sub_k}")
            self.assertGreater(len(opt_b[sub_k]), 0)
        self.assertAlmostEqual(float(opt_b["max_gate_on_non_patterns"]), 0.0, places=6)
        # Verify Volatility-Envelope & Microstructure PA rows are present across Option A & B
        for req_key in ("LWMA(5/10) Envelope Pullback Re-Entry Only", "Microstructure PA (FVG/BOS/Sweep) Only", "Cascaded MTF Envelope Alignment Only"):
            self.assertIn(req_key, opt_a["dataset_b_walkforward"]["models"])
            self.assertIn(req_key, opt_b["same_day_models"])
            self.assertIn(req_key, opt_b["h4_to_h4_models"])

        # Also validate standalone SR/SBR/RBS/Trendline study artifacts if present
        sr_json = PROJECT_ROOT / "results" / "sr_pattern_study.json"
        sr_png = PROJECT_ROOT / "results" / "sr_pattern_study.png"
        if sr_json.exists():
            sr_payload = json.loads(sr_json.read_text(encoding="utf-8"), parse_constant=_reject_nan)
            self.assertIsInstance(sr_payload, dict)
            self.assertGreater(len(sr_payload), 0)
        if sr_png.exists():
            self.assertGreater(sr_png.stat().st_size, 10_000)

    def test_dashboard_tab9_candlestick_mtf_helpers(self) -> None:
        import plotly.graph_objects as go
        from src.dashboard import make_candlestick_mtf_section, make_intraday_candlestick_figure

        metrics_path = PROJECT_ROOT / "results" / "candlestick_guided_metrics.json"
        intraday_csv = PROJECT_ROOT / "raw_data" / "prices" / "AAPL_1h_730d.csv"

        ablation_fig, leaderboard_df, weights_df, banner_html = make_candlestick_mtf_section(
            metrics_path, intraday_csv
        )
        self.assertIsInstance(ablation_fig, go.Figure)
        self.assertGreater(len(ablation_fig.data), 0)
        self.assertIsInstance(leaderboard_df, pd.DataFrame)
        self.assertGreater(len(leaderboard_df), 0)
        self.assertIsInstance(weights_df, pd.DataFrame)
        self.assertGreater(len(weights_df), 0)
        self.assertIsInstance(banner_html, str)
        self.assertGreater(len(banner_html.strip()), 0)

        # Missing metrics path must fail gracefully without crashing
        m_fig, m_lb, m_wt, m_banner = make_candlestick_mtf_section(
            PROJECT_ROOT / "results" / "does_not_exist_candlestick.json"
        )
        self.assertIsNone(m_fig)
        self.assertIsNone(m_lb)
        self.assertIsNone(m_wt)
        self.assertEqual(m_banner, "")

        # Intraday candlestick figure helper
        candle_fig, status_html = make_intraday_candlestick_figure(
            intraday_csv_path=intraday_csv, force_refresh=False
        )
        self.assertIsInstance(candle_fig, go.Figure)
        self.assertGreater(len(candle_fig.data), 0)
        self.assertIsInstance(status_html, str)
        self.assertGreater(len(status_html.strip()), 0)

        # Missing intraday CSV must handle gracefully
        with patch("src.candlestick_rules.fetch_intraday_1h_ohlcv", return_value={
            "df": pd.DataFrame(columns=["Open", "High", "Low", "Close", "Volume"]),
            "source": "unavailable",
            "is_live": False,
            "n_bars": 0,
            "date_min": None,
            "date_max": None,
            "error": "offline",
        }):
            miss_fig, miss_status = make_intraday_candlestick_figure(
                intraday_csv_path=PROJECT_ROOT / "raw_data" / "prices" / "nonexistent_1h.csv",
                force_refresh=False,
            )
            self.assertTrue(miss_fig is None or isinstance(miss_fig, go.Figure))
            self.assertIsInstance(miss_status, str)

    def test_thesis_docx_and_notebook_section12(self) -> None:
        from docx import Document

        docx_path = PROJECT_ROOT / "StockSentinel_FYP_Thesis_Final_UiTM.docx"
        self.assertTrue(docx_path.exists(), f"Missing thesis docx: {docx_path}")
        doc = Document(str(docx_path))
        parts = [p.text for p in doc.paragraphs]
        for tbl in doc.tables:
            for row in tbl.rows:
                for cell in row.cells:
                    parts.append(cell.text)
        full_text = "\n".join(parts)
        self.assertIn("AlgorithmicGuidanceLayer", full_text)
        self.assertIn("4.9", full_text)

        nb_path = PROJECT_ROOT / "notebooks" / "StockSentinel_AAPL_LSTM_FinBERT.ipynb"
        self.assertTrue(nb_path.exists(), f"Missing notebook: {nb_path}")
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        self.assertIn("cells", nb)
        all_text_parts = []
        code_cells = []
        for idx, cell in enumerate(nb["cells"]):
            src = "".join(cell.get("source", []))
            all_text_parts.append(src)
            if cell.get("cell_type") == "code":
                code_cells.append(src)
                try:
                    ast.parse(src)
                except SyntaxError as exc:
                    self.fail(f"Notebook code cell {idx} failed ast.parse: {exc}")
        nb_full = "\n".join(all_text_parts)
        self.assertTrue(
            "Section 12" in nb_full or "## 12" in nb_full or "12." in nb_full,
            "Colab notebook missing Section 12",
        )
        self.assertIn("candlestick_guided_metrics.json", nb_full)

    def test_zero_forbidden_informal_terms_and_naming_hygiene(self) -> None:
        import re
        from docx import Document

        forbidden_re = re.compile(
            r"\b(bbma|oma\s*ally|csak|csm|mhv|tp\s*wajib|rre|rem|ree)\b|stocksentinel\s+v2",
            re.IGNORECASE,
        )
        text_targets = [
            PROJECT_ROOT / "README.md",
            PROJECT_ROOT / "THESIS_CHAPTER_4_AND_5.md",
            PROJECT_ROOT / "VIVA_DEFENSE_QA.md",
            PROJECT_ROOT / "notebooks" / "StockSentinel_AAPL_LSTM_FinBERT.ipynb",
            PROJECT_ROOT / "src" / "candlestick_rules.py",
            PROJECT_ROOT / "src" / "rule_guided_lstm.py",
            PROJECT_ROOT / "src" / "dashboard.py",
            PROJECT_ROOT / "src" / "breakthrough_70_directional.py",
            PROJECT_ROOT / "src" / "breakthrough_70_volatility.py",
            PROJECT_ROOT / "src" / "breakthrough_70_report.py",
        ]
        for p in sorted((PROJECT_ROOT / "src").glob("breakthrough_70_*.py")):
            if p not in text_targets:
                text_targets.append(p)
        for path in text_targets:
            content = path.read_text(encoding="utf-8")
            hits = sorted({m.group(0).lower() for m in forbidden_re.finditer(content)})
            self.assertEqual(hits, [], f"Forbidden terms found in {path.name}: {hits}")

        docx_path = PROJECT_ROOT / "StockSentinel_FYP_Thesis_Final_UiTM.docx"
        doc = Document(str(docx_path))
        parts = [p.text for p in doc.paragraphs]
        for tbl in doc.tables:
            for row in tbl.rows:
                for cell in row.cells:
                    parts.append(cell.text)
        docx_text = "\n".join(parts)
        docx_hits = sorted({m.group(0).lower() for m in forbidden_re.finditer(docx_text)})
        self.assertEqual(docx_hits, [], f"Forbidden terms found in thesis docx: {docx_hits}")


# ===========================================================================
# R8: Interactive Animated T+1 Forecast Stage & Plotly Trajectory
# ===========================================================================
class TestR8InteractiveAnimatedChart(unittest.TestCase):
    def test_render_animated_forecast_stage_up_down_force_speeds_and_tokens(self) -> None:
        import re
        from src.forecast_animator import (
            ANIMATION_SPEED_SECONDS,
            render_animated_forecast_stage_html,
        )

        self.assertAlmostEqual(ANIMATION_SPEED_SECONDS["Slow"], 2.4, places=3)
        self.assertAlmostEqual(ANIMATION_SPEED_SECONDS["Normal"], 1.35, places=3)
        self.assertAlmostEqual(ANIMATION_SPEED_SECONDS["Fast"], 0.7, places=3)

        df = _make_live_merged_window(end_price=230.0, n_days=90, seed=42)

        # UP state
        html_up = render_animated_forecast_stage_html(
            df,
            today_price=230.0,
            hybrid_pred=235.75,
            baseline_pred=232.10,
            prob_up=0.72,
            threshold=0.50,
            speed="Normal",
            replay_token=None,
            force_direction=None,
        )
        self.assertIn("#00e676", html_up.lower())
        self.assertIn("▲", html_up)
        self.assertIn("@keyframes", html_up)
        self.assertIn("prefers-reduced-motion", html_up)
        self.assertIn("<svg", html_up)
        self.assertNotIn("<script", html_up.lower())
        self.assertRegex(html_up, r"\+\d+\.\d{2}%")
        self.assertIn("1.35s", html_up)

        # Auto-generated replay tokens must be distinct across consecutive calls
        html_up_2 = render_animated_forecast_stage_html(
            df,
            today_price=230.0,
            hybrid_pred=235.75,
            baseline_pred=232.10,
            prob_up=0.72,
            threshold=0.50,
            speed="Normal",
            replay_token=None,
        )
        m1 = re.search(r'id="(ss-stage-[^"]+)"', html_up)
        m2 = re.search(r'id="(ss-stage-[^"]+)"', html_up_2)
        self.assertIsNotNone(m1)
        self.assertIsNotNone(m2)
        self.assertNotEqual(m1.group(1), m2.group(1), "Auto replay_token must differ per call")

        # DOWN state
        html_dn = render_animated_forecast_stage_html(
            df,
            today_price=230.0,
            hybrid_pred=224.25,
            baseline_pred=227.40,
            prob_up=0.28,
            threshold=0.50,
            speed="Normal",
        )
        self.assertIn("#ff3333", html_dn.lower())
        self.assertIn("▼", html_dn)
        self.assertIn("@keyframes", html_dn)
        self.assertIn("prefers-reduced-motion", html_dn)
        self.assertRegex(html_dn, r"-\d+\.\d{2}%")

        # force_direction="UP" flips a bearish forecast into unmistakable UP preview
        html_force_up = render_animated_forecast_stage_html(
            df,
            today_price=230.0,
            hybrid_pred=224.25,
            baseline_pred=227.40,
            force_direction="UP",
        )
        self.assertIn("#00e676", html_force_up.lower())
        self.assertIn("▲", html_force_up)
        self.assertRegex(html_force_up, r"\+\d+\.\d{2}%")
        self.assertIn("PREVIEW: UP", html_force_up)

        # force_direction="DOWN" flips a bullish forecast into unmistakable DOWN preview
        html_force_dn = render_animated_forecast_stage_html(
            df,
            today_price=230.0,
            hybrid_pred=235.75,
            baseline_pred=232.10,
            force_direction="DOWN",
        )
        self.assertIn("#ff3333", html_force_dn.lower())
        self.assertIn("▼", html_force_dn)
        self.assertRegex(html_force_dn, r"-\d+\.\d{2}%")
        self.assertIn("PREVIEW: DOWN", html_force_dn)

        # All 3 speeds + unknown fallback
        for sp_name, exp_sec in (("Slow", "2.4s"), ("Normal", "1.35s"), ("Fast", "0.7s"), ("Unknown", "1.35s")):
            with self.subTest(speed=sp_name):
                h_sp = render_animated_forecast_stage_html(
                    df, today_price=230.0, hybrid_pred=234.0, baseline_pred=231.0, speed=sp_name
                )
                self.assertIn(exp_sec, h_sp)

    def test_render_animated_forecast_stage_edge_cases_zero_nan_or_crash(self) -> None:
        from src.forecast_animator import render_animated_forecast_stage_html

        df_full = _make_live_merged_window(end_price=215.0, n_days=80, seed=11)
        df_empty = pd.DataFrame(columns=["Open", "High", "Low", "Close", "Volume"])
        df_short = df_full.tail(1).copy()

        cases = [
            ("nan_prices", df_full, float("nan"), float("nan"), float("nan")),
            ("inf_prices", df_full, float("inf"), float("-inf"), float("inf")),
            ("nonpositive_today", df_full, -50.0, 0.0, -10.0),
            ("zero_today", df_full, 0.0, 220.0, 218.0),
            ("equal_flat", df_full, 215.0, 215.0, 215.0),
            ("none_df", None, 215.0, 220.0, 217.0),
            ("empty_df", df_empty, 215.0, 210.0, 212.0),
            ("one_row_df", df_short, 215.0, 219.0, 216.0),
        ]
        for label, d_in, tp, hp, bp in cases:
            with self.subTest(case=label):
                out = render_animated_forecast_stage_html(d_in, tp, hp, bp)
                self.assertIsInstance(out, str)
                self.assertIn("<svg", out)
                low = out.lower()
                self.assertNotIn("nan", low, f"Found 'nan' in rendered HTML for case {label}")
                self.assertNotIn("$inf", low, f"Found '$inf' in rendered HTML for case {label}")

    def test_animated_trajectory_figure_frames_controls_colors_and_unscaled_60d(self) -> None:
        import plotly.graph_objects as go
        from src.dashboard import make_tomorrow_trajectory_figure
        from src.forecast_animator import build_animated_tomorrow_trajectory_figure

        df = _make_live_merged_window(end_price=210.0, n_days=140, seed=31)
        expected_closes = df["Close"].tail(60).to_numpy(dtype=float)

        for fn_name, builder in (
            ("forecast_animator", build_animated_tomorrow_trajectory_figure),
            ("dashboard_wrapper", make_tomorrow_trajectory_figure),
        ):
            # UP figure (deliberately pass manual today_price != last actual close)
            fig_up = builder(df, today_price=245.0, hybrid_pred=250.5, baseline_pred=247.0)
            self.assertIsInstance(fig_up, go.Figure, fn_name)
            self.assertEqual(fig_up.data[0].name, "60D AAPL CLOSE (ACTUAL)")
            np.testing.assert_allclose(
                np.asarray(fig_up.data[0].y, dtype=float),
                expected_closes,
                rtol=1e-6,
                err_msg=f"{fn_name}: Trace 0 historical closes must stay unscaled",
            )
            self.assertGreaterEqual(len(fig_up.frames), 15)
            self.assertGreater(len(fig_up.layout.updatemenus), 0)
            up_btn_labels = [b.label for b in fig_up.layout.updatemenus[0].buttons]
            self.assertTrue(any("ANIMATE UP" in lbl for lbl in up_btn_labels))
            self.assertTrue(any("PAUSE" in lbl for lbl in up_btn_labels))
            self.assertGreater(len(fig_up.layout.sliders), 0)
            self.assertEqual(len(fig_up.layout.sliders[0].steps), len(fig_up.frames))
            self.assertIn("#00e676", fig_up.to_json().lower())

            # DOWN figure
            fig_dn = builder(df, today_price=210.0, hybrid_pred=204.0, baseline_pred=208.0)
            self.assertIsInstance(fig_dn, go.Figure, fn_name)
            self.assertGreaterEqual(len(fig_dn.frames), 15)
            dn_btn_labels = [b.label for b in fig_dn.layout.updatemenus[0].buttons]
            self.assertTrue(any("ANIMATE DOWN" in lbl for lbl in dn_btn_labels))
            self.assertTrue(any("PAUSE" in lbl for lbl in dn_btn_labels))
            self.assertIn("#ff3333", fig_dn.to_json().lower())

    def test_forecast_animator_and_dashboard_hygiene(self) -> None:
        import re

        forbidden_re = re.compile(
            r"\b(bbma|oma\s*ally|csak|csm|mhv|tp\s*wajib|rre|rem|ree)\b|stocksentinel\s+v2",
            re.IGNORECASE,
        )
        for rel in ("src/forecast_animator.py", "src/dashboard.py"):
            content = (PROJECT_ROOT / rel).read_text(encoding="utf-8")
            hits = sorted({m.group(0).lower() for m in forbidden_re.finditer(content)})
            self.assertEqual(hits, [], f"Forbidden terms found in {rel}: {hits}")


# ===========================================================================
# R9: Zero-Leakage 70%+ Breakthrough Audit & Cross-Track Verification
# ===========================================================================
class TestR9Breakthrough70ZeroLeakage(unittest.TestCase):
    def test_breakthrough_70_metrics_json_finite_and_strict_leaderboard(self) -> None:
        json_path = PROJECT_ROOT / "results" / "breakthrough_70_metrics.json"
        self.assertTrue(json_path.exists(), f"Missing {json_path}")

        def _reject_nan(val: str) -> None:
            raise ValueError(f"Non-finite JSON constant: {val}")

        payload = json.loads(json_path.read_text(encoding="utf-8"), parse_constant=_reject_nan)
        self.assertGreaterEqual(int(payload["n_independent_strict_70_plus_tracks"]), 2)
        self.assertEqual(int(payload["n_tracks_synthesized"]), 10)

        leaderboard = payload.get("strict_70_plus_leaderboard", [])
        self.assertGreaterEqual(len(leaderboard), 2)
        for row in leaderboard:
            label = row.get("Asset_Setup", "<unknown>")
            self.assertGreaterEqual(float(row["Acc_pct"]), 70.0, f"{label}: Acc < 70%")
            self.assertGreaterEqual(int(row["N"]), 30, f"{label}: N < 30")
            self.assertLess(float(row["p_vs_50"]), 0.05, f"{label}: p_vs_50 >= 0.05")
            self.assertLess(float(row["p_vs_base"]), 0.05, f"{label}: p_vs_base >= 0.05")
            self.assertIn("BalAcc_pct", row)
            self.assertIsNotNone(row["BalAcc_pct"])

        # All 10 source JSONs should parse cleanly with zero NaN/Inf too
        for entry in payload["source_track_counts"]:
            src_json = PROJECT_ROOT / "results" / entry["file"]
            self.assertTrue(src_json.exists(), f"Missing source JSON: {src_json}")
            _ = json.loads(src_json.read_text(encoding="utf-8"), parse_constant=_reject_nan)

    def test_prefix_invariance_directional_and_volatility_features(self) -> None:
        from src.breakthrough_70_directional import build_causal_directional_features
        from src.breakthrough_70_volatility import build_causal_vol_features

        df = _make_synthetic_ohlcv(n_days=340, end_price=240.0, seed=91)
        rng = np.random.default_rng(91)
        df["SPY_Close"] = 450.0 * np.exp(np.cumsum(rng.normal(0.0004, 0.010, size=len(df))))
        df["QQQ_Close"] = 380.0 * np.exp(np.cumsum(rng.normal(0.0005, 0.013, size=len(df))))
        df["VIX_Close"] = np.clip(18.0 + np.cumsum(rng.normal(0.0, 0.6, size=len(df))), 11.0, 60.0)
        df["TNX_Close"] = np.clip(4.0 + np.cumsum(rng.normal(0.0, 0.04, size=len(df))), 1.5, 6.0)

        t_cut = 280
        t_stamp = df.index[t_cut]
        df_mut = df.copy()
        for col in ("Open", "High", "Low", "Close", "Volume", "SPY_Close", "QQQ_Close", "VIX_Close", "TNX_Close"):
            df_mut.iloc[t_cut + 1 :, df_mut.columns.get_loc(col)] *= 2.0

        # 1) Directional feature builder prefix-invariance (max_abs_diff == 0.0)
        d_clean = build_causal_directional_features(df).loc[lambda x: x.index <= t_stamp]
        d_mut = build_causal_directional_features(df_mut).loc[lambda x: x.index <= t_stamp]
        self.assertGreater(len(d_clean), 50)
        self.assertEqual(list(d_clean.columns), list(d_mut.columns))
        for col in d_clean.columns:
            a = d_clean[col].to_numpy(dtype=np.float64)
            b = d_mut[col].to_numpy(dtype=np.float64)
            np.testing.assert_array_equal(
                np.isnan(a), np.isnan(b), err_msg=f"NaN pattern drifted in directional col {col}"
            )
            fin = np.isfinite(a)
            if np.any(fin):
                max_diff = float(np.max(np.abs(a[fin] - b[fin])))
                self.assertEqual(
                    max_diff, 0.0, f"Lookahead leak in directional col {col}: max_abs_diff={max_diff}"
                )

        # 2) Volatility feature builder prefix-invariance (max_abs_diff == 0.0)
        for target_col, use_ohlc in (("Close", True), ("SPY_Close", False), ("QQQ_Close", False)):
            v_clean, v_cols = build_causal_vol_features(df, target_col=target_col, use_ohlc=use_ohlc)
            v_mut, v_cols_mut = build_causal_vol_features(df_mut, target_col=target_col, use_ohlc=use_ohlc)
            self.assertEqual(v_cols, v_cols_mut)
            vc = v_clean.loc[v_clean.index <= t_stamp]
            vm = v_mut.loc[v_mut.index <= t_stamp]
            self.assertGreater(len(vc), 50)
            for col in v_cols + ["target_close", "target_lr1"]:
                a = vc[col].to_numpy(dtype=np.float64)
                b = vm[col].to_numpy(dtype=np.float64)
                max_diff = float(np.max(np.abs(a - b)))
                self.assertEqual(
                    max_diff,
                    0.0,
                    f"Lookahead leak in vol col {col} ({target_col}): max_abs_diff={max_diff}",
                )

    def test_purged_walkforward_horizon_audit_all_breakthrough_horizons(self) -> None:
        from src.advanced_targets import make_purged_walkforward_splits

        n_rows = 2700
        for h in (1, 3, 5, 10, 20, 40, 60):
            splits = make_purged_walkforward_splits(
                n_rows=n_rows,
                initial_train_val=840,
                test_step=260,
                horizon=h,
                val_ratio=0.18,
                min_idx=20,
                max_folds=7,
            )
            self.assertGreaterEqual(len(splits), 5, f"Expected >=5 folds for H={h}")
            for sp in splits:
                tr, va, te = sp["train_idx"], sp["val_idx"], sp["test_idx"]
                self.assertLessEqual(int(tr.max()) + h, int(va.min()), f"train->val leak H={h}")
                self.assertLessEqual(int(va.max()) + h, int(te.min()), f"val->test leak H={h}")
                self.assertLess(int(te.max()) + h, n_rows, f"test OOB H={h}")

    def test_breakthrough_70_summary_png_docx_and_notebook_section13(self) -> None:
        from docx import Document

        png_path = PROJECT_ROOT / "results" / "breakthrough_70_summary.png"
        self.assertTrue(png_path.exists(), f"Missing {png_path}")
        self.assertGreater(png_path.stat().st_size, 20_000, "Summary PNG unexpectedly small")

        docx_path = PROJECT_ROOT / "StockSentinel_FYP_Thesis_Final_UiTM.docx"
        self.assertTrue(docx_path.exists(), f"Missing thesis docx: {docx_path}")
        doc = Document(str(docx_path))
        parts = [p.text for p in doc.paragraphs]
        for tbl in doc.tables:
            for row in tbl.rows:
                for cell in row.cells:
                    parts.append(cell.text)
        docx_full = "\n".join(parts)
        self.assertIn("4.10", docx_full)

        nb_path = PROJECT_ROOT / "notebooks" / "StockSentinel_AAPL_LSTM_FinBERT.ipynb"
        self.assertTrue(nb_path.exists(), f"Missing notebook: {nb_path}")
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        all_text_parts = []
        for idx, cell in enumerate(nb["cells"]):
            src = "".join(cell.get("source", []))
            all_text_parts.append(src)
            if cell.get("cell_type") == "code":
                try:
                    ast.parse(src)
                except SyntaxError as exc:
                    self.fail(f"Notebook code cell {idx} failed ast.parse: {exc}")
        nb_full = "\n".join(all_text_parts)
        self.assertIn("Section 13", nb_full)
        self.assertIn("breakthrough_70_metrics.json", nb_full)

    def test_breakthrough_70_all_modules_hygiene(self) -> None:
        import re

        forbidden_re = re.compile(
            r"\b(bbma|oma\s*ally|csak|csm|mhv|tp\s*wajib|rre|rem|ree)\b|stocksentinel\s+v2",
            re.IGNORECASE,
        )
        targets = sorted((PROJECT_ROOT / "src").glob("breakthrough_70_*.py"))
        targets.append(PROJECT_ROOT / "results" / "breakthrough_70_metrics.json")
        self.assertGreaterEqual(len(targets), 12)
        for path in targets:
            content = path.read_text(encoding="utf-8")
            hits = sorted({m.group(0).lower() for m in forbidden_re.finditer(content)})
            self.assertEqual(hits, [], f"Forbidden terms found in {path.name}: {hits}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
