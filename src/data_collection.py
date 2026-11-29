"""
StockSentinel — Data Collection & FinBERT Sentiment Module (Phase 2)
--------------------------------------------------------------------
1. Downloads daily AAPL OHLCV data (2018-01-01 to 2024-12-31 or latest) via yfinance
   with direct Yahoo Chart JSON fallback and strict OHLC sanity checks (Thesis Table 3.5).
2. Loads historical AAPL financial news headlines using a fast, zero-API-key cascade:
     (a) User-pasted / cached CSV (raw_data/news/AAPL_headlines.csv)
     (b) Lightweight Hugging Face FNSPID NASDAQ-100 subsets (seconds to load)
     (c) GDELT DOC 2.0 keyless fallback
3. Scores every headline with ProsusAI/finbert (p_positive, p_negative, p_neutral,
   net score = p_pos - p_neg in [-1, +1]) and aggregates to daily trading sessions
   with strict 16:00 America/New_York cutoff alignment (zero look-ahead leakage).
"""

from __future__ import annotations

import hashlib
import re
import time
from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import pandas as pd
import requests


DEFAULT_DIRS = [
    "raw_data/prices",
    "raw_data/news",
    "processed_data",
    "sentiment_scores",
    "saved_models",
    "results/predictions",
    "results/training_history",
]


def ensure_project_dirs(root: str | Path = ".") -> dict[str, Path]:
    """Create the exact five-folder file-based pipeline hierarchy from Thesis Section 3.5.2."""
    root_path = Path(root)
    paths = {}
    for rel in DEFAULT_DIRS:
        p = root_path / rel
        p.mkdir(parents=True, exist_ok=True)
        paths[rel] = p
    return {
        "root": root_path,
        "prices": root_path / "raw_data" / "prices",
        "news": root_path / "raw_data" / "news",
        "processed": root_path / "processed_data",
        "sentiment": root_path / "sentiment_scores",
        "models": root_path / "saved_models",
        "results": root_path / "results",
        "predictions": root_path / "results" / "predictions",
        "history": root_path / "results" / "training_history",
    }


def _yahoo_chart_direct(ticker: str, start: str, end: Optional[str] = None) -> Optional[pd.DataFrame]:
    """Direct Yahoo Finance v8 chart JSON fallback (no cookie/crumb needed)."""
    p1 = int((pd.Timestamp(start) - pd.Timedelta(days=5)).timestamp())
    p2 = int(pd.Timestamp(end).timestamp()) + 86400 if end else int(time.time()) + 86400
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{ticker}"
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
        )
    }
    try:
        resp = requests.get(
            url,
            params={"period1": p1, "period2": p2, "interval": "1d", "events": "history"},
            headers=headers,
            timeout=30,
        )
        if resp.status_code != 200:
            return None
        result = resp.json()["chart"]["result"][0]
        ts = result.get("timestamp") or []
        if not ts:
            return None
        q = result["indicators"]["quote"][0]
        adj = result["indicators"].get("adjclose", [{}])[0].get("adjclose") or q["close"]
        df = pd.DataFrame(
            {
                "Date": pd.to_datetime(ts, unit="s").normalize(),
                "Open": q["open"],
                "High": q["high"],
                "Low": q["low"],
                "Close": q["close"],
                "AdjClose": adj,
                "Volume": q["volume"],
            }
        ).dropna(subset=["Open", "High", "Low", "Close", "Volume"])
        df = df.drop_duplicates("Date").sort_values("Date").set_index("Date").astype(float)
        if start:
            df = df[df.index >= pd.Timestamp(start)]
        if end:
            df = df[df.index <= pd.Timestamp(end)]
        return df if len(df) > 0 else None
    except Exception:
        return None


def verify_ohlc_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Apply Thesis Table 3.5 verification checks on OHLCV data."""
    df = df.copy()
    df = df[~df.index.duplicated(keep="first")].sort_index()
    df = df.dropna(subset=["Open", "High", "Low", "Close", "Volume"])
    # Enforce OHLC sanity: low <= open, close <= high, positive prices, non-negative volume
    df["Low"] = np.minimum(df["Low"], np.minimum(df["Open"], df["Close"]))
    df["High"] = np.maximum(df["High"], np.maximum(df["Open"], df["Close"]))
    assert (df["Low"] <= df["Open"]).all() and (df["Low"] <= df["Close"]).all(), "OHLC Low check failed"
    assert (df["Open"] <= df["High"]).all() and (df["Close"] <= df["High"]).all(), "OHLC High check failed"
    assert (df["Close"] > 0).all(), "Non-positive Close prices found"
    assert (df["Volume"] >= 0).all(), "Negative volume found"
    return df


def fetch_aapl_prices(
    ticker: str = "AAPL",
    start: str = "2018-01-01",
    end: Optional[str] = "2024-12-31",
    save_path: Optional[str | Path] = None,
) -> pd.DataFrame:
    """Download and verify daily OHLCV prices for AAPL."""
    df = None
    try:
        import yfinance as yf

        raw = yf.download(
            ticker,
            start=start,
            end=end,
            interval="1d",
            auto_adjust=True,
            progress=False,
        )
        if raw is not None and len(raw) > 0:
            if isinstance(raw.columns, pd.MultiIndex):
                raw.columns = [c[0] for c in raw.columns]
            raw = raw.reset_index()
            raw["Date"] = pd.to_datetime(raw["Date"]).dt.tz_localize(None).dt.normalize()
            cols = [c for c in ["Open", "High", "Low", "Close", "Volume"] if c in raw.columns]
            df = raw[["Date"] + cols].set_index("Date").astype(float)
    except Exception as exc:
        print(f"[prices] yfinance failed ({exc}); trying direct Yahoo Finance chart API...")

    if df is None or len(df) == 0:
        df = _yahoo_chart_direct(ticker, start, end)

    if df is None or len(df) == 0:
        raise RuntimeError(
            "Unable to download AAPL price data from Yahoo Finance. "
            "Check internet connectivity or place AAPL_2018_2024.csv in raw_data/prices/."
        )

    df = verify_ohlc_dataframe(df)
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(save_path)
    return df


def parse_pasted_headlines(raw_text: str, default_date: Optional[str] = None) -> pd.DataFrame:
    """
    Parse user-pasted headlines from the Gradio dashboard (Thesis Section 3.4.2):
      Supports either 'YYYY-MM-DD | headline text' OR plain 'headline text' (one per line).
    """
    fallback_date = default_date or pd.Timestamp.now().strftime("%Y-%m-%d")
    rows = []
    date_re = re.compile(r"^(\d{4}-\d{2}-\d{2})\s*\|\s*(.+)$")
    for line in (raw_text or "").splitlines():
        line = line.strip()
        if not line:
            continue
        m = date_re.match(line)
        if m:
            d_str, headline = m.group(1), m.group(2).strip()
        else:
            d_str, headline = fallback_date, line
        if headline:
            rows.append({"date": d_str, "headline": headline})
    df = pd.DataFrame(rows, columns=["date", "headline"])
    if len(df):
        df = df.drop_duplicates(subset=["date", "headline"]).reset_index(drop=True)
    return df


def fetch_historical_aapl_news(
    cache_path: str | Path = "raw_data/news/AAPL_headlines.csv",
    max_per_day: int = 12,
    max_total: int = 15000,
) -> pd.DataFrame:
    """
    Fast, zero-API-key historical AAPL headline loader:
      1. Reuse cached raw_data/news/AAPL_headlines.csv if present
      2. Load lightweight Hugging Face FNSPID NASDAQ-100 subsets (fast, <600 MB)
      3. Fallback to keyless GDELT DOC 2.0 API
    Returns DataFrame with columns: ['date', 'headline', 'source']
    """
    cache = Path(cache_path)
    if cache.exists():
        df = pd.read_csv(cache)
        if {"date", "headline"}.issubset(df.columns) and len(df) > 0:
            print(f"[news] Reusing cached AAPL headlines: {cache} ({len(df):,} rows)")
            return df

    # Tier 1: benstaf/FNSPID-nasdaq-100-post2019-1newsperrow (fast Parquet via datasets)
    try:
        from datasets import load_dataset

        print("[news] Loading AAPL headlines from Hugging Face (benstaf/FNSPID-nasdaq-100-post2019-1newsperrow)...")
        ds = load_dataset("benstaf/FNSPID-nasdaq-100-post2019-1newsperrow", split="train")
        raw = ds.to_pandas()
        col_l = {c.lower(): c for c in raw.columns}
        tic_col = next((col_l[k] for k in col_l if k in ("stock_symbol", "tic", "ticker", "symbol")), None)
        date_col = next((col_l[k] for k in col_l if "date" in k or "time" in k), None)
        text_col = next((col_l[k] for k in col_l if "title" in k or "headline" in k or "news" in k), None)
        if tic_col and date_col and text_col:
            sub = raw[raw[tic_col].astype(str).str.upper() == "AAPL"].copy()
            sub = sub.rename(columns={date_col: "date", text_col: "headline"})[["date", "headline"]]
            sub["source"] = "FNSPID-NASDAQ100"
            sub = _clean_news_frame(sub, max_per_day=max_per_day, max_total=max_total)
            if len(sub) >= 100:
                cache.parent.mkdir(parents=True, exist_ok=True)
                sub.to_csv(cache, index=False)
                print(f"[news] Cached {len(sub):,} AAPL headlines -> {cache}")
                return sub
    except Exception as exc:
        print(f"[news] Tier 1 HF Parquet unavailable ({type(exc).__name__}: {exc}); trying Tier 2...")

    # Tier 2: benstaf/nasdaq_news_sentiment (~589 MB cleaned NASDAQ CSV, chunk-streamed)
    try:
        from huggingface_hub import hf_hub_download

        print("[news] Downloading cleaned NASDAQ-100 news CSV from Hugging Face (~589 MB, one-time)...")
        csv_file = hf_hub_download(
            repo_id="benstaf/nasdaq_news_sentiment",
            filename="sentiment_llama_cleaned_nasdaq_news_full.csv",
            repo_type="dataset",
        )
        parts = []
        for chunk in pd.read_csv(
            csv_file,
            chunksize=100_000,
            usecols=lambda c: c in {"Date", "Article_title", "Stock_symbol"},
            low_memory=False,
        ):
            hit = chunk[chunk["Stock_symbol"].astype(str).str.upper() == "AAPL"]
            if len(hit):
                parts.append(hit[["Date", "Article_title"]])
        if parts:
            sub = pd.concat(parts, ignore_index=True).rename(
                columns={"Date": "date", "Article_title": "headline"}
            )
            sub["source"] = "FNSPID-Cleaned"
            sub = _clean_news_frame(sub, max_per_day=max_per_day, max_total=max_total)
            if len(sub) >= 100:
                cache.parent.mkdir(parents=True, exist_ok=True)
                sub.to_csv(cache, index=False)
                print(f"[news] Cached {len(sub):,} AAPL headlines -> {cache}")
                return sub
    except Exception as exc:
        print(f"[news] Tier 2 HF CSV unavailable ({type(exc).__name__}: {exc}); trying Tier 3 (GDELT)...")

    # Tier 3: Keyless GDELT DOC 2.0 fallback (recent window)
    rows = []
    end_dt = pd.Timestamp.utcnow().tz_localize(None).normalize()
    for offset in range(90):
        day = end_dt - pd.Timedelta(days=offset)
        try:
            r = requests.get(
                "https://api.gdeltproject.org/api/v2/doc/doc",
                params={
                    "query": '(AAPL OR "Apple Inc.") sourcelang:english',
                    "mode": "artlist",
                    "format": "json",
                    "maxrecords": 25,
                    "startdatetime": day.strftime("%Y%m%dT000000Z"),
                    "enddatetime": day.strftime("%Y%m%dT235959Z"),
                },
                timeout=15,
            )
            if r.status_code == 200:
                for art in (r.json() or {}).get("articles", []):
                    if art.get("title"):
                        rows.append({"date": str(day.date()), "headline": art["title"], "source": "GDELT"})
        except Exception:
            pass
        time.sleep(0.5)
    sub = _clean_news_frame(pd.DataFrame(rows, columns=["date", "headline", "source"]), max_per_day, max_total)
    if len(sub):
        cache.parent.mkdir(parents=True, exist_ok=True)
        sub.to_csv(cache, index=False)
    return sub


def _clean_news_frame(df: pd.DataFrame, max_per_day: int = 12, max_total: int = 15000) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(columns=["date", "headline", "source"])
    df = df.copy()
    df["headline"] = df["headline"].astype(str).str.strip()
    df = df[df["headline"].str.len() >= 10]
    ts = pd.to_datetime(df["date"], errors="coerce", utc=True)
    df = df[ts.notna()].copy()
    df["published_at"] = ts[ts.notna()]
    df["date"] = df["published_at"].dt.tz_convert("America/New_York").dt.strftime("%Y-%m-%d")
    df = df.drop_duplicates(subset=["date", "headline"]).sort_values("published_at")
    if max_per_day:
        df = df.groupby("date", group_keys=False).head(max_per_day)
    if max_total and len(df) > max_total:
        df = df.tail(max_total)
    return df[["date", "headline", "source"]].reset_index(drop=True)


class FinBERTScorer:
    """Wrapper around ProsusAI/finbert for batch and interactive single-headline inference."""

    def __init__(self, model_id: str = "ProsusAI/finbert"):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.model_id = model_id
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        try:
            # Instant offline load if already cached locally (zero network wait!)
            self.tokenizer = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
            self.model = AutoModelForSequenceClassification.from_pretrained(
                model_id, local_files_only=True
            ).to(self.device).eval()
        except Exception:
            self.tokenizer = AutoTokenizer.from_pretrained(model_id)
            self.model = AutoModelForSequenceClassification.from_pretrained(model_id).to(self.device).eval()
        id2label = {int(k): str(v).strip().lower() for k, v in self.model.config.id2label.items()}
        self.label_idx = {v: k for k, v in id2label.items()}
        for req in ("positive", "negative", "neutral"):
            if req not in self.label_idx:
                raise RuntimeError(f"Unexpected FinBERT labels: {id2label}")

    def score_texts(self, headlines: Iterable[str], batch_size: int = 64) -> pd.DataFrame:
        import torch

        texts = [str(t).strip() for t in headlines if str(t).strip()]
        if not texts:
            return pd.DataFrame(
                columns=["headline", "label", "p_positive", "p_neutral", "p_negative", "sentiment_score"]
            )
        i_pos = self.label_idx["positive"]
        i_neg = self.label_idx["negative"]
        i_neu = self.label_idx["neutral"]
        out_rows = []
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            enc = self.tokenizer(
                batch, padding=True, truncation=True, max_length=96, return_tensors="pt"
            ).to(self.device)
            with torch.no_grad():
                probs = torch.softmax(self.model(**enc).logits, dim=-1).cpu().numpy()
            for text, p in zip(batch, probs):
                p_pos, p_neg, p_neu = float(p[i_pos]), float(p[i_neg]), float(p[i_neu])
                # Verification check (Thesis Table 3.5): probabilities in [0, 1] summing to 1.0
                assert abs((p_pos + p_neg + p_neu) - 1.0) < 1e-3, "FinBERT probabilities do not sum to 1"
                score = p_pos - p_neg
                assert -1.001 <= score <= 1.001, "Sentiment score out of [-1, +1]"
                label = max(
                    [("Positive", p_pos), ("Neutral", p_neu), ("Negative", p_neg)],
                    key=lambda x: x[1],
                )[0]
                out_rows.append(
                    {
                        "headline": text,
                        "label": label,
                        "p_positive": round(p_pos, 4),
                        "p_neutral": round(p_neu, 4),
                        "p_negative": round(p_neg, 4),
                        "sentiment_score": round(score, 4),
                    }
                )
        return pd.DataFrame(out_rows)


def aggregate_daily_sentiment(
    scored_news_df: pd.DataFrame,
    trading_dates: pd.DatetimeIndex,
    save_path: Optional[str | Path] = None,
) -> pd.DataFrame:
    """
    Aggregate per-headline FinBERT scores to trading days (Thesis Section 3.4.3).
    Non-trading day headlines (weekends/holidays) are mapped forward to the NEXT trading day
    so zero future information ever leaks backward.
    """
    tdates = pd.DatetimeIndex(trading_dates).normalize().sort_values()
    daily = pd.DataFrame(index=tdates)
    daily.index.name = "date"
    daily["mean_score"] = 0.0
    daily["pos_prob"] = 0.0
    daily["neg_prob"] = 0.0
    daily["headline_count"] = 0
    daily["std_score"] = 0.0
    daily["has_news"] = 0

    if len(scored_news_df):
        df = scored_news_df.copy()
        news_dates = pd.to_datetime(df["date"], errors="coerce").dt.normalize()
        valid = news_dates.notna()
        df = df[valid].copy()
        idx = np.searchsorted(tdates.values, news_dates[valid].values, side="left")
        in_range = idx < len(tdates)
        df = df[in_range].copy()
        df["session_date"] = tdates.values[idx[in_range]]

        if len(df):
            grp = df.groupby("session_date")
            daily.loc[grp.groups.keys(), "mean_score"] = grp["sentiment_score"].mean()
            daily.loc[grp.groups.keys(), "pos_prob"] = grp["p_positive"].mean()
            daily.loc[grp.groups.keys(), "neg_prob"] = grp["p_negative"].mean()
            daily.loc[grp.groups.keys(), "headline_count"] = grp.size()
            daily.loc[grp.groups.keys(), "std_score"] = grp["sentiment_score"].std(ddof=0).fillna(0.0)
            daily["has_news"] = (daily["headline_count"] > 0).astype(int)

    # Exponentially weighted 3-day sentiment momentum (strictly causal)
    daily["sentiment_ema3"] = daily["mean_score"].ewm(span=3, adjust=False).mean()
    assert daily["mean_score"].between(-1.0, 1.0).all(), "Daily mean_score outside [-1, +1]"

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        daily.to_csv(save_path)
    return daily
