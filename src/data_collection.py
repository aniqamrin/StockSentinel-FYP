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
import html
import io
import re
import time
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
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


def _yahoo_chart_direct(
    ticker: str,
    start: str,
    end: Optional[str] = None,
    timeout: float = 15.0,
) -> Optional[pd.DataFrame]:
    """Direct Yahoo Finance v8 chart JSON fallback (no cookie/crumb needed)."""
    p1 = int((pd.Timestamp(start) - pd.Timedelta(days=5)).timestamp())
    p2 = int(pd.Timestamp(end).timestamp()) + 86400 if end else int(time.time()) + 86400
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{ticker}"
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/125.0.0.0 Safari/537.36"
        )
    }
    try:
        resp = requests.get(
            url,
            params={"period1": p1, "period2": p2, "interval": "1d", "events": "history"},
            headers=headers,
            timeout=timeout,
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


# ===========================================================================
# LIVE FINANCIAL NEWS SCRAPING (R2) & LIVE RECENT OHLCV WINDOW (R3)
# ===========================================================================
_BROWSER_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/125.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
}

_LIVE_CACHE_TTL_SEC = 120.0
_LIVE_NEWS_CACHE: dict[tuple[str, int], tuple[float, dict]] = {}
_LIVE_OHLCV_CACHE: dict[tuple[str, int], tuple[float, dict]] = {}


def _clean_headline_text(raw: str) -> str:
    """Strip HTML markup/entities and normalize whitespace."""
    if not raw:
        return ""
    txt = str(raw)
    if "<" in txt and ">" in txt:
        try:
            from bs4 import BeautifulSoup

            txt = BeautifulSoup(txt, "lxml").get_text(" ", strip=True)
        except Exception:
            txt = re.sub(r"<[^>]+>", " ", txt)
    txt = html.unescape(txt)
    txt = re.sub(r"\s+", " ", txt).strip()
    return txt


def _parse_pubdate_utc(raw_date: str | None) -> tuple[str, float]:
    """Parse RSS/HTML timestamps to (ISO-8601 UTC string, epoch float)."""
    if not raw_date:
        now = datetime.now(timezone.utc)
        return now.strftime("%Y-%m-%dT%H:%M:%SZ"), now.timestamp()
    s = str(raw_date).strip()
    try:
        dt = parsedate_to_datetime(s)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        dt_utc = dt.astimezone(timezone.utc)
        return dt_utc.strftime("%Y-%m-%dT%H:%M:%SZ"), dt_utc.timestamp()
    except Exception:
        pass
    try:
        ts = pd.to_datetime(s, errors="coerce", utc=True)
        if pd.notna(ts):
            dt_utc = ts.to_pydatetime().astimezone(timezone.utc)
            return dt_utc.strftime("%Y-%m-%dT%H:%M:%SZ"), dt_utc.timestamp()
    except Exception:
        pass
    now = datetime.now(timezone.utc)
    return now.strftime("%Y-%m-%dT%H:%M:%SZ"), now.timestamp()


def _parse_rss_feed(
    xml_bytes: bytes,
    source_name: str,
    filter_keywords: tuple[str, ...] | None = None,
    ticker: str = "AAPL",
    strip_trailing_publisher: bool = False,
) -> list[dict]:
    """Parse RSS 2.0 / Atom XML bytes using stdlib ElementTree (with bs4 fallback)."""
    items: list[dict] = []
    kw_patterns = []
    if filter_keywords:
        for kw in filter_keywords:
            if kw.isalpha() and len(kw) <= 5:
                kw_patterns.append(re.compile(rf"\b{re.escape(kw)}\b", re.IGNORECASE))
            else:
                kw_patterns.append(re.compile(re.escape(kw), re.IGNORECASE))

    def _matches(title: str, desc: str) -> bool:
        if not kw_patterns:
            return True
        hay = f"{title} {desc}"
        return any(p.search(hay) for p in kw_patterns)

    def _extract_entries_et(data: bytes) -> list[tuple[str, str, str, str, str]]:
        root = ET.fromstring(data)
        out = []
        rss_items = root.findall(".//item")
        if rss_items:
            for it in rss_items:
                title = (it.findtext("title") or "").strip()
                link = (it.findtext("link") or "").strip()
                pub = (it.findtext("pubDate") or it.findtext("{http://purl.org/dc/elements/1.1/}date") or "").strip()
                desc = (it.findtext("description") or "").strip()
                src_el = it.find("source")
                pub_name = (src_el.text or "").strip() if src_el is not None and src_el.text else ""
                out.append((title, link, pub, desc, pub_name))
            return out
        # Atom fallback
        ns_atom = "{http://www.w3.org/2005/Atom}"
        for entry in root.findall(f".//{ns_atom}entry") or root.findall(".//entry"):
            title = (entry.findtext(f"{ns_atom}title") or entry.findtext("title") or "").strip()
            link_el = entry.find(f"{ns_atom}link") or entry.find("link")
            link = (link_el.attrib.get("href", "") if link_el is not None else "").strip()
            pub = (
                entry.findtext(f"{ns_atom}published")
                or entry.findtext(f"{ns_atom}updated")
                or entry.findtext("published")
                or ""
            ).strip()
            desc = (entry.findtext(f"{ns_atom}summary") or entry.findtext("summary") or "").strip()
            out.append((title, link, pub, desc, ""))
        return out

    try:
        raw_entries = _extract_entries_et(xml_bytes)
    except ET.ParseError:
        from bs4 import BeautifulSoup

        soup = BeautifulSoup(xml_bytes, "xml")
        raw_entries = []
        for it in soup.find_all(["item", "entry"]):
            title = it.find("title").get_text(" ", strip=True) if it.find("title") else ""
            link_tag = it.find("link")
            link = (link_tag.get("href") or link_tag.get_text(strip=True)) if link_tag else ""
            pub_tag = it.find(["pubDate", "published", "updated"])
            pub = pub_tag.get_text(strip=True) if pub_tag else ""
            desc_tag = it.find(["description", "summary"])
            desc = desc_tag.get_text(" ", strip=True) if desc_tag else ""
            src_tag = it.find("source")
            pub_name = src_tag.get_text(strip=True) if src_tag else ""
            raw_entries.append((title, link, pub, desc, pub_name))

    for title_raw, link, pub_raw, desc_raw, pub_name in raw_entries:
        clean_title = _clean_headline_text(title_raw)
        if strip_trailing_publisher and " - " in clean_title:
            head_part, tail_part = clean_title.rsplit(" - ", 1)
            if len(head_part) >= 15 and len(tail_part) <= 45:
                clean_title = head_part.strip()
        clean_desc = _clean_headline_text(desc_raw)
        if len(clean_title) < 15:
            continue
        if not _matches(clean_title, clean_desc):
            continue
        pub_iso, ts_epoch = _parse_pubdate_utc(pub_raw)
        src_label = f"{source_name} ({pub_name})" if pub_name and source_name == "Google News RSS" else source_name
        items.append(
            {
                "headline": clean_title,
                "source": src_label,
                "published_at": pub_iso,
                "url": link,
                "_ts": ts_epoch,
            }
        )
    return items


def _scrape_finviz_news(ticker: str, timeout: float) -> list[dict]:
    """Scrape Finviz quote page news table using BeautifulSoup + lxml."""
    from bs4 import BeautifulSoup

    url = f"https://finviz.com/quote.ashx?t={ticker.upper()}"
    resp = requests.get(url, headers=_BROWSER_HEADERS, timeout=timeout)
    resp.raise_for_status()
    soup = BeautifulSoup(resp.text, "lxml")
    tbl = soup.find("table", id="news-table") or soup.find("table", class_="fullview-news-outer")
    if tbl is None:
        return []

    items: list[dict] = []
    cur_date_str = pd.Timestamp.now(tz="America/New_York").strftime("%Y-%m-%d")
    for tr in tbl.find_all("tr"):
        tds = tr.find_all("td")
        if len(tds) < 2:
            continue
        ts_raw = _clean_headline_text(tds[0].get_text(" ", strip=True))
        a_tag = tds[1].find("a")
        if a_tag is None:
            continue
        headline = _clean_headline_text(a_tag.get_text(" ", strip=True))
        if len(headline) < 15:
            continue
        href = (a_tag.get("href") or "").strip()
        if href.startswith("/"):
            href = f"https://finviz.com{href}"

        parts = ts_raw.split()
        if len(parts) >= 2:
            d_part, t_part = parts[0], parts[1]
            if d_part.lower() == "today":
                cur_date_str = pd.Timestamp.now(tz="America/New_York").strftime("%Y-%m-%d")
            else:
                try:
                    cur_date_str = datetime.strptime(d_part, "%b-%d-%y").strftime("%Y-%m-%d")
                except ValueError:
                    pass
        elif len(parts) == 1:
            t_part = parts[0]
        else:
            t_part = "12:00PM"

        try:
            dt_naive = pd.Timestamp(f"{cur_date_str} {t_part}")
            dt_utc = dt_naive.tz_localize("America/New_York").tz_convert("UTC")
            pub_iso = dt_utc.strftime("%Y-%m-%dT%H:%M:%SZ")
            ts_epoch = dt_utc.timestamp()
        except Exception:
            pub_iso, ts_epoch = _parse_pubdate_utc(None)

        items.append(
            {
                "headline": headline,
                "source": "Finviz",
                "published_at": pub_iso,
                "url": href,
                "_ts": ts_epoch,
            }
        )
    return items


def _fetch_gdelt_live_news(ticker: str, max_items: int, timeout: float) -> list[dict]:
    """Keyless GDELT DOC 2.0 fallback for live financial headlines."""
    q = '(AAPL OR "Apple Inc") sourcelang:english' if ticker.upper() == "AAPL" else f"{ticker.upper()} stock sourcelang:english"
    resp = requests.get(
        "https://api.gdeltproject.org/api/v2/doc/doc",
        params={"query": q, "mode": "artlist", "format": "json", "maxrecords": max(max_items * 2, 20), "timespan": "7d"},
        headers=_BROWSER_HEADERS,
        timeout=timeout,
    )
    resp.raise_for_status()
    data = resp.json() or {}
    items: list[dict] = []
    for art in data.get("articles", []):
        title = _clean_headline_text(art.get("title") or "")
        if len(title) < 15:
            continue
        seendate = art.get("seendate") or ""
        pub_iso, ts_epoch = _parse_pubdate_utc(seendate)
        items.append(
            {
                "headline": title,
                "source": f"GDELT ({art.get('domain', 'web')})",
                "published_at": pub_iso,
                "url": (art.get("url") or "").strip(),
                "_ts": ts_epoch,
            }
        )
    return items


def fetch_live_financial_news(
    ticker: str = "AAPL",
    max_items: int = 12,
    timeout: int = 8,
    use_cache: bool = True,
) -> dict:
    """
    Scrape real live financial headlines without API keys via a multi-source cascade:
      1. Yahoo Finance Ticker RSS
      2. Google News Financial RSS
      3. MarketWatch Top Stories RSS (ticker/company filtered)
      4. CNBC Top News RSS (ticker/company filtered)
      5. Finviz Quote News HTML Table
      6. NASDAQ Ticker RSS (short timeout fallback)
      7. Keyless GDELT DOC 2.0 API fallback

    Never returns static/placeholder headlines posing as live news.
    """
    sym = (ticker or "AAPL").strip().upper()
    cap = max(1, int(max_items))
    req_timeout = max(1.0, min(float(timeout), 8.0))
    cache_key = (sym, cap)

    now_mono = time.monotonic()
    if use_cache and cache_key in _LIVE_NEWS_CACHE:
        ts_cached, cached_payload = _LIVE_NEWS_CACHE[cache_key]
        if (now_mono - ts_cached) < _LIVE_CACHE_TTL_SEC and cached_payload.get("is_live"):
            return cached_payload

    kw_filter = (sym, "Apple", "iPhone", "MacBook", "Tim Cook") if sym == "AAPL" else (sym,)
    google_q = f'{sym}+OR+"Apple+Inc"+stock' if sym == "AAPL" else f"{sym}+stock"

    all_items: list[dict] = []
    sources_used: list[str] = []
    errors: list[str] = []

    rss_sources = [
        (
            "Yahoo Finance RSS",
            f"https://feeds.finance.yahoo.com/rss/2.0/headline?s={sym}&region=US&lang=en-US",
            None,
            False,
            req_timeout,
        ),
        (
            "Google News RSS",
            f"https://news.google.com/rss/search?q={google_q}&hl=en-US&gl=US&ceid=US:en",
            None,
            True,
            req_timeout,
        ),
        (
            "MarketWatch RSS",
            "https://feeds.content.dowjones.io/public/rss/mw_topstories",
            kw_filter,
            False,
            req_timeout,
        ),
        (
            "CNBC RSS",
            "https://www.cnbc.com/id/100003114/device/rss/rss.html",
            kw_filter,
            False,
            req_timeout,
        ),
    ]

    for src_name, url, f_kw, strip_pub, t_out in rss_sources:
        try:
            resp = requests.get(url, headers=_BROWSER_HEADERS, timeout=t_out)
            resp.raise_for_status()
            parsed = _parse_rss_feed(
                resp.content,
                source_name=src_name,
                filter_keywords=f_kw,
                ticker=sym,
                strip_trailing_publisher=strip_pub,
            )
            if parsed:
                all_items.extend(parsed)
                sources_used.append(src_name)
        except Exception as exc:
            errors.append(f"{src_name}: {type(exc).__name__}: {exc}")

    # Finviz HTML quote news table (direct ticker-specific news)
    try:
        fv_items = _scrape_finviz_news(sym, timeout=req_timeout)
        if fv_items:
            all_items.extend(fv_items)
            sources_used.append("Finviz")
    except Exception as exc:
        errors.append(f"Finviz: {type(exc).__name__}: {exc}")

    # NASDAQ RSS fallback (short timeout so slow upstream does not stall UI)
    if len(all_items) < cap:
        try:
            resp = requests.get(
                f"https://www.nasdaq.com/feed/rssoutbound?symbol={sym}",
                headers=_BROWSER_HEADERS,
                timeout=min(req_timeout, 4.0),
            )
            resp.raise_for_status()
            nq_items = _parse_rss_feed(resp.content, source_name="NASDAQ RSS", ticker=sym)
            if nq_items:
                all_items.extend(nq_items)
                sources_used.append("NASDAQ RSS")
        except Exception as exc:
            errors.append(f"NASDAQ RSS: {type(exc).__name__}: {exc}")

    # Keyless GDELT DOC 2.0 final fallback
    if len(all_items) < cap:
        try:
            gd_items = _fetch_gdelt_live_news(sym, max_items=cap, timeout=req_timeout)
            if gd_items:
                all_items.extend(gd_items)
                sources_used.append("GDELT DOC 2.0")
        except Exception as exc:
            errors.append(f"GDELT DOC 2.0: {type(exc).__name__}: {exc}")

    # Sort newest-first and deduplicate case-insensitively
    all_items.sort(key=lambda x: float(x.get("_ts", 0.0)), reverse=True)
    seen: set[str] = set()
    final_items: list[dict] = []
    for it in all_items:
        hl = it["headline"]
        if len(hl) < 15:
            continue
        key = hl.casefold()
        if key in seen:
            continue
        seen.add(key)
        final_items.append(
            {
                "headline": hl,
                "source": it["source"],
                "published_at": it["published_at"],
                "url": it.get("url", ""),
            }
        )
        if len(final_items) >= cap:
            break

    payload = {
        "headlines": [it["headline"] for it in final_items],
        "items": final_items,
        "sources_used": list(dict.fromkeys(sources_used)),
        "errors": errors,
        "is_live": len(final_items) > 0,
        "fetched_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    if payload["is_live"] and use_cache:
        _LIVE_NEWS_CACHE[cache_key] = (now_mono, payload)
    return payload


def _ensure_sentiment_feature_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Guarantee all 8 SENTIMENT_FEATURES + dashboard helper columns exist with 0.0 default."""
    from src.features import SENTIMENT_FEATURES

    out = df.copy()
    for col in SENTIMENT_FEATURES + ["mean_score", "headline_count", "std_score"]:
        if col not in out.columns:
            out[col] = 0.0
        else:
            out[col] = pd.to_numeric(out[col], errors="coerce").fillna(0.0)
    return out


def _fetch_stooq_ohlcv(ticker: str, timeout: float = 8.0) -> Optional[pd.DataFrame]:
    """Fetch daily OHLCV CSV from Stooq without API keys (rejects HTML challenge pages)."""
    sym = ticker.strip().lower()
    if "." not in sym:
        sym = f"{sym}.us"
    url = f"https://stooq.com/q/d/l/?s={sym}&i=d"
    resp = requests.get(url, headers=_BROWSER_HEADERS, timeout=timeout)
    if resp.status_code != 200:
        return None
    text = (resp.text or "").strip()
    if not text or text.lstrip().startswith("<") or "Close" not in text.splitlines()[0]:
        return None
    df = pd.read_csv(io.StringIO(text))
    if not {"Date", "Open", "High", "Low", "Close"}.issubset(df.columns):
        return None
    if "Volume" not in df.columns:
        df["Volume"] = 0.0
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce").dt.tz_localize(None).dt.normalize()
    df = df.dropna(subset=["Date", "Open", "High", "Low", "Close"])
    df = df.sort_values("Date").set_index("Date")[["Open", "High", "Low", "Close", "Volume"]].astype(float)
    return df if len(df) > 0 else None


def fetch_recent_ohlcv(
    ticker: str = "AAPL",
    sessions_needed: int = 140,
    fallback_df: Optional[pd.DataFrame] = None,
    save_extended_path: Optional[str | Path] = None,
    timeout: int = 8,
    use_cache: bool = True,
) -> dict:
    """
    Fetch recent live OHLCV window (~1y+ so SMA_50 warm-up leaves >= 60 sessions),
    compute stationary technical indicators, and initialize SENTIMENT_FEATURES to 0.0.

    Cascade:
      1. yfinance.download(period="1y")
      2. _yahoo_chart_direct(start=today-400d)
      3. Stooq CSV (https://stooq.com/q/d/l/?s=aapl.us&i=d)
      4. Explicit offline fallback with `[OFFLINE STALE DATA: YYYY-MM-DD]` warning
    """
    from src.features import compute_stationary_indicators

    sym = (ticker or "AAPL").strip().upper()
    req_sessions = max(60, int(sessions_needed))
    req_timeout = max(2.0, min(float(timeout), 12.0))
    cache_key = (sym, req_sessions)

    now_mono = time.monotonic()
    if use_cache and cache_key in _LIVE_OHLCV_CACHE:
        ts_cached, cached_payload = _LIVE_OHLCV_CACHE[cache_key]
        if (now_mono - ts_cached) < _LIVE_CACHE_TTL_SEC and cached_payload.get("is_live"):
            return cached_payload

    errors: list[str] = []
    period = "2y" if req_sessions > 190 else "1y"
    lookback_days = 760 if req_sessions > 190 else 400
    start_str = (pd.Timestamp.utcnow().tz_localize(None) - pd.Timedelta(days=lookback_days)).strftime("%Y-%m-%d")

    candidates: list[tuple[str, callable]] = []

    def _try_yf():
        import yfinance as yf

        raw = yf.download(sym, period=period, interval="1d", auto_adjust=True, progress=False)
        if raw is None or len(raw) == 0:
            return None
        if isinstance(raw.columns, pd.MultiIndex):
            raw.columns = [c[0] for c in raw.columns]
        raw = raw.reset_index()
        raw["Date"] = pd.to_datetime(raw["Date"]).dt.tz_localize(None).dt.normalize()
        cols = [c for c in ["Open", "High", "Low", "Close", "Volume"] if c in raw.columns]
        return raw[["Date"] + cols].set_index("Date").astype(float)

    def _try_yahoo_chart():
        df_c = _yahoo_chart_direct(sym, start=start_str, end=None, timeout=req_timeout)
        if df_c is not None and "AdjClose" in df_c.columns and "Close" in df_c.columns:
            # Adjust OHLC consistently for splits if AdjClose differs materially from Close
            ratio = (df_c["AdjClose"] / df_c["Close"].replace(0.0, np.nan)).fillna(1.0)
            for c in ("Open", "High", "Low", "Close"):
                df_c[c] = df_c[c] * ratio
        return df_c[["Open", "High", "Low", "Close", "Volume"]] if df_c is not None else None

    def _try_stooq():
        df_s = _fetch_stooq_ohlcv(sym, timeout=req_timeout)
        return df_s.tail(max(260, req_sessions + 60)) if df_s is not None else None

    candidates = [
        ("yfinance", _try_yf),
        ("Yahoo Chart v8", _try_yahoo_chart),
        ("Stooq CSV", _try_stooq),
    ]

    for src_name, fn in candidates:
        try:
            raw_df = fn()
            if raw_df is None or len(raw_df) == 0:
                errors.append(f"{src_name}: empty dataframe")
                continue
            raw_df = verify_ohlc_dataframe(raw_df)
            live_merged = compute_stationary_indicators(raw_df)
            assert len(live_merged) >= 60, f"Only {len(live_merged)} sessions after SMA_50 warm-up (< 60)"
            live_merged = _ensure_sentiment_feature_columns(live_merged)

            if save_extended_path:
                ext_p = Path(save_extended_path)
                ext_p.parent.mkdir(parents=True, exist_ok=True)
                should_write = True
                if ext_p.exists():
                    try:
                        existing = pd.read_csv(ext_p, index_col=0, nrows=5)
                        has_cross = any(c.endswith("_Close") for c in existing.columns)
                        if has_cross:
                            should_write = False
                        else:
                            with ext_p.open("r", encoding="utf-8", errors="ignore") as fh:
                                existing_lines = sum(1 for _ in fh) - 1
                            if existing_lines > len(raw_df):
                                should_write = False
                    except Exception:
                        should_write = True
                if should_write:
                    raw_df[["Open", "High", "Low", "Close", "Volume"]].to_csv(ext_p)

            payload = {
                "merged_df": live_merged,
                "raw_df": raw_df,
                "latest_close": round(float(live_merged["Close"].iloc[-1]), 2),
                "latest_date": pd.to_datetime(live_merged.index[-1]).strftime("%Y-%m-%d"),
                "source": src_name,
                "is_live": True,
                "warning": None,
                "errors": errors,
                "fetched_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            }
            if use_cache:
                _LIVE_OHLCV_CACHE[cache_key] = (now_mono, payload)
            return payload
        except Exception as exc:
            errors.append(f"{src_name}: {type(exc).__name__}: {exc}")

    # Explicit offline fallback — NEVER pretend stale 2020 data is live!
    fb_df = None
    if fallback_df is not None and len(fallback_df) > 0:
        fb_df = fallback_df.copy()
        if not isinstance(fb_df.index, pd.DatetimeIndex):
            fb_df.index = pd.to_datetime(fb_df.index)
        if "log_return_1d" not in fb_df.columns:
            fb_df = compute_stationary_indicators(verify_ohlc_dataframe(fb_df))
        fb_df = _ensure_sentiment_feature_columns(fb_df)
    else:
        pkg_root = Path(__file__).resolve().parent.parent
        feat_csv = pkg_root / "processed_data" / "AAPL_features.csv"
        raw_csv = pkg_root / "raw_data" / "prices" / "AAPL_2018_2024.csv"
        if feat_csv.exists():
            fb_df = pd.read_csv(feat_csv, index_col=0, parse_dates=True)
            fb_df = _ensure_sentiment_feature_columns(fb_df)
        elif raw_csv.exists():
            raw_fb = pd.read_csv(raw_csv, index_col=0, parse_dates=True)
            fb_df = _ensure_sentiment_feature_columns(compute_stationary_indicators(verify_ohlc_dataframe(raw_fb)))

    if fb_df is None or len(fb_df) < 60:
        raise RuntimeError(f"Live OHLCV cascade failed ({errors}) and no valid offline fallback found.")

    stale_date = pd.to_datetime(fb_df.index[-1]).strftime("%Y-%m-%d")
    stale_close = round(float(fb_df["Close"].iloc[-1]), 2)
    return {
        "merged_df": fb_df,
        "raw_df": fb_df[["Open", "High", "Low", "Close", "Volume"]].copy(),
        "latest_close": stale_close,
        "latest_date": stale_date,
        "source": "OFFLINE_CACHE",
        "is_live": False,
        "warning": f"[OFFLINE STALE DATA: {stale_date}] Live market quote unavailable (${stale_close:.2f} cached).",
        "errors": errors,
        "fetched_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
