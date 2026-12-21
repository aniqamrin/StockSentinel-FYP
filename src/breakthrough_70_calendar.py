"""
StockSentinel -- Calendar Anomalies, Turn-of-Month, Post-Shock Mean Reversion
and Volatility-Normalized Trend Regimes (strictly causal)
-----------------------------------------------------------------------------
Assets  : AAPL, SPY, QQQ (daily, 2015-2026, `raw_data/prices/AAPL_ohlcv_extended.csv`)
Protocol: Chronological expanding walk-forward CV, purged by target horizon H
          (`make_purged_walkforward_splits`), 7 folds.

Strict anti-leakage guarantees:
  - Every calendar feature at row t is a pure deterministic function of date[t]
    and the rule-based NYSE holiday calendar (no future row peeking, no future
    price peeking).
  - Every rolling price, volatility, trend, and macro feature at row t uses rows
    <= t only. `build_causal_calendar_features(df)` is verified prefix-invariant.
  - VIX percentile thresholds (`train_p80`), scalers (`RobustScaler`), ML model
    parameters, blend weights, and selective abstention cutoffs are fitted
    strictly on `train_idx` / `val_idx`. Test folds are only ever transformed
    and evaluated.
  - Multiple-testing transparency: Benjamini-Hochberg FDR q-values are reported
    alongside one-sided binomial p-values against 50%, unconditional OOS base
    rate, and regime-conditioned OOS base rate.

Output: results/breakthrough_70_calendar.json
"""

from __future__ import annotations

import datetime as dt
import json
import math
import os
import sys
import time
import warnings
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".mpl_cache"))
# Single-threaded BLAS / OpenMP avoids oversubscription stalls on shared machines.
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.preprocessing import RobustScaler

warnings.filterwarnings("ignore")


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
    Expanding chronological walk-forward folds with mandatory target purging.
    Identical logic to `src.advanced_targets.make_purged_walkforward_splits`,
    inlined here so this module does not import heavy deep-learning stacks.

    For a target at row t looking forward to t + horizon:
      - every t in train_idx satisfies t + horizon <= val_idx[0]
      - every t in val_idx   satisfies t + horizon <= test_idx[0]
      - every t in test_idx  satisfies t + horizon <  n_rows
    """
    if horizon < 1:
        raise ValueError(f"horizon must be >= 1, got {horizon}")
    max_valid_t = n_rows - horizon - 1
    if max_valid_t <= initial_train_val + min_idx:
        raise ValueError("Not enough rows for the requested split configuration")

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

DATA_PATH = ROOT / "raw_data" / "prices" / "AAPL_ohlcv_extended.csv"
OUT_PATH = ROOT / "results" / "breakthrough_70_calendar.json"

TICKERS = {"AAPL": "Close", "SPY": "SPY_Close", "QQQ": "QQQ_Close"}
N_FOLDS = 7
MIN_IDX = 260
INITIAL_TRAIN_VAL = 1000
TEST_STEP = 235
SEED = 42
TARGET_PCT = 70.0
MIN_N_RULE = 20
MIN_N_ML = 40

RULE_HORIZONS = [1, 3, 5]
ML_HORIZONS = [1, 5, 10, 20]
SHOCK_KS = [1.5, 2.0]
SELECTIVE_COVERAGES = [1.0, 0.80, 0.60, 0.40, 0.25]

CALENDAR_COLS = [
    "is_monday",
    "is_tuesday",
    "is_wednesday",
    "is_thursday",
    "is_friday",
    "month_sin",
    "month_cos",
    "is_quarter_end_month",
    "tdom_from_start",
    "td_to_month_end",
    "is_last_1_td_of_month",
    "is_first_3_td_of_month",
    "is_tom_window",
    "is_tom_ext_window",
    "is_pre_holiday",
    "is_post_holiday",
    "is_opex_week",
    "is_month_first_half",
    "is_january",
    "is_nov_apr",
]

CONTEXT_COLS = [
    "ret_1d",
    "ret_2d",
    "ret_3d",
    "ret_5d",
    "ret_10d",
    "ret_20d",
    "ret_60d",
    "rv_5d_daily",
    "rv_20d_daily",
    "rv_20d_ann",
    "rv_60d_ann",
    "rv_ratio_5_20",
    "ret_1d_z20",
    "ret_3d_z20",
    "ret_5d_z20",
    "px_ema50",
    "px_sma200",
    "ema50_sma200_spread",
    "above_sma200",
    "ema50_gt_sma200",
    "drawdown_20",
    "drawdown_60",
    "drawdown_252",
    "rsi_2",
    "rsi_14",
    "down_streak",
    "up_streak",
    "vix_log",
    "vix_z252",
    "vix_chg_1d",
    "vix_chg_5d",
    "tnx_chg_5d",
]

COMBO_COLS = CALENDAR_COLS + CONTEXT_COLS


# ===========================================================================
# Pure deterministic NYSE calendar helpers (zero future-row / price peeking)
# ===========================================================================
_HOLIDAY_CACHE: dict[int, frozenset[dt.date]] = {}


def _easter_sunday(year: int) -> dt.date:
    """Anonymous Gregorian algorithm for Easter Sunday."""
    a = year % 19
    b = year // 100
    c = year % 100
    d = b // 4
    e = b % 4
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i = c // 4
    k = c % 4
    ell = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * ell) // 451
    month = (h + ell - 7 * m + 114) // 31
    day = ((h + ell - 7 * m + 114) % 31) + 1
    return dt.date(year, month, day)


def _nth_weekday_of_month(year: int, month: int, weekday: int, n: int) -> dt.date:
    first = dt.date(year, month, 1)
    offset = (weekday - first.weekday()) % 7
    return first + dt.timedelta(days=offset + 7 * (n - 1))


def _last_weekday_of_month(year: int, month: int, weekday: int) -> dt.date:
    if month == 12:
        nxt = dt.date(year + 1, 1, 1)
    else:
        nxt = dt.date(year, month + 1, 1)
    last = nxt - dt.timedelta(days=1)
    offset = (last.weekday() - weekday) % 7
    return last - dt.timedelta(days=offset)


def _observed_standard(d: dt.date) -> dt.date:
    if d.weekday() == 5:
        return d - dt.timedelta(days=1)
    if d.weekday() == 6:
        return d + dt.timedelta(days=1)
    return d


def _nyse_holidays(year: int) -> frozenset[dt.date]:
    """Rule-based NYSE full-day holiday calendar for a given calendar year."""
    if year in _HOLIDAY_CACHE:
        return _HOLIDAY_CACHE[year]

    holidays: set[dt.date] = set()

    # New Year's Day: NYSE does not close on prior Dec 31 when Jan 1 falls on Saturday.
    nyd = dt.date(year, 1, 1)
    if nyd.weekday() == 6:
        holidays.add(dt.date(year, 1, 2))
    elif nyd.weekday() < 5:
        holidays.add(nyd)

    # Martin Luther King Jr. Day (3rd Monday of January)
    holidays.add(_nth_weekday_of_month(year, 1, 0, 3))
    # Washington's Birthday / Presidents' Day (3rd Monday of February)
    holidays.add(_nth_weekday_of_month(year, 2, 0, 3))
    # Good Friday (Friday before Easter Sunday)
    holidays.add(_easter_sunday(year) - dt.timedelta(days=2))
    # Memorial Day (last Monday of May)
    holidays.add(_last_weekday_of_month(year, 5, 0))
    # Juneteenth (NYSE holiday starting 2022)
    if year >= 2022:
        holidays.add(_observed_standard(dt.date(year, 6, 19)))
    # Independence Day
    holidays.add(_observed_standard(dt.date(year, 7, 4)))
    # Labor Day (1st Monday of September)
    holidays.add(_nth_weekday_of_month(year, 9, 0, 1))
    # Thanksgiving Day (4th Thursday of November)
    holidays.add(_nth_weekday_of_month(year, 11, 3, 4))
    # Christmas Day
    holidays.add(_observed_standard(dt.date(year, 12, 25)))

    frozen = frozenset(holidays)
    _HOLIDAY_CACHE[year] = frozen
    return frozen


def _is_nyse_trading_day(d: dt.date) -> bool:
    if d.weekday() >= 5:
        return False
    return d not in _nyse_holidays(d.year)


def _next_weekday(d: dt.date) -> dt.date:
    cur = d + dt.timedelta(days=1)
    while cur.weekday() >= 5:
        cur += dt.timedelta(days=1)
    return cur


def _prev_weekday(d: dt.date) -> dt.date:
    cur = d - dt.timedelta(days=1)
    while cur.weekday() >= 5:
        cur -= dt.timedelta(days=1)
    return cur


def _next_nyse_trading_day(d: dt.date) -> dt.date:
    cur = d + dt.timedelta(days=1)
    while not _is_nyse_trading_day(cur):
        cur += dt.timedelta(days=1)
    return cur


def _prev_nyse_trading_day(d: dt.date) -> dt.date:
    cur = d - dt.timedelta(days=1)
    while not _is_nyse_trading_day(cur):
        cur -= dt.timedelta(days=1)
    return cur


def _month_end_date(year: int, month: int) -> dt.date:
    if month == 12:
        return dt.date(year + 1, 1, 1) - dt.timedelta(days=1)
    return dt.date(year, month + 1, 1) - dt.timedelta(days=1)


def _date_calendar_record(d: dt.date) -> dict[str, float]:
    """Compute strictly deterministic calendar features for a single date."""
    dow = d.weekday()
    month = d.month

    # Trading-day index from start of month (1-based)
    tdom_start = 0
    cur = dt.date(d.year, d.month, 1)
    while cur <= d:
        if _is_nyse_trading_day(cur):
            tdom_start += 1
        cur += dt.timedelta(days=1)

    # Trading days remaining in month after d (0 => last NYSE trading day of month)
    mend = _month_end_date(d.year, d.month)
    td_rem = 0
    cur = d + dt.timedelta(days=1)
    while cur <= mend:
        if _is_nyse_trading_day(cur):
            td_rem += 1
        cur += dt.timedelta(days=1)

    is_last_1 = 1.0 if td_rem == 0 else 0.0
    is_first_3 = 1.0 if (1 <= tdom_start <= 3) else 0.0
    is_tom = 1.0 if (td_rem == 0 or tdom_start <= 3) else 0.0
    is_tom_ext = 1.0 if (td_rem <= 2 or tdom_start <= 3) else 0.0

    # Pre-holiday: next Mon-Fri weekday is an NYSE holiday (including Fri before Mon holiday)
    is_pre_hol = 1.0 if _next_nyse_trading_day(d) > _next_weekday(d) else 0.0
    is_post_hol = 1.0 if _prev_nyse_trading_day(d) < _prev_weekday(d) else 0.0

    # Options expiration week: week (Mon-Fri) containing the 3rd Friday of the month
    third_fri = _nth_weekday_of_month(d.year, d.month, 4, 3)
    opex_mon = third_fri - dt.timedelta(days=4)
    is_opex = 1.0 if (opex_mon <= d <= third_fri) else 0.0

    angle = 2.0 * math.pi * (month - 1) / 12.0
    return {
        "dow": float(dow),
        "month": float(month),
        "is_monday": 1.0 if dow == 0 else 0.0,
        "is_tuesday": 1.0 if dow == 1 else 0.0,
        "is_wednesday": 1.0 if dow == 2 else 0.0,
        "is_thursday": 1.0 if dow == 3 else 0.0,
        "is_friday": 1.0 if dow == 4 else 0.0,
        "month_sin": math.sin(angle),
        "month_cos": math.cos(angle),
        "is_quarter_end_month": 1.0 if month in (3, 6, 9, 12) else 0.0,
        "tdom_from_start": float(tdom_start),
        "td_to_month_end": float(td_rem),
        "is_last_1_td_of_month": is_last_1,
        "is_first_3_td_of_month": is_first_3,
        "is_tom_window": is_tom,
        "is_tom_ext_window": is_tom_ext,
        "is_pre_holiday": is_pre_hol,
        "is_post_holiday": is_post_hol,
        "is_opex_week": is_opex,
        "is_month_first_half": 1.0 if tdom_start <= 10 else 0.0,
        "is_january": 1.0 if month == 1 else 0.0,
        "is_nov_apr": 1.0 if month in (11, 12, 1, 2, 3, 4) else 0.0,
    }


def _compute_rsi_causal(close: pd.Series, period: int) -> pd.Series:
    """Strictly causal Wilder-smoothed RSI using rows <= t only."""
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    alpha = 1.0 / float(period)
    avg_gain = gain.ewm(alpha=alpha, adjust=False, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=alpha, adjust=False, min_periods=period).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    # Pure upside with zero loss -> RSI 100; zero gain & zero loss -> 50
    both_zero = (avg_gain == 0.0) & (avg_loss == 0.0)
    only_gain = (avg_gain > 0.0) & (avg_loss == 0.0)
    rsi = rsi.where(~only_gain, 100.0)
    rsi = rsi.where(~both_zero, 50.0)
    return rsi


def _compute_streaks_causal(ret_1d: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    """Strictly causal consecutive down/up day streaks ending at row t."""
    vals = ret_1d.to_numpy(dtype=float)
    n = len(vals)
    dn = np.zeros(n, dtype=float)
    up = np.zeros(n, dtype=float)
    for i in range(n):
        v = vals[i]
        if not math.isfinite(v):
            dn[i] = np.nan
            up[i] = np.nan
            continue
        prev_dn = dn[i - 1] if i > 0 and math.isfinite(dn[i - 1]) else 0.0
        prev_up = up[i - 1] if i > 0 and math.isfinite(up[i - 1]) else 0.0
        if v < 0.0:
            dn[i] = prev_dn + 1.0
            up[i] = 0.0
        elif v > 0.0:
            up[i] = prev_up + 1.0
            dn[i] = 0.0
        else:
            dn[i] = 0.0
            up[i] = 0.0
    return dn, up


# ===========================================================================
# Public strictly causal feature builder (prefix-invariant)
# ===========================================================================
def build_causal_calendar_features(df: pd.DataFrame, close_col: str = "Close") -> pd.DataFrame:
    """
    Build strictly causal calendar, trend, volatility, and shock features.

    Every entry at row t depends exclusively on date[t] (via deterministic NYSE
    holiday rules) and market observations at rows <= t. Calling this function
    on `df.iloc[:k]` reproduces `build_causal_calendar_features(df).iloc[:k]`
    exactly for every prefix length k.
    """
    if "Date" in df.columns:
        ts = pd.to_datetime(df["Date"])
    else:
        ts = pd.to_datetime(df.index)

    dates = [d.date() for d in ts]
    cal_rows = [_date_calendar_record(d) for d in dates]
    out = pd.DataFrame(cal_rows, index=df.index)

    close = df[close_col].astype(float)
    r1 = close.pct_change()
    out["ret_1d"] = r1
    for k in (2, 3, 5, 10, 20, 60):
        out[f"ret_{k}d"] = close.pct_change(k)

    rv5_d = r1.rolling(5, min_periods=5).std()
    rv20_d = r1.rolling(20, min_periods=20).std()
    rv60_d = r1.rolling(60, min_periods=60).std()
    out["rv_5d_daily"] = rv5_d
    out["rv_20d_daily"] = rv20_d
    out["rv_20d_ann"] = rv20_d * math.sqrt(252.0)
    out["rv_60d_ann"] = rv60_d * math.sqrt(252.0)
    out["rv_ratio_5_20"] = rv5_d / rv20_d.replace(0.0, np.nan)

    out["ret_1d_z20"] = r1 / rv20_d.replace(0.0, np.nan)
    out["ret_3d_z20"] = out["ret_3d"] / (rv20_d.replace(0.0, np.nan) * math.sqrt(3.0))
    out["ret_5d_z20"] = out["ret_5d"] / (rv20_d.replace(0.0, np.nan) * math.sqrt(5.0))

    ema50 = close.ewm(span=50, adjust=False, min_periods=50).mean()
    sma200 = close.rolling(200, min_periods=200).mean()
    out["px_ema50"] = close / ema50 - 1.0
    out["px_sma200"] = close / sma200 - 1.0
    out["ema50_sma200_spread"] = ema50 / sma200 - 1.0
    out["above_sma200"] = np.where(sma200.notna(), (close > sma200).astype(float), np.nan)
    out["ema50_gt_sma200"] = np.where(
        ema50.notna() & sma200.notna(), (ema50 > sma200).astype(float), np.nan
    )

    out["drawdown_20"] = close / close.rolling(20, min_periods=20).max() - 1.0
    out["drawdown_60"] = close / close.rolling(60, min_periods=60).max() - 1.0
    out["drawdown_252"] = close / close.rolling(252, min_periods=252).max() - 1.0

    out["rsi_2"] = _compute_rsi_causal(close, 2)
    out["rsi_14"] = _compute_rsi_causal(close, 14)
    dn_streak, up_streak = _compute_streaks_causal(r1)
    out["down_streak"] = dn_streak
    out["up_streak"] = up_streak

    out["shock_dn_1p5"] = np.where(
        r1.notna() & rv20_d.notna(), (r1 <= -1.5 * rv20_d).astype(float), np.nan
    )
    out["shock_dn_2p0"] = np.where(
        r1.notna() & rv20_d.notna(), (r1 <= -2.0 * rv20_d).astype(float), np.nan
    )

    if "VIX_Close" in df.columns:
        vix = df["VIX_Close"].astype(float)
        vix_mean_252 = vix.rolling(252, min_periods=252).mean()
        vix_std_252 = vix.rolling(252, min_periods=252).std().replace(0.0, np.nan)
        out["vix_close"] = vix
        out["vix_log"] = np.log(vix.clip(lower=1e-6))
        out["vix_z252"] = (vix - vix_mean_252) / vix_std_252
        out["vix_chg_1d"] = np.log(vix.clip(lower=1e-6)).diff(1)
        out["vix_chg_5d"] = np.log(vix.clip(lower=1e-6)).diff(5)
    else:
        for col in ("vix_close", "vix_log", "vix_z252", "vix_chg_1d", "vix_chg_5d"):
            out[col] = np.nan

    if "TNX_Close" in df.columns:
        tnx = df["TNX_Close"].astype(float)
        out["tnx_chg_5d"] = tnx.diff(5)
    else:
        out["tnx_chg_5d"] = np.nan

    out = out.replace([np.inf, -np.inf], np.nan)
    return out


# ===========================================================================
# Verification & statistics helpers
# ===========================================================================
def verify_prefix_invariance(df: pd.DataFrame) -> dict[str, Any]:
    """Assert build_causal_calendar_features(df[:k]) == full[:k] at multiple cuts."""
    cuts = [300, 650, 1200, 2000, 2750]
    cuts = [c for c in cuts if c < len(df)]
    full = build_causal_calendar_features(df, close_col="Close")
    max_diff = 0.0
    mismatched_cols: list[str] = []

    for c in cuts:
        part = build_causal_calendar_features(df.iloc[:c].copy(), close_col="Close")
        ref = full.iloc[:c]
        for col in full.columns:
            a = part[col].to_numpy(dtype=float)
            b = ref[col].to_numpy(dtype=float)
            nan_match = np.isnan(a) == np.isnan(b)
            if not np.all(nan_match):
                mismatched_cols.append(f"{col}@cut{c}(nan)")
                continue
            valid = ~np.isnan(a)
            if valid.any():
                diff = float(np.max(np.abs(a[valid] - b[valid])))
                if diff > max_diff:
                    max_diff = diff
                if diff > 1e-12:
                    mismatched_cols.append(f"{col}@cut{c}({diff:.3e})")

    return {
        "passed": len(mismatched_cols) == 0,
        "cuts_tested": cuts,
        "max_abs_diff": _f(max_diff, 12),
        "mismatched_cols": mismatched_cols,
    }


def audit_nyse_calendar(df: pd.DataFrame) -> dict[str, Any]:
    """Compare deterministic NYSE holiday rules against observed trading dates."""
    obs = set(pd.to_datetime(df["Date"]).dt.date)
    start, end = min(obs), max(obs)
    expected: set[dt.date] = set()
    cur = start
    while cur <= end:
        if _is_nyse_trading_day(cur):
            expected.add(cur)
        cur += dt.timedelta(days=1)

    extra_closures = sorted(str(d) for d in (expected - obs))
    unexpected_open = sorted(str(d) for d in (obs - expected))
    match_rate = 100.0 * (1.0 - (len(extra_closures) + len(unexpected_open)) / max(len(expected), 1))
    return {
        "date_start": str(start),
        "date_end": str(end),
        "observed_days": len(obs),
        "rule_expected_days": len(expected),
        "match_rate_pct": _f(match_rate, 3),
        "extra_closures_not_in_rule": extra_closures,
        "unexpected_open_days": unexpected_open,
    }


def _f(x: Any, nd: int = 4) -> float | None:
    if x is None:
        return None
    val = float(x)
    if not math.isfinite(val):
        return None
    return round(val, nd)


def _binom_p_greater(k: int, n: int, p0: float) -> float | None:
    if n <= 0:
        return None
    p0 = min(max(float(p0), 1e-6), 1.0 - 1e-6)
    return float(stats.binomtest(int(k), int(n), p0, alternative="greater").pvalue)


def _mcc(y: np.ndarray, pred: np.ndarray) -> float:
    tp = float(np.sum((y == 1) & (pred == 1)))
    tn = float(np.sum((y == 0) & (pred == 0)))
    fp = float(np.sum((y == 0) & (pred == 1)))
    fn = float(np.sum((y == 1) & (pred == 0)))
    denom = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return 0.0 if denom == 0.0 else (tp * tn - fp * fn) / denom


def _profit_factor(rets: np.ndarray) -> float | None:
    if len(rets) == 0:
        return None
    gains = float(rets[rets > 0.0].sum())
    losses = float(-rets[rets < 0.0].sum())
    if losses == 0.0:
        return None if gains == 0.0 else 999.0
    return gains / losses


def _bh_fdr(pvals: list[float | None]) -> list[float | None]:
    """Benjamini-Hochberg FDR adjusted q-values preserving None positions."""
    valid_idx = [i for i, p in enumerate(pvals) if p is not None and math.isfinite(p)]
    out: list[float | None] = [None] * len(pvals)
    m = len(valid_idx)
    if m == 0:
        return out
    order = sorted(valid_idx, key=lambda i: float(pvals[i]))  # type: ignore[arg-type]
    q_sorted = np.empty(m, dtype=float)
    for rank, idx in enumerate(order, start=1):
        q_sorted[rank - 1] = float(pvals[idx]) * m / rank  # type: ignore[arg-type]
    for j in range(m - 2, -1, -1):
        q_sorted[j] = min(q_sorted[j], q_sorted[j + 1])
    q_sorted = np.clip(q_sorted, 0.0, 1.0)
    for rank_idx, orig_idx in enumerate(order):
        out[orig_idx] = _f(q_sorted[rank_idx], 6)
    return out


def _cooldown_select(indices: np.ndarray, horizon: int) -> np.ndarray:
    """Strictly causal H-bar cooldown selection on sorted integer row indices."""
    chosen: list[int] = []
    last_idx = -10**9
    for idx in indices:
        ii = int(idx)
        if ii >= last_idx + horizon:
            chosen.append(ii)
            last_idx = ii
    return np.array(chosen, dtype=int)


def _first_per_month_select(indices: np.ndarray, ym_keys: list[str]) -> np.ndarray:
    """Strictly causal first triggered observation per calendar YYYY-MM."""
    seen: set[str] = set()
    chosen: list[int] = []
    for idx in indices:
        ym = ym_keys[int(idx)]
        if ym not in seen:
            seen.add(ym)
            chosen.append(int(idx))
    return np.array(chosen, dtype=int)


def _eval_long_rule(
    sel_idx: np.ndarray,
    all_oos_idx: np.ndarray,
    regime_oos_idx: np.ndarray,
    y_all: np.ndarray,
    fwd_ret_all: np.ndarray,
    fold_map: dict[int, int],
) -> dict[str, Any]:
    """Evaluate a long-only directional rule against 50%, unconditional OOS, and regime base rates."""
    n_oos = len(all_oos_idx)
    base_all = float(y_all[all_oos_idx].mean()) if n_oos else 0.5
    base_reg = float(y_all[regime_oos_idx].mean()) if len(regime_oos_idx) else base_all
    mean_ret_all = float(fwd_ret_all[all_oos_idx].mean()) if n_oos else 0.0
    mean_ret_reg = float(fwd_ret_all[regime_oos_idx].mean()) if len(regime_oos_idx) else mean_ret_all

    n = int(len(sel_idx))
    if n == 0:
        return {
            "N": 0,
            "coverage_pct": 0.0,
            "DirAcc_pct": None,
            "BalAcc_full_oos_pct": 50.0,
            "base_all_pct": _f(100.0 * base_all, 2),
            "base_regime_pct": _f(100.0 * base_reg, 2),
            "lift_vs_base_pp": None,
            "lift_vs_regime_pp": None,
            "p_vs_50": None,
            "p_vs_base": None,
            "p_vs_regime_base": None,
            "mean_ret_pct": None,
            "median_ret_pct": None,
            "mean_ret_all_pct": _f(100.0 * mean_ret_all, 4),
            "mean_ret_regime_pct": _f(100.0 * mean_ret_reg, 4),
            "excess_ret_vs_all_pct": None,
            "excess_ret_vs_regime_pct": None,
            "profit_factor": None,
            "per_fold": [],
        }

    ys = y_all[sel_idx]
    rets = fwd_ret_all[sel_idx]
    wins = int(ys.sum())
    acc = wins / n

    # Balanced accuracy of the trigger indicator evaluated over ALL OOS days
    sel_set = set(int(i) for i in sel_idx)
    pred_full = np.array([1 if int(i) in sel_set else 0 for i in all_oos_idx], dtype=int)
    y_full = y_all[all_oos_idx]
    bal_full = balanced_accuracy_score(y_full, pred_full) if len(np.unique(y_full)) > 1 else 0.5

    # Per-fold breakdown
    per_fold: list[dict[str, Any]] = []
    fold_groups: dict[int, list[int]] = {}
    for idx in sel_idx:
        fid = fold_map[int(idx)]
        fold_groups.setdefault(fid, []).append(int(idx))
    for fid in sorted(fold_groups.keys()):
        f_idx = np.array(fold_groups[fid], dtype=int)
        per_fold.append(
            {
                "fold": fid,
                "N": int(len(f_idx)),
                "DirAcc_pct": _f(100.0 * float(y_all[f_idx].mean()), 2),
                "mean_ret_pct": _f(100.0 * float(fwd_ret_all[f_idx].mean()), 4),
            }
        )

    return {
        "N": n,
        "coverage_pct": _f(100.0 * n / max(n_oos, 1), 2),
        "wins": wins,
        "DirAcc_pct": _f(100.0 * acc, 2),
        "BalAcc_full_oos_pct": _f(100.0 * bal_full, 2),
        "base_all_pct": _f(100.0 * base_all, 2),
        "base_regime_pct": _f(100.0 * base_reg, 2),
        "lift_vs_base_pp": _f(100.0 * (acc - base_all), 2),
        "lift_vs_regime_pp": _f(100.0 * (acc - base_reg), 2),
        "p_vs_50": _f(_binom_p_greater(wins, n, 0.5), 6),
        "p_vs_base": _f(_binom_p_greater(wins, n, base_all), 6),
        "p_vs_regime_base": _f(_binom_p_greater(wins, n, base_reg), 6),
        "mean_ret_pct": _f(100.0 * float(rets.mean()), 4),
        "median_ret_pct": _f(100.0 * float(np.median(rets)), 4),
        "mean_ret_all_pct": _f(100.0 * mean_ret_all, 4),
        "mean_ret_regime_pct": _f(100.0 * mean_ret_reg, 4),
        "excess_ret_vs_all_pct": _f(100.0 * (float(rets.mean()) - mean_ret_all), 4),
        "excess_ret_vs_regime_pct": _f(100.0 * (float(rets.mean()) - mean_ret_reg), 4),
        "profit_factor": _f(_profit_factor(rets), 3),
        "per_fold": per_fold,
    }


def _build_oos_context(
    feats: pd.DataFrame, close: np.ndarray, horizon: int
) -> dict[str, Any]:
    """Run purged walk-forward splits to attach train-only VIX p80 to every OOS test row."""
    n = len(feats)
    splits = make_purged_walkforward_splits(
        n, INITIAL_TRAIN_VAL, TEST_STEP, horizon, min_idx=MIN_IDX, max_folds=N_FOLDS
    )
    fwd_ret = np.full(n, np.nan, dtype=float)
    fwd_ret[: n - horizon] = close[horizon:] / close[: n - horizon] - 1.0
    y_all = np.where(np.isfinite(fwd_ret), (fwd_ret > 0.0).astype(int), -1)

    vix = feats["vix_close"].to_numpy(dtype=float)
    above_sma200 = feats["above_sma200"].to_numpy(dtype=float) == 1.0

    oos_idx_list: list[np.ndarray] = []
    vix_ok_flag = np.zeros(n, dtype=bool)
    fold_map: dict[int, int] = {}
    fold_vix_p80: list[dict[str, Any]] = []

    for sp in splits:
        tr, te = sp["train_idx"], sp["test_idx"]
        vix_tr = vix[tr]
        vix_p80 = float(np.nanpercentile(vix_tr, 80.0)) if np.isfinite(vix_tr).any() else math.inf
        vix_ok_flag[te] = vix[te] < vix_p80
        oos_idx_list.append(te)
        for ii in te:
            fold_map[int(ii)] = int(sp["fold"])
        fold_vix_p80.append({"fold": int(sp["fold"]), "train_vix_p80": _f(vix_p80, 2)})

    all_oos = np.sort(np.unique(np.concatenate(oos_idx_list)))
    regime_mask = above_sma200 & vix_ok_flag
    regime_oos = all_oos[regime_mask[all_oos]]
    sma_oos = all_oos[above_sma200[all_oos]]

    return {
        "splits": splits,
        "all_oos": all_oos,
        "regime_oos": regime_oos,
        "sma_oos": sma_oos,
        "vix_ok_flag": vix_ok_flag,
        "above_sma200": above_sma200,
        "regime_mask": regime_mask,
        "y_all": y_all,
        "fwd_ret": fwd_ret,
        "fold_map": fold_map,
        "fold_vix_p80": fold_vix_p80,
    }


# ===========================================================================
# Track 1: Turn-of-Month (TOM) Window
# ===========================================================================
def run_tom_track(
    ticker: str, feats: pd.DataFrame, close: np.ndarray, ym_keys: list[str]
) -> dict[str, Any]:
    tom_win = feats["is_tom_window"].to_numpy(dtype=float) == 1.0
    tom_ext = feats["is_tom_ext_window"].to_numpy(dtype=float) == 1.0
    tom_entry = feats["is_last_1_td_of_month"].to_numpy(dtype=float) == 1.0
    first_3 = feats["is_first_3_td_of_month"].to_numpy(dtype=float) == 1.0

    results: dict[str, Any] = {}
    for H in RULE_HORIZONS:
        ctx = _build_oos_context(feats, close, H)
        all_oos = ctx["all_oos"]
        reg_oos = ctx["regime_oos"]
        reg_mask = ctx["regime_mask"]
        y_all = ctx["y_all"]
        fwd_ret = ctx["fwd_ret"]
        fmap = ctx["fold_map"]

        def _sel(cond: np.ndarray) -> np.ndarray:
            return all_oos[cond[all_oos]]

        # Primary: TOM window (-1..+3) conditioned on Close > SMA200 & VIX < train_p80
        sel_reg_tom = _sel(tom_win & reg_mask)
        # Non-overlapping monthly variants
        sel_reg_tom_first_mo = _first_per_month_select(sel_reg_tom, ym_keys)
        sel_reg_last1 = _sel(tom_entry & reg_mask)
        sel_uncond_tom = _sel(tom_win)
        sel_uncond_last1 = _sel(tom_entry)
        sel_uncond_tom_first_mo = _first_per_month_select(sel_uncond_tom, ym_keys)
        sel_sma_tom = _sel(tom_win & ctx["above_sma200"])
        sel_first3_reg = _sel(first_3 & reg_mask)
        sel_ext_reg = _sel(tom_ext & reg_mask)
        sel_non_tom_reg = _sel((~tom_win) & reg_mask)

        # Also evaluate TOM basket strictly non-overlapping per month (enter last TD, exit +H)
        results[f"H{H}"] = {
            "n_folds": len(ctx["splits"]),
            "n_oos_days": int(len(all_oos)),
            "fold_vix_p80": ctx["fold_vix_p80"],
            "tom_window_reg_all_days": _eval_long_rule(
                sel_reg_tom, all_oos, reg_oos, y_all, fwd_ret, fmap
            ),
            "tom_window_reg_monthly_first": _eval_long_rule(
                sel_reg_tom_first_mo, all_oos, reg_oos, y_all, fwd_ret, fmap
            ),
            "tom_last1_td_reg_monthly": _eval_long_rule(
                sel_reg_last1, all_oos, reg_oos, y_all, fwd_ret, fmap
            ),
            "tom_first3_td_reg": _eval_long_rule(
                sel_first3_reg, all_oos, reg_oos, y_all, fwd_ret, fmap
            ),
            "tom_window_sma200_only": _eval_long_rule(
                sel_sma_tom, all_oos, ctx["sma_oos"], y_all, fwd_ret, fmap
            ),
            "tom_window_uncond_all_days": _eval_long_rule(
                sel_uncond_tom, all_oos, reg_oos, y_all, fwd_ret, fmap
            ),
            "tom_window_uncond_monthly_first": _eval_long_rule(
                sel_uncond_tom_first_mo, all_oos, reg_oos, y_all, fwd_ret, fmap
            ),
            "tom_last1_td_uncond_monthly": _eval_long_rule(
                sel_uncond_last1, all_oos, reg_oos, y_all, fwd_ret, fmap
            ),
            "tom_ext_m3_p3_reg_all_days": _eval_long_rule(
                sel_ext_reg, all_oos, reg_oos, y_all, fwd_ret, fmap
            ),
            "non_tom_reg_control": _eval_long_rule(
                sel_non_tom_reg, all_oos, reg_oos, y_all, fwd_ret, fmap
            ),
        }
    return results


# ===========================================================================
# Track 2: Post-Large-Down-Day Mean Reversion (strict H-bar cooldown)
# ===========================================================================
def run_post_shock_track(ticker: str, feats: pd.DataFrame, close: np.ndarray) -> dict[str, Any]:
    r1 = feats["ret_1d"].to_numpy(dtype=float)
    rv20 = feats["rv_20d_daily"].to_numpy(dtype=float)
    rsi2 = feats["rsi_2"].to_numpy(dtype=float)

    results: dict[str, Any] = {}
    for k in SHOCK_KS:
        shock = np.isfinite(r1) & np.isfinite(rv20) & (r1 <= -k * rv20)
        k_key = f"k_{str(k).replace('.', 'p')}"
        k_res: dict[str, Any] = {}
        for H in RULE_HORIZONS:
            ctx = _build_oos_context(feats, close, H)
            all_oos = ctx["all_oos"]
            reg_oos = ctx["regime_oos"]
            sma_oos = ctx["sma_oos"]
            above_sma = ctx["above_sma200"]
            reg_mask = ctx["regime_mask"]
            y_all = ctx["y_all"]
            fwd_ret = ctx["fwd_ret"]
            fmap = ctx["fold_map"]

            sel_sma = all_oos[(shock & above_sma)[all_oos]]
            sel_sma_cd = _cooldown_select(sel_sma, H)
            sel_reg = all_oos[(shock & reg_mask)[all_oos]]
            sel_reg_cd = _cooldown_select(sel_reg, H)
            sel_unc = all_oos[shock[all_oos]]
            sel_unc_cd = _cooldown_select(sel_unc, H)

            k_res[f"H{H}"] = {
                "shock_sma200_all": _eval_long_rule(
                    sel_sma, all_oos, sma_oos, y_all, fwd_ret, fmap
                ),
                "shock_sma200_nonoverlap": _eval_long_rule(
                    sel_sma_cd, all_oos, sma_oos, y_all, fwd_ret, fmap
                ),
                "shock_sma200_vixp80_all": _eval_long_rule(
                    sel_reg, all_oos, reg_oos, y_all, fwd_ret, fmap
                ),
                "shock_sma200_vixp80_nonoverlap": _eval_long_rule(
                    sel_reg_cd, all_oos, reg_oos, y_all, fwd_ret, fmap
                ),
                "shock_uncond_all": _eval_long_rule(
                    sel_unc, all_oos, reg_oos, y_all, fwd_ret, fmap
                ),
                "shock_uncond_nonoverlap": _eval_long_rule(
                    sel_unc_cd, all_oos, reg_oos, y_all, fwd_ret, fmap
                ),
            }
        results[k_key] = k_res

    # Exploratory comparison: Connors RSI(2) < 10 inside Close > SMA200 (strict H-bar cooldown)
    rsi_os = np.isfinite(rsi2) & (rsi2 < 10.0)
    rsi_res: dict[str, Any] = {}
    for H in RULE_HORIZONS:
        ctx = _build_oos_context(feats, close, H)
        all_oos = ctx["all_oos"]
        sma_oos = ctx["sma_oos"]
        reg_oos = ctx["regime_oos"]
        sel_sma = all_oos[(rsi_os & ctx["above_sma200"])[all_oos]]
        sel_sma_cd = _cooldown_select(sel_sma, H)
        sel_reg_cd = _cooldown_select(all_oos[(rsi_os & ctx["regime_mask"])[all_oos]], H)
        rsi_res[f"H{H}"] = {
            "rsi2_lt10_sma200_nonoverlap": _eval_long_rule(
                sel_sma_cd, all_oos, sma_oos, ctx["y_all"], ctx["fwd_ret"], ctx["fold_map"]
            ),
            "rsi2_lt10_sma200_vixp80_nonoverlap": _eval_long_rule(
                sel_reg_cd, all_oos, reg_oos, ctx["y_all"], ctx["fwd_ret"], ctx["fold_map"]
            ),
        }
    results["exploratory_rsi2_lt10"] = rsi_res
    return results


# ===========================================================================
# Track 3A: Day-of-Week, Pre-Holiday, OpEx & Seasonal Effects
# ===========================================================================
DOW_NAMES = {0: "Mon", 1: "Tue", 2: "Wed", 3: "Thu", 4: "Fri"}


def run_calendar_effects_track(
    ticker: str, feats: pd.DataFrame, close: np.ndarray
) -> dict[str, Any]:
    dow = feats["dow"].to_numpy(dtype=float)
    pre_hol = feats["is_pre_holiday"].to_numpy(dtype=float) == 1.0
    post_hol = feats["is_post_holiday"].to_numpy(dtype=float) == 1.0
    opex = feats["is_opex_week"].to_numpy(dtype=float) == 1.0
    nov_apr = feats["is_nov_apr"].to_numpy(dtype=float) == 1.0
    jan = feats["is_january"].to_numpy(dtype=float) == 1.0

    dow_out: dict[str, Any] = {}
    holiday_out: dict[str, Any] = {}
    seasonal_out: dict[str, Any] = {}

    for H in RULE_HORIZONS:
        ctx = _build_oos_context(feats, close, H)
        all_oos = ctx["all_oos"]
        reg_oos = ctx["regime_oos"]
        reg_mask = ctx["regime_mask"]
        y_all = ctx["y_all"]
        fwd_ret = ctx["fwd_ret"]
        fmap = ctx["fold_map"]

        h_dow: dict[str, Any] = {}
        for d_idx, d_name in DOW_NAMES.items():
            mask = dow == float(d_idx)
            h_dow[d_name] = {
                "uncond": _eval_long_rule(all_oos[mask[all_oos]], all_oos, reg_oos, y_all, fwd_ret, fmap),
                "regime": _eval_long_rule(
                    all_oos[(mask & reg_mask)[all_oos]], all_oos, reg_oos, y_all, fwd_ret, fmap
                ),
            }
        dow_out[f"H{H}"] = h_dow

        holiday_out[f"H{H}"] = {
            "pre_holiday_uncond": _eval_long_rule(
                _cooldown_select(all_oos[pre_hol[all_oos]], H), all_oos, reg_oos, y_all, fwd_ret, fmap
            ),
            "pre_holiday_regime": _eval_long_rule(
                _cooldown_select(all_oos[(pre_hol & reg_mask)[all_oos]], H),
                all_oos,
                reg_oos,
                y_all,
                fwd_ret,
                fmap,
            ),
            "post_holiday_uncond": _eval_long_rule(
                _cooldown_select(all_oos[post_hol[all_oos]], H), all_oos, reg_oos, y_all, fwd_ret, fmap
            ),
            "post_holiday_regime": _eval_long_rule(
                _cooldown_select(all_oos[(post_hol & reg_mask)[all_oos]], H),
                all_oos,
                reg_oos,
                y_all,
                fwd_ret,
                fmap,
            ),
        }

        seasonal_out[f"H{H}"] = {
            "opex_week_uncond_nonoverlap": _eval_long_rule(
                _cooldown_select(all_oos[opex[all_oos]], H), all_oos, reg_oos, y_all, fwd_ret, fmap
            ),
            "opex_week_regime_nonoverlap": _eval_long_rule(
                _cooldown_select(all_oos[(opex & reg_mask)[all_oos]], H),
                all_oos,
                reg_oos,
                y_all,
                fwd_ret,
                fmap,
            ),
            "nov_apr_uncond_nonoverlap": _eval_long_rule(
                _cooldown_select(all_oos[nov_apr[all_oos]], H), all_oos, reg_oos, y_all, fwd_ret, fmap
            ),
            "may_oct_uncond_nonoverlap": _eval_long_rule(
                _cooldown_select(all_oos[(~nov_apr)[all_oos]], H),
                all_oos,
                reg_oos,
                y_all,
                fwd_ret,
                fmap,
            ),
            "nov_apr_regime_nonoverlap": _eval_long_rule(
                _cooldown_select(all_oos[(nov_apr & reg_mask)[all_oos]], H),
                all_oos,
                reg_oos,
                y_all,
                fwd_ret,
                fmap,
            ),
            "january_uncond_nonoverlap": _eval_long_rule(
                _cooldown_select(all_oos[jan[all_oos]], H), all_oos, reg_oos, y_all, fwd_ret, fmap
            ),
        }

    return {"day_of_week": dow_out, "holidays": holiday_out, "seasonal": seasonal_out}


# ===========================================================================
# Track 3B: Causal ML Combo (Calendar + VIX + EMA50/SMA200 Context)
# ===========================================================================
def _make_lr() -> LogisticRegression:
    return LogisticRegression(penalty="l2", C=0.2, max_iter=500, solver="lbfgs")


def _make_hgb() -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(
        max_iter=60,
        max_depth=3,
        learning_rate=0.05,
        min_samples_leaf=35,
        l2_regularization=2.0,
        random_state=SEED,
    )


def _fit_predict_proba(model, Xtr: np.ndarray, ytr: np.ndarray, X_list: list[np.ndarray]) -> list[np.ndarray]:
    if len(np.unique(ytr)) < 2:
        c = float(ytr.mean()) if len(ytr) else 0.5
        return [np.full(len(X), c, dtype=float) for X in X_list]
    model.fit(Xtr, ytr)
    return [model.predict_proba(X)[:, 1] for X in X_list]


def _score_clf(
    y: np.ndarray,
    prob: np.ndarray,
    pred: np.ndarray,
    base_pred: np.ndarray,
) -> dict[str, Any]:
    n = int(len(y))
    if n == 0:
        return {"N": 0}
    wins = int((y == pred).sum())
    acc = wins / n
    base_acc = float((y == base_pred).mean())
    up_rate = float(y.mean())
    auc = roc_auc_score(y, prob) if len(np.unique(y)) > 1 else None
    bal = balanced_accuracy_score(y, pred) if len(np.unique(y)) > 1 else None
    return {
        "N": n,
        "Acc_pct": _f(100.0 * acc, 2),
        "BalAcc_pct": _f(100.0 * bal, 2) if bal is not None else None,
        "ROC_AUC": _f(auc, 4) if auc is not None else None,
        "MCC": _f(_mcc(y, pred), 4),
        "base_acc_pct": _f(100.0 * base_acc, 2),
        "up_rate_pct": _f(100.0 * up_rate, 2),
        "lift_vs_base_pp": _f(100.0 * (acc - base_acc), 2),
        "p_vs_50": _f(_binom_p_greater(wins, n, 0.5), 6),
        "p_vs_base": _f(_binom_p_greater(wins, n, base_acc), 6),
    }


def run_ml_combo_track(ticker: str, feats: pd.DataFrame, close: np.ndarray) -> dict[str, Any]:
    n = len(feats)
    feature_sets = {
        "calendar_only": CALENDAR_COLS,
        "context_only": CONTEXT_COLS,
        "calendar_plus_context": COMBO_COLS,
    }
    results: dict[str, Any] = {}

    for H in ML_HORIZONS:
        splits = make_purged_walkforward_splits(
            n, INITIAL_TRAIN_VAL, TEST_STEP, H, min_idx=MIN_IDX, max_folds=N_FOLDS
        )
        fwd_ret = np.full(n, np.nan, dtype=float)
        fwd_ret[: n - H] = close[H:] / close[: n - H] - 1.0
        y_all = np.where(np.isfinite(fwd_ret), (fwd_ret > 0.0).astype(int), -1)

        h_out: dict[str, Any] = {"n_folds": len(splits)}
        print(f"    ML {ticker} H={H}", flush=True)
        for fs_name, cols in feature_sets.items():
            X_raw = feats[cols].to_numpy(dtype=float)

            store: dict[str, dict[str, list[np.ndarray]]] = {
                m: {"y": [], "prob": [], "pred": [], "base": [], "step": [], "tau_sel": {}}
                for m in ("Logistic L2", "HistGB", "Ensemble_LR_HGB")
            }
            for m in store:
                for cov in SELECTIVE_COVERAGES:
                    store[m]["tau_sel"][cov] = []

            fold_acc_ens: list[dict[str, Any]] = []
            for sp in splits:
                tr, va, te = sp["train_idx"], sp["val_idx"], sp["test_idx"]
                # Guard against any residual NaN strictly using train medians
                tr_med = np.nanmedian(X_raw[tr], axis=0)
                tr_med = np.where(np.isfinite(tr_med), tr_med, 0.0)

                def _impute(arr: np.ndarray) -> np.ndarray:
                    bad = ~np.isfinite(arr)
                    if not bad.any():
                        return arr
                    out = arr.copy()
                    rows, cols_b = np.where(bad)
                    out[rows, cols_b] = tr_med[cols_b]
                    return out

                Xtr_i, Xva_i, Xte_i = _impute(X_raw[tr]), _impute(X_raw[va]), _impute(X_raw[te])
                scaler = RobustScaler().fit(Xtr_i)
                Xtr = np.clip(scaler.transform(Xtr_i), -8.0, 8.0)
                Xva = np.clip(scaler.transform(Xva_i), -8.0, 8.0)
                Xte = np.clip(scaler.transform(Xte_i), -8.0, 8.0)

                ytr, yva, yte = y_all[tr], y_all[va], y_all[te]
                maj = int(round(float(ytr.mean())))
                base_te = np.full(len(te), maj, dtype=int)

                lr_va, lr_te = _fit_predict_proba(_make_lr(), Xtr, ytr, [Xva, Xte])
                hg_va, hg_te = _fit_predict_proba(_make_hgb(), Xtr, ytr, [Xva, Xte])

                # Validation-selected blend weight (0.0, 0.25, 0.5, 0.75, 1.0) maximizing val AUC
                best_w = 0.5
                if len(np.unique(yva)) > 1:
                    best_auc = -1.0
                    for w in (0.0, 0.25, 0.5, 0.75, 1.0):
                        blend = w * lr_va + (1.0 - w) * hg_va
                        auc_w = roc_auc_score(yva, blend)
                        if auc_w > best_auc:
                            best_auc = auc_w
                            best_w = w
                ens_va = best_w * lr_va + (1.0 - best_w) * hg_va
                ens_te = best_w * lr_te + (1.0 - best_w) * hg_te

                step_mask = np.zeros(len(te), dtype=bool)
                step_mask[::H] = True

                for m_name, p_va, p_te in (
                    ("Logistic L2", lr_va, lr_te),
                    ("HistGB", hg_va, hg_te),
                    ("Ensemble_LR_HGB", ens_va, ens_te),
                ):
                    pred_te = (p_te >= 0.5).astype(int)
                    store[m_name]["y"].append(yte)
                    store[m_name]["prob"].append(p_te)
                    store[m_name]["pred"].append(pred_te)
                    store[m_name]["base"].append(base_te)
                    store[m_name]["step"].append(step_mask)

                    # Val-only confidence threshold for selective abstention
                    conf_va = np.abs(p_va - 0.5)
                    conf_te = np.abs(p_te - 0.5)
                    for cov in SELECTIVE_COVERAGES:
                        if cov >= 0.999:
                            sel_mask = np.ones(len(te), dtype=bool)
                        else:
                            tau = float(np.quantile(conf_va, 1.0 - cov))
                            sel_mask = conf_te >= tau
                        store[m_name]["tau_sel"][cov].append(sel_mask)

                fold_acc_ens.append(
                    {
                        "fold": int(sp["fold"]),
                        "N": int(len(te)),
                        "Acc_pct": _f(100.0 * float(((ens_te >= 0.5).astype(int) == yte).mean()), 2),
                        "base_pct": _f(100.0 * float((base_te == yte).mean()), 2),
                        "blend_w_lr": best_w,
                    }
                )

            fs_res: dict[str, Any] = {}
            for m_name in ("Logistic L2", "HistGB", "Ensemble_LR_HGB"):
                yy = np.concatenate(store[m_name]["y"])
                pp = np.concatenate(store[m_name]["prob"])
                pd_ = np.concatenate(store[m_name]["pred"])
                bb = np.concatenate(store[m_name]["base"])
                ss = np.concatenate(store[m_name]["step"])

                m_out: dict[str, Any] = {
                    "full_oos": _score_clf(yy, pp, pd_, bb),
                    "nonoverlap_step_H": _score_clf(yy[ss], pp[ss], pd_[ss], bb[ss]),
                }
                if fs_name == "calendar_plus_context":
                    sel_out: dict[str, Any] = {}
                    for cov in SELECTIVE_COVERAGES:
                        sm = np.concatenate(store[m_name]["tau_sel"][cov])
                        cov_key = f"cov_{int(round(cov * 100))}"
                        sel_full = _score_clf(yy[sm], pp[sm], pd_[sm], bb[sm])
                        sel_full["realized_coverage_pct"] = _f(100.0 * float(sm.mean()), 2)
                        sm_no = sm & ss
                        sel_out[cov_key] = {
                            "all": sel_full,
                            "nonoverlap_step_H": _score_clf(
                                yy[sm_no], pp[sm_no], pd_[sm_no], bb[sm_no]
                            ),
                        }
                    m_out["selective"] = sel_out
                    if m_name == "Ensemble_LR_HGB":
                        m_out["per_fold"] = fold_acc_ens
                fs_res[m_name] = m_out
            h_out[fs_name] = fs_res
        results[f"H{H}"] = h_out
    return results


# ===========================================================================
# Cross-asset pooled summary (explicitly notes contemporaneous correlation)
# ===========================================================================
def build_pooled_summary(
    df: pd.DataFrame, feats_by_ticker: dict[str, pd.DataFrame], ym_keys: list[str]
) -> dict[str, Any]:
    """Aggregate identical rule definitions across AAPL, SPY, QQQ (correlated panel note)."""
    out: dict[str, Any] = {
        "caveat": (
            "AAPL, SPY, and QQQ share identical calendar dates and high return correlation "
            "(~0.65-0.93). Pooled N counts asset-date observations, not independent trials; "
            "single-asset p-values remain the primary inference reference."
        ),
        "tom": {},
        "post_shock": {},
        "pre_holiday": {},
    }

    for H in RULE_HORIZONS:
        # TOM
        wins_all = n_all = wins_mo = n_mo = base_all_sum = base_all_n = base_reg_sum = base_reg_n = 0
        rets_mo: list[np.ndarray] = []
        for tkr, col in TICKERS.items():
            close = df[col].to_numpy(dtype=float)
            feats = feats_by_ticker[tkr]
            ctx = _build_oos_context(feats, close, H)
            tom_win = feats["is_tom_window"].to_numpy(dtype=float) == 1.0
            sel = ctx["all_oos"][(tom_win & ctx["regime_mask"])[ctx["all_oos"]]]
            sel_mo = _first_per_month_select(sel, ym_keys)
            wins_all += int(ctx["y_all"][sel].sum())
            n_all += len(sel)
            wins_mo += int(ctx["y_all"][sel_mo].sum())
            n_mo += len(sel_mo)
            rets_mo.append(ctx["fwd_ret"][sel_mo])
            base_all_sum += int(ctx["y_all"][ctx["all_oos"]].sum())
            base_all_n += len(ctx["all_oos"])
            base_reg_sum += int(ctx["y_all"][ctx["regime_oos"]].sum())
            base_reg_n += len(ctx["regime_oos"])
        b_all = base_all_sum / max(base_all_n, 1)
        b_reg = base_reg_sum / max(base_reg_n, 1)
        r_mo = np.concatenate(rets_mo) if rets_mo else np.array([], dtype=float)
        out["tom"][f"H{H}"] = {
            "all_days_N": n_all,
            "all_days_DirAcc_pct": _f(100.0 * wins_all / max(n_all, 1), 2),
            "all_days_p_vs_50": _f(_binom_p_greater(wins_all, n_all, 0.5), 6),
            "all_days_p_vs_base": _f(_binom_p_greater(wins_all, n_all, b_all), 6),
            "all_days_p_vs_regime_base": _f(_binom_p_greater(wins_all, n_all, b_reg), 6),
            "monthly_first_N": n_mo,
            "monthly_first_DirAcc_pct": _f(100.0 * wins_mo / max(n_mo, 1), 2),
            "monthly_first_p_vs_50": _f(_binom_p_greater(wins_mo, n_mo, 0.5), 6),
            "monthly_first_p_vs_base": _f(_binom_p_greater(wins_mo, n_mo, b_all), 6),
            "monthly_first_p_vs_regime_base": _f(_binom_p_greater(wins_mo, n_mo, b_reg), 6),
            "monthly_first_mean_ret_pct": _f(100.0 * float(r_mo.mean()), 4) if len(r_mo) else None,
            "pooled_base_all_pct": _f(100.0 * b_all, 2),
            "pooled_base_regime_pct": _f(100.0 * b_reg, 2),
        }

        # Pre-holiday
        ph_w = ph_n = phr_w = phr_n = 0
        for tkr, col in TICKERS.items():
            close = df[col].to_numpy(dtype=float)
            feats = feats_by_ticker[tkr]
            ctx = _build_oos_context(feats, close, H)
            ph = feats["is_pre_holiday"].to_numpy(dtype=float) == 1.0
            s1 = _cooldown_select(ctx["all_oos"][ph[ctx["all_oos"]]], H)
            s2 = _cooldown_select(ctx["all_oos"][(ph & ctx["regime_mask"])[ctx["all_oos"]]], H)
            ph_w += int(ctx["y_all"][s1].sum())
            ph_n += len(s1)
            phr_w += int(ctx["y_all"][s2].sum())
            phr_n += len(s2)
        out["pre_holiday"][f"H{H}"] = {
            "uncond_N": ph_n,
            "uncond_DirAcc_pct": _f(100.0 * ph_w / max(ph_n, 1), 2),
            "uncond_p_vs_50": _f(_binom_p_greater(ph_w, ph_n, 0.5), 6),
            "uncond_p_vs_base": _f(_binom_p_greater(ph_w, ph_n, b_all), 6),
            "regime_N": phr_n,
            "regime_DirAcc_pct": _f(100.0 * phr_w / max(phr_n, 1), 2),
            "regime_p_vs_50": _f(_binom_p_greater(phr_w, phr_n, 0.5), 6),
            "regime_p_vs_base": _f(_binom_p_greater(phr_w, phr_n, b_all), 6),
            "regime_p_vs_regime_base": _f(_binom_p_greater(phr_w, phr_n, b_reg), 6),
        }

    # Post-shock pooled
    for k in SHOCK_KS:
        k_key = f"k_{str(k).replace('.', 'p')}"
        k_out: dict[str, Any] = {}
        for H in RULE_HORIZONS:
            w_s = n_s = w_r = n_r = ba_s = ba_n = bs_s = bs_n = br_s = br_n = 0
            rets_s: list[np.ndarray] = []
            for tkr, col in TICKERS.items():
                close = df[col].to_numpy(dtype=float)
                feats = feats_by_ticker[tkr]
                ctx = _build_oos_context(feats, close, H)
                r1 = feats["ret_1d"].to_numpy(dtype=float)
                rv20 = feats["rv_20d_daily"].to_numpy(dtype=float)
                shock = np.isfinite(r1) & np.isfinite(rv20) & (r1 <= -k * rv20)
                s_sma = _cooldown_select(ctx["all_oos"][(shock & ctx["above_sma200"])[ctx["all_oos"]]], H)
                s_reg = _cooldown_select(ctx["all_oos"][(shock & ctx["regime_mask"])[ctx["all_oos"]]], H)
                w_s += int(ctx["y_all"][s_sma].sum())
                n_s += len(s_sma)
                rets_s.append(ctx["fwd_ret"][s_sma])
                w_r += int(ctx["y_all"][s_reg].sum())
                n_r += len(s_reg)
                ba_s += int(ctx["y_all"][ctx["all_oos"]].sum())
                ba_n += len(ctx["all_oos"])
                bs_s += int(ctx["y_all"][ctx["sma_oos"]].sum())
                bs_n += len(ctx["sma_oos"])
                br_s += int(ctx["y_all"][ctx["regime_oos"]].sum())
                br_n += len(ctx["regime_oos"])
            b_all = ba_s / max(ba_n, 1)
            b_sma = bs_s / max(bs_n, 1)
            b_reg = br_s / max(br_n, 1)
            r_arr = np.concatenate(rets_s) if rets_s else np.array([], dtype=float)
            k_out[f"H{H}"] = {
                "sma200_nonoverlap_N": n_s,
                "sma200_nonoverlap_DirAcc_pct": _f(100.0 * w_s / max(n_s, 1), 2),
                "sma200_nonoverlap_p_vs_50": _f(_binom_p_greater(w_s, n_s, 0.5), 6),
                "sma200_nonoverlap_p_vs_base": _f(_binom_p_greater(w_s, n_s, b_all), 6),
                "sma200_nonoverlap_p_vs_sma_base": _f(_binom_p_greater(w_s, n_s, b_sma), 6),
                "sma200_nonoverlap_mean_ret_pct": _f(100.0 * float(r_arr.mean()), 4) if len(r_arr) else None,
                "reg_nonoverlap_N": n_r,
                "reg_nonoverlap_DirAcc_pct": _f(100.0 * w_r / max(n_r, 1), 2),
                "reg_nonoverlap_p_vs_50": _f(_binom_p_greater(w_r, n_r, 0.5), 6),
                "reg_nonoverlap_p_vs_base": _f(_binom_p_greater(w_r, n_r, b_all), 6),
                "reg_nonoverlap_p_vs_regime_base": _f(_binom_p_greater(w_r, n_r, b_reg), 6),
                "pooled_base_all_pct": _f(100.0 * b_all, 2),
                "pooled_base_sma200_pct": _f(100.0 * b_sma, 2),
                "pooled_base_regime_pct": _f(100.0 * b_reg, 2),
            }
        out["post_shock"][k_key] = k_out
    return out


# ===========================================================================
# Collect all rule tests for BH-FDR and honest >=70% audit
# ===========================================================================
def collect_audit_tables(
    tom_all: dict[str, Any],
    shock_all: dict[str, Any],
    cal_all: dict[str, Any],
    ml_all: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Build BH-FDR corrected catalog of primary rule tests plus honest >=70% lists."""
    rule_records: list[dict[str, Any]] = []

    def _add_rule(
        asset: str, track: str, setup: str, horizon: int, stats_d: dict[str, Any], nonoverlap: bool
    ) -> None:
        if not stats_d or stats_d.get("N", 0) == 0:
            return
        rule_records.append(
            {
                "asset": asset,
                "track": track,
                "setup": setup,
                "horizon_days": horizon,
                "nonoverlap": nonoverlap,
                "N": stats_d["N"],
                "Acc_pct": stats_d["DirAcc_pct"],
                "BalAcc_pct": stats_d["BalAcc_full_oos_pct"],
                "base_all_pct": stats_d["base_all_pct"],
                "base_regime_pct": stats_d["base_regime_pct"],
                "lift_vs_base_pp": stats_d["lift_vs_base_pp"],
                "lift_vs_regime_pp": stats_d["lift_vs_regime_pp"],
                "p_vs_50": stats_d["p_vs_50"],
                "p_vs_base": stats_d["p_vs_base"],
                "p_vs_regime_base": stats_d["p_vs_regime_base"],
                "mean_ret_pct": stats_d["mean_ret_pct"],
                "profit_factor": stats_d["profit_factor"],
            }
        )

    for tkr in TICKERS:
        for H in RULE_HORIZONS:
            td = tom_all[tkr][f"H{H}"]
            _add_rule(tkr, "TOM", "tom_window_reg_all_days", H, td["tom_window_reg_all_days"], False)
            _add_rule(
                tkr, "TOM", "tom_window_reg_monthly_first", H, td["tom_window_reg_monthly_first"], True
            )
            _add_rule(tkr, "TOM", "tom_last1_td_reg_monthly", H, td["tom_last1_td_reg_monthly"], True)
            _add_rule(tkr, "TOM", "tom_window_uncond_all_days", H, td["tom_window_uncond_all_days"], False)
            _add_rule(
                tkr, "TOM", "tom_last1_td_uncond_monthly", H, td["tom_last1_td_uncond_monthly"], True
            )

            for k in SHOCK_KS:
                k_key = f"k_{str(k).replace('.', 'p')}"
                sd = shock_all[tkr][k_key][f"H{H}"]
                _add_rule(tkr, "PostShock", f"{k_key}_sma200_nonoverlap", H, sd["shock_sma200_nonoverlap"], True)
                _add_rule(
                    tkr,
                    "PostShock",
                    f"{k_key}_sma200_vixp80_nonoverlap",
                    H,
                    sd["shock_sma200_vixp80_nonoverlap"],
                    True,
                )
                _add_rule(tkr, "PostShock", f"{k_key}_uncond_nonoverlap", H, sd["shock_uncond_nonoverlap"], True)

            rsd = shock_all[tkr]["exploratory_rsi2_lt10"][f"H{H}"]
            _add_rule(tkr, "RSI2", "rsi2_lt10_sma200_nonoverlap", H, rsd["rsi2_lt10_sma200_nonoverlap"], True)

            cd = cal_all[tkr]
            for d_name in DOW_NAMES.values():
                _add_rule(tkr, "DOW", f"{d_name}_uncond", H, cd["day_of_week"][f"H{H}"][d_name]["uncond"], True)
                _add_rule(tkr, "DOW", f"{d_name}_regime", H, cd["day_of_week"][f"H{H}"][d_name]["regime"], True)
            _add_rule(
                tkr, "PreHoliday", "pre_holiday_uncond", H, cd["holidays"][f"H{H}"]["pre_holiday_uncond"], True
            )
            _add_rule(
                tkr, "PreHoliday", "pre_holiday_regime", H, cd["holidays"][f"H{H}"]["pre_holiday_regime"], True
            )
            _add_rule(
                tkr, "Seasonal", "opex_week_regime_nonoverlap", H, cd["seasonal"][f"H{H}"]["opex_week_regime_nonoverlap"], True
            )
            _add_rule(
                tkr, "Seasonal", "nov_apr_uncond_nonoverlap", H, cd["seasonal"][f"H{H}"]["nov_apr_uncond_nonoverlap"], True
            )

    # Benjamini-Hochberg FDR across all collected rule tests
    q_base = _bh_fdr([r["p_vs_base"] for r in rule_records])
    q_reg = _bh_fdr([r["p_vs_regime_base"] for r in rule_records])
    for rec, qb, qr in zip(rule_records, q_base, q_reg):
        rec["fdr_q_vs_base"] = qb
        rec["fdr_q_vs_regime_base"] = qr

    achieved_70: list[dict[str, Any]] = []
    raw_70_unqualified: list[dict[str, Any]] = []

    for rec in rule_records:
        acc = rec["Acc_pct"]
        if acc is None or acc < TARGET_PCT:
            continue
        p_b = rec["p_vs_base"]
        if rec["N"] >= MIN_N_RULE and p_b is not None and p_b < 0.05:
            achieved_70.append(
                {
                    "kind": "rule",
                    **rec,
                    "passes_p_vs_base_005": True,
                    "passes_p_vs_regime_base_005": bool(
                        rec["p_vs_regime_base"] is not None and rec["p_vs_regime_base"] < 0.05
                    ),
                    "passes_fdr_q_base_010": bool(
                        rec["fdr_q_vs_base"] is not None and rec["fdr_q_vs_base"] < 0.10
                    ),
                }
            )
        else:
            raw_70_unqualified.append(
                {
                    "kind": "rule",
                    "fail_reason": "N<20" if rec["N"] < MIN_N_RULE else "p_vs_base>=0.05",
                    **rec,
                }
            )

    # Check ML combo full OOS and selective results
    for tkr in TICKERS:
        for H in ML_HORIZONS:
            hd = ml_all[tkr][f"H{H}"]["calendar_plus_context"]
            for m_name in ("Logistic L2", "HistGB", "Ensemble_LR_HGB"):
                md = hd[m_name]
                for cov_key, cov_d in md["selective"].items():
                    for mode, s_dict in (("all", cov_d["all"]), ("nonoverlap_step_H", cov_d["nonoverlap_step_H"])):
                        acc = s_dict.get("Acc_pct")
                        n_ = s_dict.get("N", 0)
                        p_b = s_dict.get("p_vs_base")
                        if acc is None or acc < TARGET_PCT:
                            continue
                        entry = {
                            "kind": "ml_combo",
                            "asset": tkr,
                            "track": "ML_Combo",
                            "setup": f"{m_name}_{cov_key}_{mode}",
                            "horizon_days": H,
                            "nonoverlap": mode == "nonoverlap_step_H",
                            "N": n_,
                            "Acc_pct": acc,
                            "BalAcc_pct": s_dict.get("BalAcc_pct"),
                            "ROC_AUC": s_dict.get("ROC_AUC"),
                            "base_all_pct": s_dict.get("base_acc_pct"),
                            "up_rate_pct": s_dict.get("up_rate_pct"),
                            "lift_vs_base_pp": s_dict.get("lift_vs_base_pp"),
                            "p_vs_50": s_dict.get("p_vs_50"),
                            "p_vs_base": p_b,
                        }
                        if n_ >= MIN_N_ML and p_b is not None and p_b < 0.05:
                            achieved_70.append({**entry, "passes_p_vs_base_005": True})
                        else:
                            raw_70_unqualified.append(
                                {
                                    "fail_reason": f"N<{MIN_N_ML}" if n_ < MIN_N_ML else "p_vs_base>=0.05",
                                    **entry,
                                }
                            )

    achieved_70.sort(key=lambda r: (-(r["Acc_pct"] or 0.0), r["p_vs_base"] or 1.0))
    raw_70_unqualified.sort(key=lambda r: (-(r["Acc_pct"] or 0.0), r["p_vs_base"] or 1.0))
    return rule_records, achieved_70, raw_70_unqualified


# ===========================================================================
# Main execution
# ===========================================================================
def main() -> None:
    t0 = time.time()
    df = pd.read_csv(DATA_PATH)
    df["Date"] = pd.to_datetime(df["Date"])
    assert df.shape[0] == 2927, f"Unexpected row count: {df.shape[0]}"
    assert df["Date"].is_monotonic_increasing, "Dates must be sorted chronologically"

    prefix_check = verify_prefix_invariance(df)
    assert prefix_check["passed"], f"Prefix invariance failed: {prefix_check}"
    print(f"[{time.time() - t0:6.1f}s] prefix invariance passed", flush=True)
    cal_audit = audit_nyse_calendar(df)
    ym_keys = [d.strftime("%Y-%m") for d in df["Date"]]

    feats_by_ticker: dict[str, pd.DataFrame] = {}
    tom_results: dict[str, Any] = {}
    shock_results: dict[str, Any] = {}
    cal_results: dict[str, Any] = {}
    ml_results: dict[str, Any] = {}

    for tkr, close_col in TICKERS.items():
        feats = build_causal_calendar_features(df, close_col=close_col)
        feats_by_ticker[tkr] = feats
        close = df[close_col].to_numpy(dtype=float)

        tom_results[tkr] = run_tom_track(tkr, feats, close, ym_keys)
        shock_results[tkr] = run_post_shock_track(tkr, feats, close)
        cal_results[tkr] = run_calendar_effects_track(tkr, feats, close)
        print(f"[{time.time() - t0:6.1f}s] {tkr}: rule tracks done", flush=True)
        ml_results[tkr] = run_ml_combo_track(tkr, feats, close)
        print(f"[{time.time() - t0:6.1f}s] {tkr}: ML combo done", flush=True)

    pooled = build_pooled_summary(df, feats_by_ticker, ym_keys)
    rule_records, achieved_70, raw_70_unqualified = collect_audit_tables(
        tom_results, shock_results, cal_results, ml_results
    )

    elapsed = time.time() - t0

    # Significant vs regime base summary (strictest bar)
    beats_regime_base = [
        r for r in rule_records if r["p_vs_regime_base"] is not None and r["p_vs_regime_base"] < 0.05 and r["N"] >= MIN_N_RULE
    ]
    beats_regime_base.sort(key=lambda r: (r["p_vs_regime_base"] or 1.0, -(r["lift_vs_regime_pp"] or 0.0)))

    fdr_sig_base = [
        r for r in rule_records if r["fdr_q_vs_base"] is not None and r["fdr_q_vs_base"] < 0.10 and r["N"] >= MIN_N_RULE
    ]
    fdr_sig_regime = [
        r for r in rule_records if r["fdr_q_vs_regime_base"] is not None and r["fdr_q_vs_regime_base"] < 0.10 and r["N"] >= MIN_N_RULE
    ]

    payload: dict[str, Any] = {
        "experiment": "breakthrough_70_calendar",
        "description": (
            "Strictly causal Turn-of-Month, Post-Large-Down-Day Mean Reversion, "
            "Day-of-Week, Pre-Holiday, and Calendar+VIX+Trend ML walk-forward evaluation."
        ),
        "runtime_seconds": _f(elapsed, 2),
        "protocol": {
            "dataset": str(DATA_PATH.relative_to(ROOT)).replace("\\", "/"),
            "rows": int(df.shape[0]),
            "date_start": str(df["Date"].iloc[0].date()),
            "date_end": str(df["Date"].iloc[-1].date()),
            "assets": list(TICKERS.keys()),
            "n_folds": N_FOLDS,
            "min_idx": MIN_IDX,
            "initial_train_val": INITIAL_TRAIN_VAL,
            "test_step": TEST_STEP,
            "purged_walkforward": True,
            "return_definition": "simple_pct_return",
            "vix_threshold": "fold train_idx 80th percentile only",
            "scalers_and_cutoffs": "train-only RobustScaler / train-only medians / val-only selective cutoffs",
            "tom_definition": "last 1 NYSE trading day of month + first 3 NYSE trading days of next month (deterministic calendar)",
            "min_N_rule_for_70": MIN_N_RULE,
            "min_N_ml_for_70": MIN_N_ML,
        },
        "prefix_invariance_check": prefix_check,
        "nyse_calendar_audit": cal_audit,
        "achieved_70_plus": achieved_70,
        "raw_70_plus_failed_significance_or_n": raw_70_unqualified[:50],
        "summary_counts": {
            "total_rule_tests_fdr": len(rule_records),
            "achieved_70_plus_count": len(achieved_70),
            "raw_70_plus_unqualified_count": len(raw_70_unqualified),
            "rule_tests_p_vs_regime_base_lt_005": len(beats_regime_base),
            "rule_tests_fdr_q_vs_base_lt_010": len(fdr_sig_base),
            "rule_tests_fdr_q_vs_regime_base_lt_010": len(fdr_sig_regime),
        },
        "top_signals_vs_regime_base": beats_regime_base[:20],
        "track_1_turn_of_month": tom_results,
        "track_2_post_shock_reversion": shock_results,
        "track_3a_calendar_effects": cal_results,
        "track_3b_ml_combo": ml_results,
        "cross_asset_pooled": pooled,
    }

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, allow_nan=False)
    OUT_PATH.write_text(text, encoding="utf-8")

    # Compact console digest
    print(f"DONE in {elapsed:.1f}s -> {OUT_PATH}")
    print(f"Prefix invariance: {prefix_check}")
    print(f"NYSE calendar match: {cal_audit['match_rate_pct']}% | extra_closures={cal_audit['extra_closures_not_in_rule']}")
    print(f"Summary counts: {payload['summary_counts']}")
    print("\n--- Achieved >= 70% (N >= threshold & p_vs_base < 0.05) ---")
    for r in achieved_70[:20]:
        print(
            f"  [{r['kind']}] {r['asset']} {r['track']} {r['setup']} H={r['horizon_days']} "
            f"N={r['N']} Acc={r['Acc_pct']}% BalAcc={r.get('BalAcc_pct')}% "
            f"base={r['base_all_pct']}% p50={r['p_vs_50']} pBase={r['p_vs_base']} "
            f"pReg={r.get('p_vs_regime_base')} qBase={r.get('fdr_q_vs_base')}"
        )
    print("\n--- Top signals beating regime base (p_vs_regime_base < 0.05) ---")
    for r in beats_regime_base[:12]:
        print(
            f"  {r['asset']} {r['track']} {r['setup']} H={r['horizon_days']} "
            f"N={r['N']} Acc={r['Acc_pct']}% regBase={r['base_regime_pct']}% "
            f"liftReg={r['lift_vs_regime_pp']}pp pReg={r['p_vs_regime_base']} qReg={r['fdr_q_vs_regime_base']}"
        )
    print("\n--- Raw >= 70% failing significance or N (top 10) ---")
    for r in raw_70_unqualified[:10]:
        print(
            f"  [{r['fail_reason']}] {r['asset']} {r['track']} {r['setup']} H={r['horizon_days']} "
            f"N={r['N']} Acc={r['Acc_pct']}% base={r['base_all_pct']}% pBase={r['p_vs_base']}"
        )


if __name__ == "__main__":
    main()
