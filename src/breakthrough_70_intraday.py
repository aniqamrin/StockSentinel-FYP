"""
StockSentinel - Intraday (1H) Leak-Free Setups Targeting >= 70% OOS Accuracy
----------------------------------------------------------------------------
Data: raw_data/prices/AAPL_1h_730d.csv (regular-session 1H bars, 09:30 ... 15:30).

Three strictly causal experiments, each evaluated with a purged expanding
walk-forward (make_purged_walkforward_splits), train-only RobustScaler and
train-only target thresholds, val-only tau / blend / conviction cutoffs:

  1. Intraday volatility / big-range regime, H in {1, 4, 7} bars.
       target "raw"       : next-H-bar mean log high-low range > train median
       target "tod_adj"   : same, but vs the train median of the same
                            time-of-day slot (removes the intraday U-shape)
  2. Overnight gap fade vs continuation at the 09:30 open (first-hour outcome).
  3. First-hour opening-range compression / expansion: does the rest of the
     session range exceed k * ATR (and a train-median variant)?

Every feature at row t uses information available at or before the end of bar t
(or, for the `po_` pre-open columns, the first Open of the session and earlier
days). `build_causal_intraday_features` is prefix-invariant; the script verifies
this (truncation and future-perturbation) and stores the result in the JSON.

Output: results/breakthrough_70_intraday.json
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".mpl_cache"))
os.environ.setdefault("KERAS_HOME", str(ROOT / ".mpl_cache" / "keras"))
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.preprocessing import RobustScaler

from src.advanced_targets import make_purged_walkforward_splits

try:  # keep CPU use predictable if torch gets loaded transitively
    import torch

    torch.set_num_threads(1)
except Exception:  # pragma: no cover
    pass

DATA_PATH = ROOT / "raw_data" / "prices" / "AAPL_1h_730d.csv"
OUT_PATH = ROOT / "results" / "breakthrough_70_intraday.json"

SLOTS = 7
SESSION_MIN = 390.0
SEED = 42
SELECTIVE_COVS = (80, 70, 60)
VOL_HORIZONS = (1, 4, 7)
TARGET_ACC = 70.0

BASE_SEC_FEATURES = [
    "tod_sin", "tod_cos", "tod_sin2", "tod_cos2", "nxt_sin", "nxt_cos",
    "lrng_t", "intra_ret_abs", "ret_cc",
    "lrv7", "lrv14", "lrv35", "lpk7", "lpk14", "lpk35", "lgk14", "lgk35",
    "latr_ratio", "latr7", "lvol_ratio", "day_range_so_far_atr", "bars_in_day",
    "gap_abs_atr_cur",
]


# ===========================================================================
# Strictly causal feature builder
# ===========================================================================
def _load_1h(path: Path = DATA_PATH) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["Datetime"] = pd.to_datetime(df["Datetime"])
    if not df["Datetime"].is_monotonic_increasing:
        raise ValueError("1H bars must be strictly chronological")
    return df.reset_index(drop=True)


def build_causal_intraday_features(df_1h: pd.DataFrame) -> pd.DataFrame:
    """
    Row-aligned, strictly causal feature frame for regular-session 1H bars.

    Row t only depends on rows <= t (rolling / expanding / cumulative / shift(+k)
    operations; daily aggregates are always shifted one session before use).
    Columns prefixed `po_` use only the first Open of the session and prior
    sessions; `fh_` columns use the first-hour bar and prior sessions.
    """
    d = df_1h.reset_index(drop=True)
    ts = pd.to_datetime(d["Datetime"])
    n = len(d)
    o = d["Open"].to_numpy(float)
    h = d["High"].to_numpy(float)
    l = d["Low"].to_numpy(float)
    c = d["Close"].to_numpy(float)
    v = d["Volume"].to_numpy(float)

    f = pd.DataFrame(index=d.index)
    f["ts"] = ts
    f["date"] = ts.dt.normalize()
    mins = (ts.dt.hour * 60 + ts.dt.minute - 570).to_numpy(float)
    slot = np.clip((mins // 60).astype(int), 0, SLOTS - 1)
    f["slot"] = slot
    f["bar_open"], f["bar_high"], f["bar_low"], f["bar_close"], f["bar_volume"] = o, h, l, c, v

    ang = 2.0 * np.pi * mins / SESSION_MIN
    f["tod_sin"], f["tod_cos"] = np.sin(ang), np.cos(ang)
    f["tod_sin2"], f["tod_cos2"] = np.sin(2 * ang), np.cos(2 * ang)
    nxt = (slot + 1) % SLOTS
    nang = 2.0 * np.pi * (nxt * 60.0) / SESSION_MIN
    f["nxt_sin"], f["nxt_cos"] = np.sin(nang), np.cos(nang)
    f["nxt_slot"] = nxt

    rng = np.log(np.maximum(h, 1e-8) / np.maximum(l, 1e-8))
    f["rng"] = rng
    f["lrng_t"] = np.log(np.maximum(rng, 1e-5))
    intra = np.log(np.maximum(c, 1e-8) / np.maximum(o, 1e-8))
    f["intra_ret_abs"] = np.abs(intra)
    prev_c = pd.Series(c).shift(1).to_numpy()
    f["ret_cc"] = np.log(np.maximum(c, 1e-8) / np.maximum(prev_c, 1e-8))
    gk = np.sqrt(np.maximum(0.5 * rng**2 - (2 * np.log(2) - 1) * intra**2, 0.0))

    s_intra2 = pd.Series(intra**2)
    s_rng = pd.Series(rng)
    s_gk = pd.Series(gk)
    for w in (7, 14, 35):
        f[f"lrv{w}"] = np.log(np.sqrt(s_intra2.rolling(w).sum()) + 1e-6)
        f[f"lpk{w}"] = np.log(s_rng.rolling(w).mean() + 1e-6)
    for w in (14, 35):
        f[f"lgk{w}"] = np.log(s_gk.rolling(w).mean() + 1e-6)

    tr = np.maximum.reduce([h - l, np.abs(h - prev_c), np.abs(l - prev_c)])
    tr[0] = h[0] - l[0]
    s_tr = pd.Series(tr / np.maximum(c, 1e-8))
    atr7 = s_tr.rolling(7).mean()
    atr35 = s_tr.rolling(35).mean()
    f["latr_ratio"] = np.log((atr7 + 1e-6) / (atr35 + 1e-6))
    f["latr7"] = np.log(atr7 + 1e-6)
    s_v = pd.Series(np.maximum(v, 0.0))
    f["lvol_ratio"] = np.log((s_v + 1.0) / (s_v.rolling(35).mean() + 1.0))

    # Latest observed same-slot range ("same hour yesterday") and expanding slot mean
    lrng = np.log(np.maximum(rng, 1e-5))
    lat = np.full((n, SLOTS), np.nan)
    exp = np.full((n, SLOTS), np.nan)
    for s in range(SLOTS):
        masked = pd.Series(np.where(slot == s, lrng, np.nan))
        lat[:, s] = masked.ffill().to_numpy()
        exp[:, s] = masked.expanding().mean().to_numpy()
    ridx = np.arange(n)
    for k in range(1, SLOTS + 1):
        col = (slot + k) % SLOTS
        f[f"ahead_lat_{k}"] = lat[ridx, col]
        f[f"ahead_exp_{k}"] = exp[ridx, col]

    # ---- session-level (daily) table: aggregates are shifted a session before use
    g = f.groupby("date", sort=True)
    day = pd.DataFrame(
        {
            "d_open": g["bar_open"].first(),
            "d_high": g["bar_high"].max(),
            "d_low": g["bar_low"].min(),
            "d_close": g["bar_close"].last(),
            "d_lastbar_open": g["bar_open"].last(),
            "d_lastbar_high": g["bar_high"].last(),
            "d_lastbar_low": g["bar_low"].last(),
            "d_lastbar_vol": g["bar_volume"].last(),
            "d_meanbar_vol": g["bar_volume"].mean(),
        }
    )
    first_rows = f[f["slot"] == 0].groupby("date", sort=True).first()
    for src, dst in (
        ("bar_open", "fh_open"), ("bar_high", "fh_high"), ("bar_low", "fh_low"),
        ("bar_close", "fh_close"), ("bar_volume", "fh_vol"),
    ):
        day[dst] = first_rows[src].reindex(day.index)
    pc = day["d_close"].shift(1)
    d_tr = np.maximum.reduce(
        [(day["d_high"] - day["d_low"]).to_numpy(), (day["d_high"] - pc).abs().to_numpy(),
         (day["d_low"] - pc).abs().to_numpy()]
    )
    d_tr = pd.Series(d_tr, index=day.index)
    d_tr.iloc[0] = float(day["d_high"].iloc[0] - day["d_low"].iloc[0])
    day["atr_prev"] = d_tr.rolling(14, min_periods=5).mean().shift(1)
    day["atr5_prev"] = d_tr.rolling(5, min_periods=3).mean().shift(1)
    day["atr20_prev"] = d_tr.rolling(20, min_periods=8).mean().shift(1)

    atr = day["atr_prev"]
    day["po_gap_raw"] = day["d_open"] - pc
    day["po_gap_atr"] = day["po_gap_raw"] / atr
    day["po_absgap_atr"] = day["po_gap_atr"].abs()
    day["po_gap_pct"] = day["po_gap_raw"] / pc
    day["po_gap_sign"] = np.sign(day["po_gap_raw"])
    day["po_prev_ret_atr"] = (day["d_close"] - day["d_open"]).shift(1) / atr
    day["po_prev5_atr"] = (day["d_close"].shift(1) - day["d_close"].shift(6)) / atr
    prev_rng = (day["d_high"] - day["d_low"]).shift(1)
    day["po_prev_range_atr"] = prev_rng / atr
    day["po_prev_close_loc"] = (day["d_close"].shift(1) - day["d_low"].shift(1)) / prev_rng.replace(0, np.nan)
    day["po_lastbar_range_atr"] = (day["d_lastbar_high"] - day["d_lastbar_low"]).shift(1) / atr
    day["po_lastbar_ret_atr"] = (day["d_close"] - day["d_lastbar_open"]).shift(1) / atr
    day["po_lastbar_vol_ratio"] = (day["d_lastbar_vol"] / day["d_meanbar_vol"]).shift(1)
    day["po_gap_outside"] = (
        (day["d_open"] > day["d_high"].shift(1)).astype(float)
        - (day["d_open"] < day["d_low"].shift(1)).astype(float)
    )
    day["po_gap_x_trend"] = day["po_gap_sign"] * day["po_prev5_atr"]
    day["po_gap_x_lastbar"] = day["po_gap_sign"] * day["po_lastbar_ret_atr"]
    day["po_gap_x_prevday"] = day["po_gap_sign"] * day["po_prev_ret_atr"]
    day["po_atr_ratio_5_20"] = day["atr5_prev"] / day["atr20_prev"]
    dow = day.index.dayofweek.to_numpy(float)
    day["po_dow_sin"] = np.sin(2 * np.pi * dow / 5.0)
    day["po_dow_cos"] = np.cos(2 * np.pi * dow / 5.0)

    fh_rng = day["fh_high"] - day["fh_low"]
    day["fh_range_atr"] = fh_rng / atr
    day["fh_ret_atr"] = (day["fh_close"] - day["fh_open"]) / atr
    day["fh_close_loc"] = (day["fh_close"] - day["fh_low"]) / fh_rng.replace(0, np.nan)
    day["fh_pct20"] = fh_rng.rolling(20, min_periods=10).apply(lambda w: float(np.mean(w <= w[-1])), raw=True)
    day["fh_ratio_med20"] = fh_rng / fh_rng.rolling(20, min_periods=10).median().shift(1)
    day["fh_vol_ratio"] = day["fh_vol"] / day["fh_vol"].rolling(20, min_periods=10).median().shift(1)
    day["fh_vs_gap"] = (day["fh_close"] - day["fh_open"]) * day["po_gap_sign"] / atr
    day["fh_range_vs_prev"] = fh_rng / prev_rng.replace(0, np.nan)

    day_cols = [c for c in day.columns if c.startswith(("po_", "fh_")) and c not in (
        "fh_open", "fh_high", "fh_low", "fh_close", "fh_vol")]
    for col in day_cols + ["atr_prev"]:
        f[col if col != "atr_prev" else "atr_prev"] = f["date"].map(day[col]).to_numpy()
    f["po_gap_raw"] = f["date"].map(day["po_gap_raw"]).to_numpy()

    # Within-session cumulative quantities (causal)
    gb = f.groupby("date", sort=True)
    cmax = gb["bar_high"].cummax()
    cmin = gb["bar_low"].cummin()
    f["day_range_so_far_atr"] = (cmax - cmin) / f["atr_prev"]
    f["bars_in_day"] = gb.cumcount() + 1.0
    f["gap_abs_atr_cur"] = f["po_absgap_atr"]
    return f


def _frame_feature_columns(f: pd.DataFrame) -> list[str]:
    skip = {"ts", "date", "slot", "nxt_slot", "rng", "bar_open", "bar_high", "bar_low", "bar_close", "bar_volume"}
    return [c for c in f.columns if c not in skip]


def _max_abs_diff_safe(a: np.ndarray, b: np.ndarray) -> float:
    nan_a, nan_b = np.isnan(a), np.isnan(b)
    if np.any(nan_a != nan_b):
        return float("inf")
    if np.any(np.isinf(a) | np.isinf(b)):
        return float("inf")
    valid = ~nan_a
    if not np.any(valid):
        return 0.0
    return float(np.max(np.abs(a[valid] - b[valid])))


def verify_prefix_invariance(df_1h: pd.DataFrame, cuts: tuple[int, ...] = (600, 1777, 3001, 4500)) -> dict[str, Any]:
    """Truncation and future-perturbation checks: rows <= cut must be bit-identical."""
    full = build_causal_intraday_features(df_1h)
    cols = _frame_feature_columns(full)
    worst_trunc = 0.0
    worst_pert = 0.0
    for cut in cuts:
        trunc = build_causal_intraday_features(df_1h.iloc[: cut + 1])
        a = full.loc[:cut, cols].to_numpy(float)
        b = trunc[cols].to_numpy(float)
        worst_trunc = max(worst_trunc, _max_abs_diff_safe(a, b))
        pert = df_1h.copy()
        for col in ("Open", "High", "Low", "Close", "Volume"):
            pert.loc[pert.index > cut, col] = pert.loc[pert.index > cut, col] * 2.0
        pf = build_causal_intraday_features(pert)
        a2 = pf.loc[:cut, cols].to_numpy(float)
        worst_pert = max(worst_pert, _max_abs_diff_safe(a, a2))
    return {
        "cuts_tested": list(cuts),
        "n_feature_columns": len(cols),
        "max_abs_diff_truncation": worst_trunc,
        "max_abs_diff_future_x2_perturbation": worst_pert,
        "prefix_invariant": bool(worst_trunc == 0.0 and worst_pert == 0.0),
    }


# ===========================================================================
# Metrics and generic purged walk-forward binary runner
# ===========================================================================
def _binom_p(k: int, n: int, p0: float) -> float:
    if n <= 0:
        return 1.0
    p0 = min(max(float(p0), 1e-6), 1.0 - 1e-6)
    return float(stats.binomtest(int(k), int(n), p=p0, alternative="greater").pvalue)


def _r(x: float | None, nd: int = 4) -> float | None:
    if x is None:
        return None
    x = float(x)
    return round(x, nd) if math.isfinite(x) else None


def _metrics(y: np.ndarray, pred: np.ndarray, prob: np.ndarray | None, base_maj: float) -> dict[str, Any]:
    y = np.asarray(y, dtype=int)
    pred = np.asarray(pred, dtype=int)
    n = int(len(y))
    if n == 0:
        return {"N": 0, "Acc_pct": None, "BalAcc_pct": None, "ROC_AUC": None, "p_vs_50": None, "p_vs_base": None}
    k = int(np.sum(y == pred))
    two = len(np.unique(y)) == 2
    bal = 100.0 * balanced_accuracy_score(y, pred) if two else 50.0
    auc = None
    if two and prob is not None and len(np.unique(prob)) > 1:
        auc = _r(roc_auc_score(y, prob), 4)
    return {
        "N": n,
        "Acc_pct": _r(100.0 * k / n, 2),
        "BalAcc_pct": _r(bal, 2),
        "ROC_AUC": auc,
        "p_vs_50": _r(_binom_p(k, n, 0.5), 8),
        "p_vs_base": _r(_binom_p(k, n, base_maj), 8),
    }


def _calibrate_tau(y_val: np.ndarray, p_val: np.ndarray) -> float:
    best_t, best = 0.5, -1.0
    for t in np.linspace(0.35, 0.65, 31):
        bal = balanced_accuracy_score(y_val, (p_val >= t).astype(int))
        score = bal - 0.005 * abs(t - 0.5)
        if score > best:
            best, best_t = score, float(t)
    return best_t


def _scale(X: np.ndarray, tr: np.ndarray) -> np.ndarray:
    Xf = np.where(np.isfinite(X), X, np.nan)
    sc = RobustScaler()
    sc.fit(Xf[tr])
    out = np.clip(sc.transform(Xf), -8.0, 8.0)
    return np.nan_to_num(out, nan=0.0, posinf=8.0, neginf=-8.0)


def _fit_lr(Xs: np.ndarray, y: np.ndarray, tr: np.ndarray, C: float) -> LogisticRegression:
    m = LogisticRegression(C=C, max_iter=500, random_state=SEED)
    m.fit(Xs[tr], y[tr])
    return m


MODEL_NAMES = ["Majority (Train Mode)", "TimeOfDay+RV Persistence", "Logistic L2", "HistGB", "Ensemble (LR+HGB)"]


def run_walkforward_binary(
    X: np.ndarray,
    y_builder: Callable[[np.ndarray], np.ndarray],
    splits: list[dict[str, Any]],
    base_cols: list[int],
    step: int,
    persistence_name: str = "TimeOfDay+RV Persistence",
) -> dict[str, Any]:
    names = [MODEL_NAMES[0], persistence_name] + MODEL_NAMES[2:]
    acc_y: list[np.ndarray] = []
    acc_fold: list[np.ndarray] = []
    acc_nov: list[np.ndarray] = []
    store: dict[str, dict[str, list[np.ndarray]]] = {
        m: {"pred": [], "prob": [], "conv": {c: [] for c in SELECTIVE_COVS}} for m in names
    }
    fold_info: list[dict[str, Any]] = []

    for sp in splits:
        tr, va, te = sp["train_idx"], sp["val_idx"], sp["test_idx"]
        y = y_builder(tr)
        Xs = _scale(X, tr)
        y_tr, y_va, y_te = y[tr], y[va], y[te]
        nov = np.zeros(len(te), dtype=bool)
        nov[::step] = True
        acc_y.append(y_te)
        acc_fold.append(np.full(len(te), sp["fold"]))
        acc_nov.append(nov)

        # Majority (train mode)
        mode = int(np.mean(y_tr) >= 0.5)
        store[names[0]]["pred"].append(np.full(len(te), mode, dtype=int))
        store[names[0]]["prob"].append(np.full(len(te), 0.5))
        for c in SELECTIVE_COVS:
            store[names[0]]["conv"][c].append(np.ones(len(te), dtype=bool))

        probs: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        # Persistence: tiny LR on the base columns
        pers = _fit_lr(Xs[:, base_cols], y, tr, C=1.0)
        probs[names[1]] = (pers.predict_proba(Xs[va][:, base_cols])[:, 1], pers.predict_proba(Xs[te][:, base_cols])[:, 1])
        lr = _fit_lr(Xs, y, tr, C=0.1)
        p_lr = (lr.predict_proba(Xs[va])[:, 1], lr.predict_proba(Xs[te])[:, 1])
        probs[names[2]] = p_lr
        hgb = HistGradientBoostingClassifier(
            max_depth=3, learning_rate=0.05, max_iter=100, min_samples_leaf=30,
            l2_regularization=2.0, random_state=SEED,
        )
        hgb.fit(Xs[tr], y_tr)
        p_hgb = (hgb.predict_proba(Xs[va])[:, 1], hgb.predict_proba(Xs[te])[:, 1])
        probs[names[3]] = p_hgb
        best_w, best_auc = 0.5, -1.0
        for w in (0.25, 0.5, 0.75):
            pv = w * p_lr[0] + (1 - w) * p_hgb[0]
            a = roc_auc_score(y_va, pv) if len(np.unique(y_va)) == 2 else 0.5
            if a > best_auc:
                best_auc, best_w = a, w
        probs[names[4]] = (
            best_w * p_lr[0] + (1 - best_w) * p_hgb[0],
            best_w * p_lr[1] + (1 - best_w) * p_hgb[1],
        )
        fold_info.append(
            {
                "fold": sp["fold"], "n_train": int(len(tr)), "n_val": int(len(va)), "n_test": int(len(te)),
                "train_max_idx": int(tr.max()), "val_min_idx": int(va.min()),
                "val_max_idx": int(va.max()), "test_min_idx": int(te.min()),
                "train_pos_rate_pct": _r(100 * float(np.mean(y_tr)), 2),
                "ens_lr_weight": best_w,
            }
        )
        for m in names[1:]:
            pv, pt = probs[m]
            tau = _calibrate_tau(y_va, pv)
            store[m]["pred"].append((pt >= tau).astype(int))
            store[m]["prob"].append(pt)
            conv_va = np.abs(pv - tau)
            conv_te = np.abs(pt - tau)
            for c in SELECTIVE_COVS:
                cutoff = float(np.percentile(conv_va, 100.0 - c))
                store[m]["conv"][c].append(conv_te >= cutoff)

    y_cat = np.concatenate(acc_y)
    fold_cat = np.concatenate(acc_fold)
    nov_cat = np.concatenate(acc_nov)
    pos_rate = float(np.mean(y_cat))
    base_maj = max(pos_rate, 1.0 - pos_rate)
    base_maj_nov = max(float(np.mean(y_cat[nov_cat])), 1.0 - float(np.mean(y_cat[nov_cat])))

    models_out: dict[str, Any] = {}
    for m in names:
        pred = np.concatenate(store[m]["pred"])
        prob = np.concatenate(store[m]["prob"])
        full = _metrics(y_cat, pred, prob, base_maj)
        nov_m = _metrics(y_cat[nov_cat], pred[nov_cat], prob[nov_cat], base_maj_nov)
        per_fold = []
        for fid in np.unique(fold_cat):
            mk = fold_cat == fid
            per_fold.append(
                {"fold": int(fid), "N": int(mk.sum()), "Acc_pct": _r(100.0 * float(np.mean(y_cat[mk] == pred[mk])), 2)}
            )
        entry: dict[str, Any] = {
            "full_coverage": full,
            "non_overlapping_step": {"step": int(step), **nov_m},
            "per_fold_acc": per_fold,
            "folds_ge_70": int(sum(1 for p in per_fold if p["Acc_pct"] is not None and p["Acc_pct"] >= TARGET_ACC)),
        }
        if m != names[0]:
            sel = {}
            for c in SELECTIVE_COVS:
                mask = np.concatenate(store[m]["conv"][c])
                sm = _metrics(y_cat[mask], pred[mask], prob[mask], base_maj)
                sm["realized_coverage_pct"] = _r(100.0 * float(mask.mean()), 2)
                sm["subset_majority_pct"] = _r(
                    100.0 * max(float(np.mean(y_cat[mask])), 1.0 - float(np.mean(y_cat[mask]))), 2
                ) if mask.any() else None
                mn = mask & nov_cat
                sm["non_overlapping"] = {"step": int(step), **_metrics(y_cat[mn], pred[mn], prob[mn], base_maj_nov)}
                sel[f"cov_{c}"] = sm
            entry["selective"] = sel
        models_out[m] = entry

    return {
        "N_OOS": int(len(y_cat)),
        "N_non_overlapping": int(nov_cat.sum()),
        "oos_positive_rate_pct": _r(100.0 * pos_rate, 2),
        "oos_majority_rate_pct": _r(100.0 * base_maj, 2),
        "n_folds": len(splits),
        "folds": fold_info,
        "models": models_out,
    }


# ===========================================================================
# Experiment 1: intraday volatility / big-range regime
# ===========================================================================
def run_experiment_1(f: pd.DataFrame) -> dict[str, Any]:
    n = len(f)
    rng = f["rng"].to_numpy(float)
    nxt = f["nxt_slot"].to_numpy(int)
    out: dict[str, Any] = {}
    ahead_lat = f[[f"ahead_lat_{k}" for k in range(1, SLOTS + 1)]].to_numpy(float)
    ahead_exp = f[[f"ahead_exp_{k}" for k in range(1, SLOTS + 1)]].to_numpy(float)
    base = f[BASE_SEC_FEATURES].to_numpy(float)
    min_idx = 70

    for H in VOL_HORIZONS:
        t0 = time.time()
        fwd = pd.Series(rng).rolling(H).mean().shift(-H).to_numpy()  # mean(rng[t+1 .. t+H])
        lat_h = pd.DataFrame(ahead_lat[:, :H]).mean(axis=1, skipna=True).to_numpy()[:, None]
        exp_h = pd.DataFrame(ahead_exp[:, :H]).mean(axis=1, skipna=True).to_numpy()[:, None]
        X = np.hstack([base, lat_h, exp_h])
        base_cols = [X.shape[1] - 1, BASE_SEC_FEATURES.index("lpk14")]
        splits = make_purged_walkforward_splits(
            n_rows=n, initial_train_val=1600, test_step=480, horizon=H,
            val_ratio=0.18, min_idx=min_idx, max_folds=7,
        )
        fwd_filled = np.nan_to_num(fwd, nan=0.0)

        def y_raw(tr: np.ndarray, fwd_filled=fwd_filled) -> np.ndarray:
            thr = float(np.median(fwd_filled[tr]))
            return (fwd_filled > thr).astype(int)

        def y_adj(tr: np.ndarray, fwd_filled=fwd_filled) -> np.ndarray:
            glob = float(np.median(fwd_filled[tr]))
            thr_slot = np.full(SLOTS, glob)
            for s in range(SLOTS):
                sel = nxt[tr] == s
                if sel.sum() >= 20:
                    thr_slot[s] = float(np.median(fwd_filled[tr][sel]))
            return (fwd_filled > thr_slot[nxt]).astype(int)

        res_h: dict[str, Any] = {"horizon_bars": H}
        for tname, yb in (("raw_next_H_range_gt_train_median", y_raw), ("tod_adjusted_vs_same_slot_train_median", y_adj)):
            r = run_walkforward_binary(X, yb, splits, base_cols, step=H)
            r["target"] = tname
            res_h[tname] = r
        out[f"H{H}"] = res_h
        a = res_h["raw_next_H_range_gt_train_median"]["models"]
        b = res_h["tod_adjusted_vs_same_slot_train_median"]["models"]
        print(
            f"  [Exp1 H={H}] raw: Pers={a[MODEL_NAMES[1]]['full_coverage']['Acc_pct']} "
            f"Ens={a[MODEL_NAMES[4]]['full_coverage']['Acc_pct']} | tod_adj: "
            f"Pers={b[MODEL_NAMES[1]]['full_coverage']['Acc_pct']} Ens={b[MODEL_NAMES[4]]['full_coverage']['Acc_pct']} "
            f"| {time.time() - t0:.1f}s",
            flush=True,
        )
    return out


# ===========================================================================
# Session-level sample (one row per session at the first-hour bar)
# ===========================================================================
def _session_sample(f: pd.DataFrame) -> pd.DataFrame:
    s = f[f["slot"] == 0].copy()
    g = f.groupby("date", sort=True)
    rest = f[f["slot"] >= 1].groupby("date", sort=True)
    s["rest_high"] = s["date"].map(rest["bar_high"].max())
    s["rest_low"] = s["date"].map(rest["bar_low"].min())
    s["day_close"] = s["date"].map(g["bar_close"].last())
    s = s.dropna(subset=["rest_high", "rest_low"]).reset_index(drop=True)
    return s


GAP_FEATURES = [
    "po_gap_atr", "po_absgap_atr", "po_gap_pct", "po_gap_sign", "po_prev_ret_atr", "po_prev5_atr",
    "po_prev_range_atr", "po_prev_close_loc", "po_lastbar_range_atr", "po_lastbar_ret_atr",
    "po_lastbar_vol_ratio", "po_gap_outside", "po_gap_x_trend", "po_gap_x_lastbar", "po_gap_x_prevday",
    "po_atr_ratio_5_20", "po_dow_sin", "po_dow_cos",
]
OR_FEATURES = [
    "fh_range_atr", "fh_ret_atr", "fh_close_loc", "fh_pct20", "fh_ratio_med20", "fh_vol_ratio",
    "fh_range_vs_prev", "po_absgap_atr", "po_prev_range_atr", "po_atr_ratio_5_20", "po_lastbar_range_atr",
    "po_gap_atr", "po_prev5_atr", "po_dow_sin", "po_dow_cos", "lrv35", "lpk35", "lvol_ratio", "latr_ratio",
]


def _plan_splits(n: int, horizon: int = 1, n_folds: int = 6) -> list[dict[str, Any]]:
    init = int(round(0.40 * n))
    step = max(25, int(math.floor((n - init - horizon - 1) / n_folds)))
    return make_purged_walkforward_splits(
        n_rows=n, initial_train_val=init, test_step=step, horizon=horizon,
        val_ratio=0.18, min_idx=0, max_folds=n_folds,
    )


# ===========================================================================
# Experiment 2: overnight gap fade vs continuation
# ===========================================================================
def run_experiment_2(f: pd.DataFrame) -> dict[str, Any]:
    s = _session_sample(f)
    s = s[s["po_gap_raw"].abs() > 0].copy()
    s = s.dropna(subset=GAP_FEATURES + ["bar_open", "bar_close", "po_gap_raw"]).reset_index(drop=True)
    gap = s["po_gap_raw"].to_numpy(float)
    r1 = (s["bar_close"] - s["bar_open"]).to_numpy(float)
    sgn = np.sign(gap)
    fill_frac = -(r1 * sgn) / np.abs(gap)
    targets = {
        "fade_opposite_sign": (r1 * sgn < 0).astype(int),
        "fade_fill_ge_50pct": (fill_frac >= 0.5).astype(int),
    }
    absgap_atr = s["po_absgap_atr"].to_numpy(float)
    out: dict[str, Any] = {"n_sessions_with_gap": int(len(s)), "first_hour_bar": "09:30-10:30 close vs gap"}
    for subset_name, thr_atr in (("all_gaps", 0.0), ("gap_ge_0.30_ATR", 0.30), ("gap_ge_0.50_ATR", 0.50)):
        keep = absgap_atr >= thr_atr
        idx_keep = np.flatnonzero(keep)
        if len(idx_keep) < 150:
            continue
        X = s.loc[keep, GAP_FEATURES].to_numpy(float)
        base_cols = [GAP_FEATURES.index("po_absgap_atr"), GAP_FEATURES.index("po_gap_x_trend")]
        splits = _plan_splits(len(idx_keep))
        sub: dict[str, Any] = {"n_sessions": int(len(idx_keep))}
        for tname, yfull in targets.items():
            y = yfull[idx_keep]
            r = run_walkforward_binary(X, lambda tr, y=y: y, splits, base_cols, step=1,
                                       persistence_name="GapSize+Trend Rule (LR)")
            r["target"] = tname
            r["sample_positive_rate_pct"] = _r(100.0 * float(np.mean(y)), 2)
            sub[tname] = r
            e = r["models"][MODEL_NAMES[4]]["full_coverage"]
            print(f"  [Exp2 {subset_name} | {tname}] N={r['N_OOS']} base={r['oos_majority_rate_pct']} "
                  f"Ens={e['Acc_pct']} AUC={e['ROC_AUC']}", flush=True)
        out[subset_name] = sub
    return out


# ===========================================================================
# Experiment 3: opening-range compression -> rest-of-day expansion
# ===========================================================================
def run_experiment_3(f: pd.DataFrame) -> dict[str, Any]:
    s = _session_sample(f)
    s = s.dropna(subset=OR_FEATURES + ["atr_prev"]).reset_index(drop=True)
    rest_atr = ((s["rest_high"] - s["rest_low"]) / s["atr_prev"]).to_numpy(float)
    X = s[OR_FEATURES].to_numpy(float)
    base_cols = [OR_FEATURES.index("fh_range_atr"), OR_FEATURES.index("fh_pct20")]
    splits = _plan_splits(len(s))
    out: dict[str, Any] = {
        "n_sessions": int(len(s)),
        "rest_of_day_range_atr_quantiles": {
            str(q): _r(float(np.quantile(rest_atr, q)), 3) for q in (0.1, 0.25, 0.5, 0.75, 0.9)
        },
    }
    for k in (0.50, 0.60, 0.75, 1.00):
        y = (rest_atr >= k).astype(int)
        pr = float(np.mean(y))
        if pr < 0.08 or pr > 0.92:
            continue
        r = run_walkforward_binary(X, lambda tr, y=y: y, splits, base_cols, step=1,
                                   persistence_name="FirstHourRange Persistence (LR)")
        r["target"] = f"rest_of_day_range_ge_{k:.2f}_ATR"
        r["sample_positive_rate_pct"] = _r(100.0 * pr, 2)
        out[f"k_{k:.2f}_ATR"] = r
        e = r["models"][MODEL_NAMES[4]]["full_coverage"]
        print(f"  [Exp3 k={k:.2f}] N={r['N_OOS']} base={r['oos_majority_rate_pct']} Ens={e['Acc_pct']} AUC={e['ROC_AUC']}", flush=True)

    def y_med(tr: np.ndarray) -> np.ndarray:
        thr = float(np.median(rest_atr[tr]))
        return (rest_atr > thr).astype(int)

    r = run_walkforward_binary(X, y_med, splits, base_cols, step=1, persistence_name="FirstHourRange Persistence (LR)")
    r["target"] = "rest_of_day_range_gt_train_median_ATR"
    out["train_median"] = r
    e = r["models"][MODEL_NAMES[4]]["full_coverage"]
    print(f"  [Exp3 train-median] N={r['N_OOS']} base={r['oos_majority_rate_pct']} Ens={e['Acc_pct']} AUC={e['ROC_AUC']}", flush=True)
    return out


# ===========================================================================
# Aggregation of >= 70% configurations
# ===========================================================================
def _collect_cells(results: dict[str, Any]) -> tuple[list[dict[str, Any]], int]:
    cells: list[dict[str, Any]] = []
    n_cfg = 0

    def visit(exp: str, label: str, r: dict[str, Any]) -> None:
        nonlocal n_cfg
        pers_name = [m for m in r["models"] if m not in MODEL_NAMES[:1] + MODEL_NAMES[2:]][0]
        pers_acc = r["models"][pers_name]["full_coverage"]["Acc_pct"]
        for m, e in r["models"].items():
            scopes = [("full", e["full_coverage"], e["non_overlapping_step"])]
            for ckey, sm in e.get("selective", {}).items():
                scopes.append((ckey, sm, sm["non_overlapping"]))
            for scope, met, nov in scopes:
                n_cfg += 1
                if met["Acc_pct"] is None:
                    continue
                cells.append(
                    {
                        "experiment": exp, "setup": label, "target": r["target"], "model": m, "scope": scope,
                        "N": met["N"], "Acc_pct": met["Acc_pct"], "BalAcc_pct": met["BalAcc_pct"],
                        "ROC_AUC": met["ROC_AUC"], "p_vs_50": met["p_vs_50"], "p_vs_base": met["p_vs_base"],
                        "oos_majority_rate_pct": r["oos_majority_rate_pct"],
                        "non_overlap_N": nov["N"], "non_overlap_Acc_pct": nov["Acc_pct"],
                        "non_overlap_p_vs_50": nov["p_vs_50"],
                        "persistence_baseline_full_acc_pct": pers_acc,
                        "gain_vs_persistence_pp": _r(met["Acc_pct"] - pers_acc, 2) if pers_acc is not None else None,
                    }
                )

    for hk, hv in results["exp1_intraday_volatility"].items():
        for tkey in ("raw_next_H_range_gt_train_median", "tod_adjusted_vs_same_slot_train_median"):
            visit("1_intraday_volatility", hk, hv[tkey])
    for sk, sv in results["exp2_gap_fade_vs_continuation"].items():
        if isinstance(sv, dict) and "n_sessions" in sv:
            for tkey in ("fade_opposite_sign", "fade_fill_ge_50pct"):
                visit("2_gap_fade", sk, sv[tkey])
    for kk, kv in results["exp3_opening_range_expansion"].items():
        if isinstance(kv, dict) and "models" in kv:
            visit("3_opening_range_expansion", kk, kv)
    return cells, n_cfg


def _sanitize(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return v if math.isfinite(v) else None
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return obj


def main() -> None:
    t_start = time.time()
    df = _load_1h()
    print(f"Loaded {DATA_PATH.name}: {df.shape}", flush=True)
    inv = verify_prefix_invariance(df)
    print(f"Prefix invariance: {inv}", flush=True)
    f = build_causal_intraday_features(df)

    print("Experiment 1: intraday volatility regime", flush=True)
    exp1 = run_experiment_1(f)
    print("Experiment 2: gap fade vs continuation", flush=True)
    exp2 = run_experiment_2(f)
    print("Experiment 3: opening-range expansion", flush=True)
    exp3 = run_experiment_3(f)

    results = {
        "exp1_intraday_volatility": exp1,
        "exp2_gap_fade_vs_continuation": exp2,
        "exp3_opening_range_expansion": exp3,
    }
    cells, n_cfg = _collect_cells(results)
    ge70 = [c for c in cells if c["Acc_pct"] >= TARGET_ACC and c["N"] >= 100 and c["p_vs_50"] is not None and c["p_vs_50"] < 0.05]
    strict = [
        c for c in ge70
        if c["BalAcc_pct"] is not None and c["BalAcc_pct"] >= TARGET_ACC
        and c["p_vs_base"] is not None and c["p_vs_base"] < 0.05
        and c["non_overlap_Acc_pct"] is not None and c["non_overlap_Acc_pct"] >= TARGET_ACC
        and c["non_overlap_p_vs_50"] is not None and c["non_overlap_p_vs_50"] < 0.05
        and c["model"] != MODEL_NAMES[0]
    ]
    ge70.sort(key=lambda c: (-c["Acc_pct"], c["p_vs_50"]))
    strict.sort(key=lambda c: (-c["Acc_pct"], c["p_vs_50"]))
    for c in ge70:
        c["tod_seasonality_dominated"] = bool(
            c["experiment"] == "1_intraday_volatility"
            and c["target"] == "raw_next_H_range_gt_train_median"
        )
    for c in strict:
        c["tod_seasonality_dominated"] = bool(
            c["experiment"] == "1_intraday_volatility"
            and c["target"] == "raw_next_H_range_gt_train_median"
        )
    best_nonseasonal = [c for c in strict if not c["tod_seasonality_dominated"]]

    best_cell = max(cells, key=lambda c: (c["Acc_pct"] if c["N"] >= 100 else -1.0))
    payload = {
        "meta": {
            "dataset": "AAPL_1h_730d.csv",
            "n_bars": int(len(df)),
            "first_bar": str(df["Datetime"].iloc[0]),
            "last_bar": str(df["Datetime"].iloc[-1]),
            "protocol": (
                "purged expanding walk-forward (make_purged_walkforward_splits), train-only RobustScaler and target "
                "medians, val-only tau / blend weight / conviction cutoff, features use rows <= t only"
            ),
            "selective_coverages_pct": list(SELECTIVE_COVS),
            "target_accuracy_pct": TARGET_ACC,
            "n_model_scope_configurations_scanned": int(n_cfg),
            "bonferroni_alpha_0.05_per_cell": _r(0.05 / max(n_cfg, 1), 8),
            "runtime_sec": _r(time.time() - t_start, 1),
            "prefix_invariance": inv,
            "caveat": (
                "Intraday U-shape seasonality makes the raw volatility target partly a time-of-day lookup; the "
                "tod_adjusted target removes it. Selective cells at 60-80% coverage are val-frozen cutoffs but "
                "add many comparisons; see n_model_scope_configurations_scanned."
            ),
        },
        **results,
        "achieved_70_plus": ge70,
        "achieved_70_plus_strict": strict,
        "achieved_70_plus_strict_non_seasonal": best_nonseasonal,
        "headline": {
            "n_cells_ge_70": len(ge70),
            "n_cells_strict": len(strict),
            "n_cells_strict_non_seasonal": len(best_nonseasonal),
            "best_cell_N_ge_100": best_cell,
            "best_strict": strict[0] if strict else None,
            "best_strict_non_seasonal": best_nonseasonal[0] if best_nonseasonal else None,
        },
    }
    payload = _sanitize(payload)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
    print(f"Saved {OUT_PATH} | cells>=70: {len(ge70)} strict: {len(strict)} non-seasonal strict: {len(best_nonseasonal)} "
          f"| {time.time() - t_start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
