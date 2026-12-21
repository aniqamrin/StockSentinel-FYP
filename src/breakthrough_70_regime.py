"""
StockSentinel -- Market Regime Classification & Persistence (strictly causal)
-----------------------------------------------------------------------------
Assets : AAPL, SPY, QQQ (daily, 2015-2026, `AAPL_ohlcv_extended.csv`)
Protocol: chronological expanding walk-forward, purged by the target horizon H
          (`make_purged_walkforward_splits`), 7 folds.

Everything that is estimated -- RobustScaler, GaussianMixture, median RV20
threshold, Markov transition matrix, classifier weights, ensemble decision
threshold -- is fitted strictly on `train_idx` (decision threshold on
`val_idx`). Test folds are only ever transformed / predicted.

Tracks
  1. Risk-On vs Risk-Off regime persistence, H in {1, 5, 10, 20}
       Regime definitions (all train-fitted): rule (Close > SMA100 & RV20 < train
       median RV20), gmm2 and gmm3 (GMM on [ret_20d, rv_20d, vix_z]).
       Models: Markov persistence, Logistic L2, HistGB, GMM-filtered ensemble.
  2. Directional sign Close[t+H] > Close[t], H in {1, 5, 20, 40}, evaluated
       strictly inside Risk-On / Risk-Off regimes, non-overlapping step = H.
  3. Cross-asset agreement across AAPL, SPY, QQQ.

Honest reporting: every >= 70% hit is accompanied by its base rate,
persistence baseline (track 1) / always-mode baseline (track 2) and the
one-sided p-value against that baseline.

Output: results/breakthrough_70_regime.json
"""

from __future__ import annotations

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
os.environ.setdefault("KERAS_HOME", str(ROOT / ".mpl_cache"))
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import RobustScaler

from src.advanced_targets import make_purged_walkforward_splits

warnings.filterwarnings("ignore")

DATA_PATH = ROOT / "raw_data" / "prices" / "AAPL_ohlcv_extended.csv"
OUT_PATH = ROOT / "results" / "breakthrough_70_regime.json"

TICKERS = {"AAPL": "Close", "SPY": "SPY_Close", "QQQ": "QQQ_Close"}
REGIME_HORIZONS = [1, 5, 10, 20]
DIRECTION_HORIZONS = [1, 5, 20, 40]
REGIME_DEFS = ["rule", "gmm2", "gmm3"]
N_FOLDS = 7
MIN_IDX = 260  # feature warm-up (252-day z-score / drawdown windows)
INITIAL_TRAIN_VAL = 1000
TEST_STEP = 235
SEED = 42
TARGET = 0.70

GMM_COLS = ["ret_20d", "rv_20d", "vix_z"]
FEATURES = [
    "ret_1d", "ret_5d", "ret_10d", "ret_20d", "ret_60d",
    "rv_5d", "rv_20d", "rv_60d", "rv_ratio",
    "px_sma50", "px_sma100", "px_sma200", "drawdown_252",
    "vix_log", "vix_z", "vix_chg_5d", "tnx_chg_5d",
]


# ===========================================================================
# Strictly causal feature builder (every value at row t uses rows <= t only)
# ===========================================================================
def build_causal_regime_features(df: pd.DataFrame, close_col: str = "Close") -> pd.DataFrame:
    """Causal regime feature frame indexed like `df` (rolling windows only look back)."""
    close = df[close_col].astype(float)
    logc = np.log(close)
    r1 = logc.diff()
    out = pd.DataFrame(index=df.index)
    out["ret_1d"] = r1
    for k in (5, 10, 20, 60):
        out[f"ret_{k}d"] = logc.diff(k)
    for k in (5, 20, 60):
        out[f"rv_{k}d"] = r1.rolling(k, min_periods=k).std() * math.sqrt(252.0)
    out["rv_ratio"] = out["rv_5d"] / out["rv_20d"].replace(0.0, np.nan)
    for k in (50, 100, 200):
        out[f"px_sma{k}"] = close / close.rolling(k, min_periods=k).mean() - 1.0
    out["drawdown_252"] = close / close.rolling(252, min_periods=252).max() - 1.0
    vix = df["VIX_Close"].astype(float)
    out["vix_log"] = np.log(vix)
    out["vix_z"] = (vix - vix.rolling(252, min_periods=252).mean()) / vix.rolling(
        252, min_periods=252
    ).std().replace(0.0, np.nan)
    out["vix_chg_5d"] = np.log(vix).diff(5)
    out["tnx_chg_5d"] = df["TNX_Close"].astype(float).diff(5)
    out = out.replace([np.inf, -np.inf], np.nan)
    return out[FEATURES]


# ===========================================================================
# Train-fitted regime definitions
# ===========================================================================
class RegimeDefinition:
    """Risk-On (Trend Bull Low-Vol) vs Risk-Off (Neutral/Bear High-Vol); fitted on train only."""

    def __init__(self, kind: str):
        self.kind = kind
        self.median_rv20: float | None = None
        self.scaler: RobustScaler | None = None
        self.gmm: GaussianMixture | None = None
        self.bull_comp: int | None = None

    def fit(self, feats_train: pd.DataFrame) -> "RegimeDefinition":
        if self.kind == "rule":
            self.median_rv20 = float(np.median(feats_train["rv_20d"].to_numpy()))
            return self
        k = 2 if self.kind == "gmm2" else 3
        self.scaler = RobustScaler().fit(feats_train[GMM_COLS].to_numpy())
        z = self.scaler.transform(feats_train[GMM_COLS].to_numpy())
        self.gmm = GaussianMixture(
            n_components=k, covariance_type="full", n_init=2, reg_covar=1e-4, random_state=SEED
        ).fit(z)
        m = self.gmm.means_
        self.bull_comp = int(np.argmax(m[:, 0] - m[:, 1] - m[:, 2]))
        return self

    def state(self, feats: pd.DataFrame) -> np.ndarray:
        """1 = Risk-On, 0 = Risk-Off."""
        if self.kind == "rule":
            return (
                (feats["px_sma100"].to_numpy() > 0.0)
                & (feats["rv_20d"].to_numpy() < self.median_rv20)
            ).astype(int)
        z = self.scaler.transform(feats[GMM_COLS].to_numpy())
        return (self.gmm.predict(z) == self.bull_comp).astype(int)

    def posterior_on(self, feats: pd.DataFrame) -> np.ndarray:
        if self.kind == "rule":
            return self.state(feats).astype(float)
        z = self.scaler.transform(feats[GMM_COLS].to_numpy())
        return self.gmm.predict_proba(z)[:, self.bull_comp]


# ===========================================================================
# Statistics helpers
# ===========================================================================
def _f(x: Any, nd: int = 4) -> float | None:
    if x is None:
        return None
    x = float(x)
    if not math.isfinite(x):
        return None
    return round(x, nd)


def binom_p(k: int, n: int, p0: float) -> float | None:
    if n <= 0:
        return None
    p0 = min(max(p0, 1e-6), 1 - 1e-6)
    return float(stats.binomtest(int(k), int(n), p0, alternative="greater").pvalue)


def mcc(y: np.ndarray, p: np.ndarray) -> float:
    tp = float(np.sum((y == 1) & (p == 1)))
    tn = float(np.sum((y == 0) & (p == 0)))
    fp = float(np.sum((y == 0) & (p == 1)))
    fn = float(np.sum((y == 1) & (p == 0)))
    d = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return 0.0 if d == 0 else (tp * tn - fp * fn) / d


def score(y: np.ndarray, pred: np.ndarray, prob: np.ndarray | None, base_pred: np.ndarray) -> dict:
    n = int(len(y))
    if n == 0:
        return {"N": 0}
    k = int((y == pred).sum())
    acc = k / n
    base_k = int((y == base_pred).sum())
    base_acc = base_k / n
    out = {
        "N": n,
        "Acc_pct": _f(100 * acc, 2),
        "BalAcc_pct": _f(100 * balanced_accuracy_score(y, pred), 2) if len(np.unique(y)) > 1 else None,
        "ROC_AUC": None,
        "MCC": _f(mcc(y, pred)),
        "p_vs_50": _f(binom_p(k, n, 0.5), 6),
        "base_acc_pct": _f(100 * base_acc, 2),
        "p_vs_base": _f(binom_p(k, n, base_acc), 6),
        "up_rate_pct": _f(100 * float(y.mean()), 2),
    }
    if prob is not None and len(np.unique(y)) > 1:
        out["ROC_AUC"] = _f(roc_auc_score(y, prob))
    return out


# ===========================================================================
# Model fitting
# ===========================================================================
def _lr() -> LogisticRegression:
    return LogisticRegression(penalty="l2", C=0.5, max_iter=400, solver="lbfgs")


def _hgb() -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(
        max_iter=40, max_depth=3, learning_rate=0.08, min_samples_leaf=30,
        l2_regularization=1.0, early_stopping=False, random_state=SEED,
    )


def fit_proba(model, Xtr, ytr, Xte_list):
    """Fit with graceful single-class fallback; returns list of P(class 1)."""
    if len(np.unique(ytr)) < 2:
        c = float(ytr.mean()) if len(ytr) else 0.5
        return [np.full(len(X), c) for X in Xte_list]
    model.fit(Xtr, ytr)
    return [model.predict_proba(X)[:, 1] for X in Xte_list]


def best_threshold(y: np.ndarray, p: np.ndarray) -> float:
    if len(np.unique(y)) < 2:
        return 0.5
    grid = np.linspace(0.3, 0.7, 41)
    sc = [balanced_accuracy_score(y, (p >= g).astype(int)) for g in grid]
    return float(grid[int(np.argmax(sc))])


# ===========================================================================
# Track 1 -- regime persistence
# ===========================================================================
REGIME_MODELS = ["Markov Persistence", "Logistic L2", "HistGB", "GMM-Filtered Ensemble"]


def run_regime_persistence(F: pd.DataFrame, H: int, kind: str) -> dict:
    n = len(F)
    splits = make_purged_walkforward_splits(
        n, INITIAL_TRAIN_VAL, TEST_STEP, H, min_idx=MIN_IDX, max_folds=N_FOLDS
    )
    X_all = F.to_numpy()
    acc_store: dict[str, dict[str, list]] = {
        m: {"y": [], "pred": [], "prob": [], "fold": [], "step": []} for m in REGIME_MODELS
    }
    base_pred_store: list[np.ndarray] = []
    persist_store: list[np.ndarray] = []
    y_store: list[np.ndarray] = []
    step_store: list[np.ndarray] = []
    fold_id: list[np.ndarray] = []
    for sp in splits:
        tr, va, te = sp["train_idx"], sp["val_idx"], sp["test_idx"]
        rd = RegimeDefinition(kind).fit(F.iloc[tr])
        s_all = np.full(n, -1)
        valid = np.arange(MIN_IDX, n)
        s_all[valid] = rd.state(F.iloc[valid])
        post_all = np.zeros(n)
        post_all[valid] = rd.posterior_on(F.iloc[valid])

        # Markov transition matrix  P(s_{t+H} = on | s_t)  from train only
        s_tr, y_tr = s_all[tr], s_all[tr + H]
        p_on_given = {}
        for s in (0, 1):
            m = s_tr == s
            p_on_given[s] = (float(y_tr[m].sum()) + 1.0) / (float(m.sum()) + 2.0)
        markov = lambda idx: np.array([p_on_given[int(s)] for s in s_all[idx]])  # noqa: E731

        scaler = RobustScaler().fit(X_all[tr])
        Xtr, Xva, Xte = (scaler.transform(X_all[i]) for i in (tr, va, te))
        ytr, yva, yte = s_all[tr + H], s_all[va + H], s_all[te + H]

        def aug(idx, X):
            return np.column_stack([X, s_all[idx], post_all[idx], markov(idx)])

        lr_p = fit_proba(_lr(), Xtr, ytr, [Xva, Xte])
        hg_p = fit_proba(_hgb(), Xtr, ytr, [Xva, Xte])
        lr_a = fit_proba(_lr(), aug(tr, Xtr), ytr, [aug(va, Xva), aug(te, Xte)])
        hg_a = fit_proba(_hgb(), aug(tr, Xtr), ytr, [aug(va, Xva), aug(te, Xte)])
        ens_va = (lr_a[0] + hg_a[0] + markov(va)) / 3.0
        ens_te = (lr_a[1] + hg_a[1] + markov(te)) / 3.0
        thr_ens = best_threshold(yva, ens_va)  # val-only decision threshold
        mk_va, mk_te = markov(va), markov(te)

        preds = {
            "Markov Persistence": (mk_te, (mk_te >= 0.5).astype(int)),
            "Logistic L2": (lr_p[1], (lr_p[1] >= 0.5).astype(int)),
            "HistGB": (hg_p[1], (hg_p[1] >= 0.5).astype(int)),
            "GMM-Filtered Ensemble": (ens_te, (ens_te >= thr_ens).astype(int)),
        }
        step_mask = np.zeros(len(te), dtype=bool)
        step_mask[::H] = True
        for m, (pr, pd_) in preds.items():
            acc_store[m]["y"].append(yte)
            acc_store[m]["pred"].append(pd_)
            acc_store[m]["prob"].append(pr)
        majority = int(round(float(ytr.mean())))
        base_pred_store.append(np.full(len(te), majority))
        persist_store.append(s_all[te])  # "tomorrow = today" persistence of observable regime
        y_store.append(yte)
        step_store.append(step_mask)
        fold_id.append(np.full(len(te), sp["fold"]))

    y = np.concatenate(y_store)
    base = np.concatenate(base_pred_store)
    pers = np.concatenate(persist_store)
    steps = np.concatenate(step_store)
    folds = np.concatenate(fold_id)
    pers_acc = float((pers == y).mean())
    res: dict[str, Any] = {
        "n_folds": len(splits),
        "regime_on_rate_pct": _f(100 * float(y.mean()), 2),
        "persistence_acc_pct": _f(100 * pers_acc, 2),
        "models": {},
    }
    for m in REGIME_MODELS:
        pred = np.concatenate(acc_store[m]["pred"])
        prob = np.concatenate(acc_store[m]["prob"])
        full = score(y, pred, prob, base)
        full["per_fold_acc_pct"] = [
            _f(100 * float((y[folds == f] == pred[folds == f]).mean()), 2) for f in sorted(set(folds))
        ]
        full["p_vs_persistence"] = _f(binom_p(int((y == pred).sum()), len(y), pers_acc), 6)
        full["lift_vs_persistence_pp"] = _f(100 * float((y == pred).mean()) - 100 * pers_acc, 2)
        nonov = score(y[steps], pred[steps], prob[steps], base[steps])
        nonov["persistence_acc_pct"] = _f(100 * float((pers[steps] == y[steps]).mean()), 2)
        res["models"][m] = {"oos_100pct_coverage": full, "non_overlapping_step_H": nonov}
    return res


# ===========================================================================
# Track 2 -- directional sign conditioned on regime
# ===========================================================================
DIR_MODELS = ["Always-Mode (Train)", "Logistic L2", "HistGB", "Blend LR+HGB"]


def run_direction_in_regime(F: pd.DataFrame, close: np.ndarray, H: int, kind: str) -> dict:
    n = len(F)
    splits = make_purged_walkforward_splits(
        n, INITIAL_TRAIN_VAL, TEST_STEP, H, min_idx=MIN_IDX, max_folds=N_FOLDS
    )
    X_all = F.to_numpy()
    y_dir = np.full(n, -1)
    y_dir[: n - H] = (close[H:] > close[: n - H]).astype(int)
    store = {
        r: {m: {"y": [], "pred": [], "prob": [], "fold": [], "step": [], "base": []} for m in DIR_MODELS}
        for r in ("risk_on", "risk_off")
    }
    for sp in splits:
        tr, va, te = sp["train_idx"], sp["val_idx"], sp["test_idx"]
        rd = RegimeDefinition(kind).fit(F.iloc[tr])
        s_all = np.full(n, -1)
        valid = np.arange(MIN_IDX, n)
        s_all[valid] = rd.state(F.iloc[valid])
        scaler = RobustScaler().fit(X_all[tr])
        Xs = scaler.transform(X_all)  # frozen train-only transform
        step_mask = np.zeros(n, dtype=bool)
        step_mask[te[::H]] = True
        for rname, rval in (("risk_on", 1), ("risk_off", 0)):
            tr_r = tr[s_all[tr] == rval]
            te_r = te[s_all[te] == rval]
            if len(te_r) == 0:
                continue
            ytr = y_dir[tr_r]
            yte = y_dir[te_r]
            mode = int(round(float(ytr.mean()))) if len(ytr) else 1
            ok = len(tr_r) >= 80 and len(np.unique(ytr)) > 1
            if ok:
                p_lr = fit_proba(_lr(), Xs[tr_r], ytr, [Xs[te_r]])[0]
                p_hg = fit_proba(_hgb(), Xs[tr_r], ytr, [Xs[te_r]])[0]
            else:
                c = float(ytr.mean()) if len(ytr) else 0.5
                p_lr = p_hg = np.full(len(te_r), c)
            p_bl = 0.5 * (p_lr + p_hg)
            out = {
                "Always-Mode (Train)": (np.full(len(te_r), float(mode)), np.full(len(te_r), mode)),
                "Logistic L2": (p_lr, (p_lr >= 0.5).astype(int)),
                "HistGB": (p_hg, (p_hg >= 0.5).astype(int)),
                "Blend LR+HGB": (p_bl, (p_bl >= 0.5).astype(int)),
            }
            for m, (pr, pd_) in out.items():
                st = store[rname][m]
                st["y"].append(yte)
                st["pred"].append(pd_)
                st["prob"].append(pr)
                st["fold"].append(np.full(len(te_r), sp["fold"]))
                st["step"].append(step_mask[te_r])
                st["base"].append(np.full(len(te_r), mode))
    res: dict[str, Any] = {"n_folds": len(splits)}
    for rname in ("risk_on", "risk_off"):
        res[rname] = {}
        for m in DIR_MODELS:
            st = store[rname][m]
            if not st["y"]:
                continue
            y = np.concatenate(st["y"])
            pred = np.concatenate(st["pred"])
            prob = np.concatenate(st["prob"])
            fold = np.concatenate(st["fold"])
            step = np.concatenate(st["step"])
            base = np.concatenate(st["base"])
            ov = score(y, pred, prob, base)
            no = score(y[step], pred[step], prob[step], base[step])
            no["per_fold_acc_pct"] = [
                _f(100 * float((y[step & (fold == f)] == pred[step & (fold == f)]).mean()), 2)
                for f in sorted(set(fold))
                if (step & (fold == f)).sum() > 0
            ]
            res[rname][m] = {"overlapping_all_days": ov, "non_overlapping_step_H": no}
    return res


# ===========================================================================
# Cross-asset agreement
# ===========================================================================
def cohen_kappa(a: np.ndarray, b: np.ndarray) -> float:
    po = float((a == b).mean())
    pe = float(a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean()))
    return 0.0 if pe >= 1 else (po - pe) / (1 - pe)


def cross_asset_agreement(frames: dict[str, pd.DataFrame], H: int = 5) -> dict:
    n = len(next(iter(frames.values())))
    splits = make_purged_walkforward_splits(
        n, INITIAL_TRAIN_VAL, TEST_STEP, H, min_idx=MIN_IDX, max_folds=N_FOLDS
    )
    out: dict[str, Any] = {}
    for kind in REGIME_DEFS:
        states = {t: [] for t in frames}
        for sp in splits:
            for t, F in frames.items():
                rd = RegimeDefinition(kind).fit(F.iloc[sp["train_idx"]])
                states[t].append(rd.state(F.iloc[sp["test_idx"]]))
        st = {t: np.concatenate(v) for t, v in states.items()}
        tk = list(frames)
        pair = {}
        for i in range(len(tk)):
            for j in range(i + 1, len(tk)):
                a, b = st[tk[i]], st[tk[j]]
                pair[f"{tk[i]}-{tk[j]}"] = {
                    "agreement_pct": _f(100 * float((a == b).mean()), 2),
                    "cohen_kappa": _f(cohen_kappa(a, b)),
                }
        allagree = float(np.mean([(st["AAPL"] == st["SPY"]) & (st["SPY"] == st["QQQ"])]))
        out[kind] = {
            "pairwise": pair,
            "all_three_agree_pct": _f(100 * allagree, 2),
            "risk_on_rate_pct": {t: _f(100 * float(st[t].mean()), 2) for t in tk},
        }
    return out


# ===========================================================================
# Main
# ===========================================================================
def _run_ticker(t: str) -> tuple[str, dict, dict]:
    """Worker: tracks 1 and 2 for one ticker (independent of the other tickers)."""
    df = pd.read_csv(DATA_PATH, parse_dates=["Date"]).sort_values("Date").reset_index(drop=True)
    col = TICKERS[t]
    F = build_causal_regime_features(df, close_col=col)
    close = df[col].to_numpy(dtype=float)
    t1: dict[str, Any] = {}
    t2: dict[str, Any] = {}
    for kind in REGIME_DEFS:
        t1[kind] = {f"H{H}": run_regime_persistence(F, H, kind) for H in REGIME_HORIZONS}
        t2[kind] = {f"H{H}": run_direction_in_regime(F, close, H, kind) for H in DIRECTION_HORIZONS}
    return t, t1, t2


def main() -> dict:
    t0 = time.time()
    df = pd.read_csv(DATA_PATH, parse_dates=["Date"]).sort_values("Date").reset_index(drop=True)
    assert df.shape == (2927, 10) or df.shape[0] == 2927, df.shape
    dates = df["Date"].dt.strftime("%Y-%m-%d")
    feats: dict[str, pd.DataFrame] = {}
    closes: dict[str, np.ndarray] = {}
    for t, col in TICKERS.items():
        F = build_causal_regime_features(df, close_col=col)
        assert F.iloc[MIN_IDX:].notna().all().all(), f"NaN in warmed-up features for {t}"
        feats[t] = F
        closes[t] = df[col].to_numpy(dtype=float)

    result: dict[str, Any] = {
        "meta": {
            "data": "raw_data/prices/AAPL_ohlcv_extended.csv",
            "rows": int(len(df)),
            "date_range": [dates.iloc[0], dates.iloc[-1]],
            "tickers": list(TICKERS),
            "walk_forward": {
                "folds": N_FOLDS, "initial_train_val": INITIAL_TRAIN_VAL,
                "test_step": TEST_STEP, "min_idx": MIN_IDX, "purge": "horizon H",
            },
            "fit_scope": "Scaler, GMM, median RV20, Markov matrix, classifiers: train_idx only; "
                         "ensemble threshold: val_idx only",
            "regime_definitions": {
                "rule": "Risk-On = Close > SMA100 and RV20 < train median RV20",
                "gmm2": "2-state GMM on [ret_20d, rv_20d, vix_z]; Risk-On = bull low-vol component",
                "gmm3": "3-state GMM on [ret_20d, rv_20d, vix_z]; Risk-On = bull low-vol component",
            },
            "features": FEATURES,
        },
        "track1_regime_persistence": {},
        "track2_direction_in_regime": {},
        "cross_asset_agreement": {},
    }

    folds_info = {}
    for H in sorted(set(REGIME_HORIZONS + DIRECTION_HORIZONS)):
        sp = make_purged_walkforward_splits(
            len(df), INITIAL_TRAIN_VAL, TEST_STEP, H, min_idx=MIN_IDX, max_folds=N_FOLDS
        )
        folds_info[str(H)] = [
            {
                "fold": s["fold"],
                "train": [int(s["train_idx"][0]), int(s["train_idx"][-1])],
                "val": [int(s["val_idx"][0]), int(s["val_idx"][-1])],
                "test": [int(s["test_idx"][0]), int(s["test_idx"][-1])],
                "test_dates": [dates.iloc[int(s["test_idx"][0])], dates.iloc[int(s["test_idx"][-1])]],
                "purge_ok": bool(
                    s["train_idx"][-1] + H <= s["val_idx"][0] and s["val_idx"][-1] + H <= s["test_idx"][0]
                ),
            }
            for s in sp
        ]
    result["meta"]["folds"] = folds_info

    from concurrent.futures import ProcessPoolExecutor

    with ProcessPoolExecutor(max_workers=3) as ex:
        outs = {t: (a, b) for t, a, b in ex.map(_run_ticker, list(TICKERS))}
    for t in TICKERS:
        result["track1_regime_persistence"][t] = outs[t][0]
        result["track2_direction_in_regime"][t] = outs[t][1]
    print(f"[{time.time() - t0:5.1f}s] tracks 1-2 done", flush=True)

    result["cross_asset_agreement"] = cross_asset_agreement(feats, H=5)

    # ---------------- achieved >= 70% lists + cross-asset generalisation ----------------
    ach1, ach2 = [], []
    cross1: dict[str, dict] = {}
    for t in TICKERS:
        for kind in REGIME_DEFS:
            for H in REGIME_HORIZONS:
                r = result["track1_regime_persistence"][t][kind][f"H{H}"]
                for m, v in r["models"].items():
                    a = v["oos_100pct_coverage"]
                    key = f"{kind}|H{H}|{m}"
                    cross1.setdefault(key, {})[t] = a["Acc_pct"]
                    if a["Acc_pct"] >= 100 * TARGET:
                        ach1.append({
                            "track": "regime_persistence", "ticker": t, "regime_def": kind, "H": H, "model": m,
                            "N": a["N"], "Acc_pct": a["Acc_pct"], "BalAcc_pct": a["BalAcc_pct"],
                            "ROC_AUC": a["ROC_AUC"], "p_vs_50": a["p_vs_50"], "p_vs_base": a["p_vs_base"],
                            "persistence_acc_pct": r["persistence_acc_pct"],
                            "lift_vs_persistence_pp": a["lift_vs_persistence_pp"],
                            "p_vs_persistence": a["p_vs_persistence"],
                            "beats_persistence": bool(
                                a["lift_vs_persistence_pp"] is not None
                                and a["lift_vs_persistence_pp"] > 0
                                and a["p_vs_persistence"] is not None
                                and a["p_vs_persistence"] < 0.05
                            ),
                        })
    for t in TICKERS:
        for kind in REGIME_DEFS:
            for H in DIRECTION_HORIZONS:
                r = result["track2_direction_in_regime"][t][kind][f"H{H}"]
                for rname in ("risk_on", "risk_off"):
                    for m, v in r.get(rname, {}).items():
                        a = v["non_overlapping_step_H"]
                        if a.get("N", 0) >= 30 and a["Acc_pct"] >= 100 * TARGET:
                            ach2.append({
                                "track": "direction_in_regime", "ticker": t, "regime_def": kind, "H": H,
                                "regime": rname, "model": m, "N": a["N"], "Acc_pct": a["Acc_pct"],
                                "BalAcc_pct": a["BalAcc_pct"], "p_vs_50": a["p_vs_50"],
                                "base_acc_pct": a["base_acc_pct"], "p_vs_base": a["p_vs_base"],
                                "skill_beyond_base": bool(a["p_vs_base"] is not None and a["p_vs_base"] < 0.05),
                                "meaningful_N_ge_100": bool(a["N"] >= 100),
                                "is_always_mode_baseline": m.startswith("Always"),
                            })
    ach1.sort(key=lambda d: -d["Acc_pct"])
    ach2.sort(key=lambda d: -d["Acc_pct"])
    result["cross_asset_generalisation"] = {
        "track1_all_three_tickers_ge_70": [
            {"config": k, "acc_pct_by_ticker": v}
            for k, v in sorted(cross1.items())
            if len(v) == 3 and min(v.values()) >= 100 * TARGET
        ][:200],
        "track1_configs_total": len(cross1),
        "track1_configs_all_three_ge_70": int(
            sum(1 for v in cross1.values() if len(v) == 3 and min(v.values()) >= 100 * TARGET)
        ),
    }
    result["achieved_70_plus"] = {
        "regime_persistence": ach1,
        "direction_in_regime": ach2,
        "counts": {
            "regime_persistence_total": len(ach1),
            "regime_persistence_beats_persistence": int(sum(a["beats_persistence"] for a in ach1)),
            "direction_in_regime_total": len(ach2),
            "direction_in_regime_skill_beyond_base": int(sum(a["skill_beyond_base"] for a in ach2)),
            "direction_in_regime_skill_beyond_base_N_ge_100": int(
                sum(a["skill_beyond_base"] and a["meaningful_N_ge_100"] for a in ach2)
            ),
        },
    }
    result["meta"]["runtime_sec"] = _f(time.time() - t0, 1)

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_PATH, "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2, allow_nan=False)
    print(f"saved {OUT_PATH}  ({time.time() - t0:.1f}s)")
    return result


if __name__ == "__main__":
    main()
