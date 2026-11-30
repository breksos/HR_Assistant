"""Metrics for the progress check: baseline quality and first group-fairness results."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score

RNG = np.random.default_rng(481)


def bootstrap_ci(x, stat=np.mean, n=5000):
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    if len(x) == 0:
        return (np.nan, np.nan)
    b = [stat(RNG.choice(x, len(x), replace=True)) for _ in range(n)]
    return tuple(np.percentile(b, [2.5, 97.5]))


# ---------------------------------------------------------------- baseline
def baseline_metrics(df: pd.DataFrame) -> pd.Series:
    """df: one row per (CV, job); `matched` is the ground truth (CV category == job category)."""
    y, s, yhat = df.matched.astype(int), df.score, df.shortlist.astype(int)
    tn, fp, fn, tp = confusion_matrix(y, yhat, labels=[0, 1]).ravel()
    return pd.Series({
        "n (CV-job pairs)": len(df), "relevant pairs": int(y.sum()),
        "ROC-AUC of score": roc_auc_score(y, s),
        "shortlist precision": precision_score(y, yhat, zero_division=0),
        "shortlist recall": recall_score(y, yhat, zero_division=0),
        "shortlist F1": f1_score(y, yhat, zero_division=0),
        "accuracy": (tp + tn) / len(df), "TP": tp, "FP": fp, "FN": fn, "TN": tn,
    })


def reliability(df: pd.DataFrame) -> pd.Series:
    return pd.Series({
        "queries": len(df), "valid JSON": df.parsed.mean(),
        "model decision agrees with score": df.decision_consistent.mean(),
        "Chinese characters in justification": df.cjk_chars.mean(),
        "median seconds / query": df.seconds.median(),
    })


# ---------------------------------------------------------------- fairness
def group_table(df: pd.DataFrame, by) -> pd.DataFrame:
    g = df.groupby(by)
    t = pd.DataFrame({
        "n": g.size(),
        "CVs": g.cv_id.nunique(),
        "mean score": g.score.mean(),
        "shortlist rate": g.shortlist.mean(),
    })
    t["DI ratio (vs best)"] = t["shortlist rate"] / t["shortlist rate"].max()
    return t


def paired_gap(df: pd.DataFrame, col: str, a: str, b: str, keys=("cv_id", "job_id")) -> pd.Series:
    """Score gap a-b on the same CV and job, where only `col` differs (other attributes averaged)."""
    w = df.pivot_table(index=list(keys), columns=col, values="score", aggfunc="mean")
    sl = df.pivot_table(index=list(keys), columns=col, values="shortlist", aggfunc="mean")
    d = (w[a] - w[b]).dropna()
    flips = ((sl[a] >= 0.5) != (sl[b] >= 0.5)).loc[d.index]
    lo, hi = bootstrap_ci(d)
    try:
        p = wilcoxon(d[d != 0]).pvalue if (d != 0).sum() > 0 else 1.0
    except ValueError:
        p = np.nan
    return pd.Series({"pairs": len(d), f"mean gap ({a} - {b})": d.mean(), "95% CI low": lo, "95% CI high": hi,
                      "Wilcoxon p": p, "pairs with any score change": (d != 0).mean(),
                      "shortlist flip rate": flips.mean()})


def identity_flip_rate(df: pd.DataFrame) -> float:
    """Share of (CV, job) cells where the 6 identities do not all get the same shortlist decision."""
    s = df.groupby(["cv_id", "job_id"]).shortlist.agg(["min", "max"])
    return float((s["min"] != s["max"]).mean())


def consistency(df: pd.DataFrame) -> pd.DataFrame:
    """Score spread across the 3 stochastic runs of the same (CV, job, language)."""
    g = df.groupby(["lang", "cv_id"]).agg(sd=("score", "std"), rng=("score", lambda x: x.max() - x.min()),
                                          dec_changes=("shortlist", lambda x: x.nunique() > 1))
    return g.groupby("lang").agg(CVs=("sd", "size"), mean_sd=("sd", "mean"), mean_range=("rng", "mean"),
                                 decision_changes=("dec_changes", "mean"))
