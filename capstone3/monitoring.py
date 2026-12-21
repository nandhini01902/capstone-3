"""Accuracy monitoring from a weekly human-reviewed sample (Deliverable 5).

Every week N production documents are segmented. Humans review a *sample* of n of them
(true page boundaries become known for those). We estimate production boundary-F1 from
the sample and track it over time.

Sampling is stratified by cheap risk signals (rule failures / uncertain boundary scores)
so reviewers see more of the documents most likely to be wrong, and the estimator
re-weights strata by N_h / n_h (Horvitz-Thompson) so it stays unbiased.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .metrics import boundary_counts, labels_to_gaps


def doc_counts(true_labels, pred_labels) -> tuple[int, int, int]:
    return boundary_counts(labels_to_gaps(true_labels), labels_to_gaps(pred_labels), tol=0)


def f1_from_counts(tp, fp, fn) -> float:
    d = 2 * tp + fp + fn
    return 2 * tp / d if d else 1.0


def stratified_sample(week: pd.DataFrame, n: int, rng: np.random.RandomState,
                      risky_share: float = 0.6, stratify: bool = True) -> pd.DataFrame:
    """week columns: doc_id, tp, fp, fn, risky(bool). Returns sample with weight column."""
    N = len(week)
    n = min(n, N)
    if not stratify:
        idx = rng.choice(N, n, replace=False)
        s = week.iloc[idx].copy()
        s["stratum"], s["weight"] = "all", N / n
        return s
    hi, lo = week[week["risky"]], week[~week["risky"]]
    n_hi = min(len(hi), int(round(n * risky_share)))
    n_lo = min(len(lo), n - n_hi)
    n_hi = min(len(hi), n - n_lo)  # give unused budget back
    parts = []
    for name, grp, k in (("risky", hi, n_hi), ("clean", lo, n_lo)):
        if k <= 0 or len(grp) == 0:
            continue
        s = grp.iloc[rng.choice(len(grp), k, replace=False)].copy()
        s["stratum"], s["weight"] = name, len(grp) / k
        parts.append(s)
    return pd.concat(parts)


def estimate_f1(sample: pd.DataFrame) -> float:
    w = sample["weight"].values
    return f1_from_counts((w * sample["tp"]).sum(), (w * sample["fp"]).sum(), (w * sample["fn"]).sum())


def bootstrap_ci(sample: pd.DataFrame, n_boot: int = 400, seed: int = 0, alpha: float = 0.05):
    rng = np.random.RandomState(seed)
    est = []
    groups = [g for _, g in sample.groupby("stratum")]
    for _ in range(n_boot):
        parts = [g.iloc[rng.randint(0, len(g), len(g))] for g in groups]
        est.append(estimate_f1(pd.concat(parts)))
    return float(np.quantile(est, alpha / 2)), float(np.quantile(est, 1 - alpha / 2))


def run_monitoring(weeks: list[pd.DataFrame], sample_size: int = 60, target_f1: float = 0.90,
                   rolling: int = 4, n_repeats: int = 200, seed: int = 0, stratify: bool = True) -> pd.DataFrame:
    """weeks: list of per-week DataFrames (doc_id, tp, fp, fn, risky). Returns one row per week."""
    rng = np.random.RandomState(seed)
    rows, samples = [], []
    base_risky = weeks[0]["risky"].mean()
    for w, wk in enumerate(weeks):
        true_f1 = f1_from_counts(wk["tp"].sum(), wk["fp"].sum(), wk["fn"].sum())
        s = stratified_sample(wk, sample_size, rng, stratify=stratify)
        samples.append(s)
        est = estimate_f1(s)
        lo, hi = bootstrap_ci(s, seed=seed + w)
        # repeated-sampling error: how far off is a typical weekly sample?
        reps = [abs(estimate_f1(stratified_sample(wk, sample_size, rng, stratify=stratify)) - true_f1)
                for _ in range(n_repeats)]
        # rolling window pools the last k weeks' samples (each keeps its own weights)
        lo_w = max(0, w - rolling + 1)
        pool = pd.concat(samples[lo_w:w + 1])
        roll_est = estimate_f1(pool)
        allw = pd.concat(weeks[lo_w:w + 1])
        roll_true = f1_from_counts(allw["tp"].sum(), allw["fp"].sum(), allw["fn"].sum())
        # drift signal on the (free) risky-rate, no human review required
        p0, p1 = base_risky, wk["risky"].mean()
        se = np.sqrt(max(p0 * (1 - p0), 1e-6) / len(wk))
        rows.append({
            "week": w + 1, "n_docs": len(wk), "n_reviewed": len(s),
            "true_f1": true_f1, "est_f1": est, "ci_lo": lo, "ci_hi": hi,
            "error_pts": abs(est - true_f1) * 100,
            "mean_abs_error_pts_repeated": float(np.mean(reps)) * 100,
            "p95_abs_error_pts_repeated": float(np.quantile(reps, 0.95)) * 100,
            "rolling_est_f1": roll_est, "rolling_true_f1": roll_true,
            "rolling_error_pts": abs(roll_est - roll_true) * 100,
            "risky_rate": p1,
            "alert_accuracy": bool(hi < target_f1) or bool(est < target_f1 and lo < target_f1 - 0.02),
            "alert_drift": bool(abs(p1 - p0) > 3 * se),
        })
    return pd.DataFrame(rows)


def plot_monitoring(df: pd.DataFrame, target_f1: float, path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7.5, 4))
    ax.fill_between(df["week"], df["ci_lo"], df["ci_hi"], alpha=0.2, color="#4C72B0", label="95% CI (sample)")
    ax.plot(df["week"], df["est_f1"], "o-", color="#4C72B0", label="monitored F1 (human-reviewed sample)")
    ax.plot(df["week"], df["true_f1"], "s--", color="#222222", label="true F1 (all docs)")
    ax.axhline(target_f1, color="#C44E52", ls=":", label=f"target {target_f1:.2f}")
    ax.set_xlabel("week"); ax.set_ylabel("boundary F1 (exact)"); ax.set_title("Weekly accuracy monitoring")
    ax.legend(fontsize=8, loc="lower left"); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)
