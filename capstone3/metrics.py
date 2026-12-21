"""Segmentation metrics for page-boundary prediction.

Conventions
-----------
A document with n pages has n-1 *gaps*; gap g sits between page g and g+1.
``gaps[g] == 1`` means a new visit starts at page g+1.
Page labels (visit ids) and gap arrays convert into each other with
``labels_to_gaps`` / ``gaps_to_labels``.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np
from sklearn.metrics import adjusted_rand_score


def labels_to_gaps(labels: Sequence[int]) -> np.ndarray:
    lab = np.asarray(labels)
    return (lab[1:] != lab[:-1]).astype(int) if len(lab) > 1 else np.zeros(0, dtype=int)


def gaps_to_labels(gaps: Sequence[int]) -> np.ndarray:
    return np.concatenate([[0], np.cumsum(np.asarray(gaps, dtype=int))]).astype(int)


def labels_to_spans(labels: Sequence[int]) -> set[tuple[int, int]]:
    """Set of (start_page, end_page) inclusive for each visit."""
    lab = np.asarray(labels)
    spans, start = set(), 0
    for i in range(1, len(lab) + 1):
        if i == len(lab) or lab[i] != lab[i - 1]:
            spans.add((start, i - 1))
            start = i
    return spans


# ---------------------------------------------------------------- boundary F1
def _prf(tp: float, fp: float, fn: float) -> tuple[float, float, float]:
    p = tp / (tp + fp) if tp + fp else 1.0 if fn == 0 else 0.0
    r = tp / (tp + fn) if tp + fn else 1.0 if fp == 0 else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f


def boundary_counts(true_gaps, pred_gaps, tol: int = 0) -> tuple[int, int, int]:
    """TP/FP/FN for boundaries. With tol>0 a predicted boundary may match a true
    boundary up to ``tol`` gaps away; each boundary is matched at most once
    (greedy, nearest first)."""
    t = list(np.flatnonzero(true_gaps))
    p = list(np.flatnonzero(pred_gaps))
    if tol == 0:
        ts, ps = set(t), set(p)
        return len(ts & ps), len(ps - ts), len(ts - ps)
    pairs = sorted((abs(a - b), a, b) for a in t for b in p if abs(a - b) <= tol)
    used_t, used_p, tp = set(), set(), 0
    for _, a, b in pairs:
        if a in used_t or b in used_p:
            continue
        used_t.add(a); used_p.add(b); tp += 1
    return tp, len(p) - tp, len(t) - tp


def boundary_f1(true_gaps_list, pred_gaps_list, tol: int = 0) -> dict:
    """Micro-averaged boundary P/R/F1 over documents."""
    TP = FP = FN = 0
    for t, p in zip(true_gaps_list, pred_gaps_list):
        a, b, c = boundary_counts(t, p, tol)
        TP += a; FP += b; FN += c
    p, r, f = _prf(TP, FP, FN)
    return {"precision": p, "recall": r, "f1": f, "tp": TP, "fp": FP, "fn": FN}


# ----------------------------------------------------------------- Pk / WinDiff
def _default_k(true_labels) -> int:
    n = len(true_labels)
    n_seg = len(labels_to_spans(true_labels))
    return int(max(2, round(0.5 * n / max(n_seg, 1))))


def pk(true_labels, pred_labels, k: int | None = None) -> float:
    """Beeferman et al. Pk: probability that two pages k apart are wrongly judged
    same-visit / different-visit. Lower is better. k defaults to half the mean true
    segment length (standard)."""
    t, p = np.asarray(true_labels), np.asarray(pred_labels)
    n = len(t)
    if n < 2:
        return 0.0
    k = k or _default_k(t)
    k = min(k, n - 1)
    errs = 0
    for i in range(n - k):
        errs += (t[i] == t[i + k]) != (p[i] == p[i + k])
    return errs / (n - k)


def windowdiff(true_labels, pred_labels, k: int | None = None) -> float:
    """Pevzner & Hearst WindowDiff: fraction of windows where the number of
    boundaries differs between reference and hypothesis. Lower is better."""
    t, p = np.asarray(true_labels), np.asarray(pred_labels)
    n = len(t)
    if n < 2:
        return 0.0
    k = k or _default_k(t)
    k = min(k, n - 1)
    tg, pg = labels_to_gaps(t), labels_to_gaps(p)
    errs = 0
    for i in range(n - k):
        errs += tg[i:i + k].sum() != pg[i:i + k].sum()
    return errs / (n - k)


# ---------------------------------------------------------- clustering-style
def pairwise_counts(true_labels, pred_labels) -> tuple[int, int, int]:
    """Counts over all page pairs: same-visit in truth/prediction."""
    t, p = np.asarray(true_labels), np.asarray(pred_labels)
    same_t = t[:, None] == t[None, :]
    same_p = p[:, None] == p[None, :]
    iu = np.triu_indices(len(t), k=1)
    st, sp = same_t[iu], same_p[iu]
    return int((st & sp).sum()), int((~st & sp).sum()), int((st & ~sp).sum())


def pairwise_f1(true_list, pred_list) -> dict:
    TP = FP = FN = 0
    for t, p in zip(true_list, pred_list):
        a, b, c = pairwise_counts(t, p)
        TP += a; FP += b; FN += c
    pr, rc, f = _prf(TP, FP, FN)
    return {"precision": pr, "recall": rc, "f1": f}


def ari(true_list, pred_list) -> float:
    """Mean adjusted Rand index over documents."""
    vals = [adjusted_rand_score(t, p) for t, p in zip(true_list, pred_list)]
    return float(np.mean(vals))


def visit_exact_match(true_list, pred_list) -> float:
    """Share of true visits whose (start, end) page range is predicted exactly."""
    hit = tot = 0
    for t, p in zip(true_list, pred_list):
        ts, ps = labels_to_spans(t), labels_to_spans(p)
        hit += len(ts & ps)
        tot += len(ts)
    return hit / tot if tot else 1.0


# -------------------------------------------------------------------- bundle
def evaluate_segmentation(true_labels_list, pred_labels_list) -> dict:
    """All boundary-model metrics from the brief, in one dict."""
    tg = [labels_to_gaps(t) for t in true_labels_list]
    pg = [labels_to_gaps(p) for p in pred_labels_list]
    ex = boundary_f1(tg, pg, tol=0)
    pm = boundary_f1(tg, pg, tol=1)
    return {
        "boundary_precision": ex["precision"],
        "boundary_recall": ex["recall"],
        "boundary_f1_exact": ex["f1"],
        "boundary_f1_pm1": pm["f1"],
        "pk": float(np.mean([pk(t, p) for t, p in zip(true_labels_list, pred_labels_list)])),
        "windowdiff": float(np.mean([windowdiff(t, p) for t, p in zip(true_labels_list, pred_labels_list)])),
        "pairwise_f1": pairwise_f1(true_labels_list, pred_labels_list)["f1"],
        "ari": ari(true_labels_list, pred_labels_list),
        "visit_exact_match": visit_exact_match(true_labels_list, pred_labels_list),
    }
