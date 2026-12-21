"""AI validation layer (Deliverable 4).

For every predicted visit we compute three independent kinds of evidence:
  1. rule checks      - deterministic consistency checks on parsed page fields
  2. cross-model agreement - do other, differently-built models predict the same span?
  3. LLM judge        - a model reads the visit (+ neighbouring pages) and rules on it
A small logistic-regression *meta-validator*, trained on a held-out calibration split,
combines them into P(visit is wrong); its threshold is chosen on that split to reach the
target error-catch rate with the fewest false flags. Test-set numbers are then honest.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import cohen_kappa_score
from sklearn.preprocessing import StandardScaler

from .config import LLMConfig
from .features import Embedder, parse_page
from .metrics import gaps_to_labels, labels_to_spans
from .models import _page_snippet, parse_json

RULE_COLS = ["r_mrn", "r_date", "r_provider", "r_marker_reset", "r_marker_n", "r_no_start_cue",
             "r_missing_last", "r_duplicate_range", "r_internal_title", "r_long"]


# ------------------------------------------------------------------- rule checks
def rule_checks(pages: list[str]) -> dict:
    infos = [parse_page(t) for t in pages]
    n = len(infos)
    mrns = {i.mrn for i in infos if i.mrn}
    dates = {i.date for i in infos if i.date}
    provs = {i.provider for i in infos if i.provider}
    marks = [i.marker for i in infos if i.marker]
    marker_reset = False
    for j in range(1, n):
        a, b = infos[j - 1].marker, infos[j].marker
        if a and b and (b[0] <= a[0]):
            marker_reset = True
    n_vals = {m[1] for m in marks}
    marker_n = bool(marks and len(n_vals) == 1 and marks[0][0] == 1 and list(n_vals)[0] != n)
    first = infos[0]
    no_start = not (first.has_full_header or first.title or (first.marker and first.marker[0] == 1))
    last = infos[-1]
    missing_last = int(last.marker is not None and last.marker[0] != last.marker[1])
    duplicate_range = int(bool(marks) and len(set(marks)) < len(marks))
    internal_title = any(i.title for i in infos[1:])
    return {"r_mrn": int(len(mrns) > 1), "r_date": int(len(dates) > 1), "r_provider": int(len(provs) > 1),
            "r_marker_reset": int(marker_reset), "r_marker_n": int(marker_n), "r_no_start_cue": int(no_start),
            "r_missing_last": missing_last, "r_duplicate_range": duplicate_range,
            "r_internal_title": int(internal_title), "r_long": int(n > 8)}


# --------------------------------------------------------------------- judges
JUDGE_SYSTEM = ("You audit an automatic page-segmentation system for medical record files. You are given "
                "ONE proposed visit (a run of consecutive pages) plus the page before and after it. "
                "Decide whether the proposed pages are exactly one complete visit: no page from a "
                "different visit merged in, no continuation page of this visit left out, and not "
                "two visits merged. Respond with JSON only.")


class LLMJudge:
    name = "llm_judge"

    def __init__(self, client, cfg: LLMConfig):
        self.client, self.cfg = client, cfg
        self.tokens_in = self.tokens_out = 0
        self.usd = 0.0
        self.latencies: list[float] = []

    def judge(self, pages, start, end) -> float:
        """Returns P(visit is valid)."""
        t0 = time.time()
        n = len(pages)
        parts = []
        if start > 0:
            parts.append(f"=== PREVIOUS PAGE (not in visit) ===\n{_page_snippet(pages[start - 1], self.cfg)}")
        for i in range(start, end + 1):
            parts.append(f"=== VISIT PAGE {i - start + 1} of {end - start + 1} ===\n{_page_snippet(pages[i], self.cfg)}")
        if end < n - 1:
            parts.append(f"=== NEXT PAGE (not in visit) ===\n{_page_snippet(pages[end + 1], self.cfg)}")
        user = "\n\n".join(parts) + '\n\nReturn JSON: {"valid": true|false, "confidence": 0.0-1.0, "issue": "short reason"}'
        try:
            text, tin, tout = self.client.complete(JUDGE_SYSTEM, user, max_tokens=150)
            r = parse_json(text)
            conf = float(np.clip(r.get("confidence", 0.7), 0, 1))
            p = conf if r["valid"] else 1 - conf
        except Exception as e:  # noqa: BLE001
            print(f"[judge] failed: {type(e).__name__}: {e}")
            p, tin, tout = np.nan, 0, 0
        self.tokens_in += tin
        self.tokens_out += tout
        self.usd += tin / 1e6 * self.cfg.price_in_per_m + tout / 1e6 * self.cfg.price_out_per_m
        self.latencies.append(time.time() - t0)
        return p


class HeuristicJudge:
    """OFFLINE STAND-IN for the LLM judge (no label access, no API). Scores a visit by
    embedding coherence inside the span versus similarity across its edges. Replace with
    --llm anthropic for the real judge; numbers from this class are NOT LLM-judge results."""
    name = "heuristic_judge"

    def __init__(self, embedder: Embedder):
        self.embedder = embedder
        self.tokens_in = self.tokens_out = 0
        self.usd = 0.0

    def judge(self, pages, start, end) -> float:
        lo, hi = max(start - 1, 0), min(end + 1, len(pages) - 1)
        E = self.embedder.encode([parse_page(pages[i]).body[:1500] or "empty" for i in range(lo, hi + 1)])
        idx = lambda i: i - lo  # noqa: E731
        cos = lambda a, b: float(E[idx(a)] @ E[idx(b)])  # noqa: E731
        inner = [cos(i, i + 1) for i in range(start, end)]
        coh = min(inner) if inner else 0.6
        edges = []
        if start > 0:
            edges.append(cos(start - 1, start))
        if end < len(pages) - 1:
            edges.append(cos(end, end + 1))
        edge = max(edges) if edges else 0.0
        z = 8 * (coh - edge - 0.15)
        return float(1 / (1 + np.exp(-z)))


# ----------------------------------------------------------- visit-level table
def _agreement(span, other_gaps_list: list[np.ndarray], n_pages: int) -> float:
    s, e = span
    votes = []
    for g in other_gaps_list:
        ok = (s == 0 or g[s - 1] == 1) and (e == n_pages - 1 or g[e] == 1) and (e == s or g[s:e].sum() == 0)
        votes.append(float(ok))
    return float(np.mean(votes)) if votes else np.nan


CUE_COLS = ["next_has_title", "next_has_full_header", "marker_reset", "provider_changed", "date_changed"]


def _cue_features(pair_g: pd.DataFrame | None, s: int, e: int, n: int) -> dict:
    """Boundary-cue strength at the two edges and inside the visit (from the pair table)."""
    r = {}
    if pair_g is None:
        return r
    g = pair_g.set_index("gap")
    for tag, gap in (("st", s - 1), ("en", e)):
        ok = 0 <= gap < n - 1 and gap in g.index
        for c in CUE_COLS + ["emb_dip"]:
            r[f"{tag}_{c}"] = float(g.at[gap, c]) if ok else np.nan
    inner = g.loc[s:e - 1] if e > s else None
    for c in CUE_COLS:
        r[f"in_{c}_max"] = float(np.nanmax(inner[c].values)) if inner is not None and inner[c].notna().any() else 0.0
    r["in_emb_dip_min"] = float(inner["emb_dip"].min()) if inner is not None and inner["emb_dip"].notna().any() else 0.0
    return r


def build_visit_table(docs, primary_probs: dict, primary_th: float, others: dict, judge=None,
                      with_labels=True, pair_df: pd.DataFrame | None = None, ens: dict | None = None) -> pd.DataFrame:
    """One row per predicted visit. ``others`` = {model_name: (probs_by_doc, threshold)}.
    pair_df adds edge/inside cue features; ens = {doc: (member probs, member votes)} adds
    bagging-disagreement features."""
    rows = []
    pair_groups = dict(tuple(pair_df.groupby("doc_id"))) if pair_df is not None else {}
    for d in docs:
        did, pages = d["doc_id"], d["pages"]
        n = len(pages)
        p = primary_probs[did]
        gaps = (p >= primary_th).astype(int)
        spans = sorted(labels_to_spans(gaps_to_labels(gaps)))
        truth = labels_to_spans(d["visit_ids"]) if with_labels and "visit_ids" in d else None
        other_g = [(v[0][did] >= v[1]).astype(int) for v in others.values() if did in v[0]]
        for s, e in spans:
            r = {"doc_id": did, "start": s, "end": e, "n_pages": e - s + 1}
            r.update(rule_checks(pages[s:e + 1]))
            r["n_rule_flags"] = sum(r[c] for c in RULE_COLS)
            r["agreement"] = _agreement((s, e), other_g, n)
            edge_p = []
            if s > 0:
                edge_p.append(p[s - 1])
            if e < n - 1:
                edge_p.append(p[e])
            r["min_edge_prob"] = min(edge_p) if edge_p else 1.0
            r["max_internal_prob"] = p[s:e].max() if e > s else 0.0
            # how close the closest decision in/around this visit was to the threshold
            near = [abs(x - primary_th) for x in (edge_p + list(p[s:e]))]
            r["min_margin"] = min(near) if near else 1.0
            r["n_uncertain"] = sum(1 for x in (edge_p + list(p[s:e])) if 0.15 < x < 0.85)
            r.update(_cue_features(pair_groups.get(did), s, e, n))
            if ens is not None and did in ens:
                P, D = ens[did]
                gidx = ([s - 1] if s > 0 else []) + list(range(s, e)) + ([e] if e < n - 1 else [])
                if gidx:
                    target = np.array([(p[g] >= primary_th) for g in gidx], dtype=float)
                    r["ens_std_max"] = float(P[:, gidx].std(axis=0).max())
                    r["ens_disagree"] = float((D[:, gidx] != target[None, :]).mean())
                    r["ens_any_flip"] = float((D[:, gidx] != target[None, :]).any(axis=1).mean())
                else:
                    r["ens_std_max"] = r["ens_disagree"] = r["ens_any_flip"] = 0.0
            r["judge_prob"] = judge.judge(pages, s, e) if judge is not None else np.nan
            if truth is not None:
                r["correct"] = int((s, e) in truth)
            rows.append(r)
    return pd.DataFrame(rows)


# ------------------------------------------------------------- meta-validator
META_BASE = RULE_COLS + ["n_rule_flags", "agreement", "min_edge_prob", "max_internal_prob",
                         "judge_prob", "n_pages", "min_margin", "n_uncertain"]
META_COLS = META_BASE  # replaced per-fit by the columns actually present (see MetaValidator.fit)


class MetaValidator:
    """Two-stage validator that outputs P(visit is wrong).

    Stage A (no judge): logistic regression on rule flags, cross-model agreement, boundary-score
        margins and bagging disagreement, trained on the CROSS-FITTED pool (every visit scored by
        models that never saw its document) - several thousand labelled visits.
    Stage B (judge): the judge is expensive, so it only exists on the calibration split. A 2-feature
        logistic regression [stage-A logit, judge logit] is fitted there - but ONLY if the judge
        shows real signal (AUC >= ``min_judge_auc`` on calibration). An uninformative judge
        (e.g. the offline heuristic) is dropped instead of being allowed to add noise.
    The flag threshold is the lowest-false-flag point that reaches ``target_catch``.
    """
    LOG = ("min_margin", "ens_std_max", "max_internal_prob", "n_pages")

    def __init__(self, target_catch: float = 0.85, max_false_flag: float = 0.10, min_judge_auc: float = 0.60):
        self.target_catch, self.max_ff, self.min_judge_auc = target_catch, max_false_flag, min_judge_auc
        self.scaler = StandardScaler()
        self.A = LogisticRegression(max_iter=4000, C=1.0, class_weight="balanced")
        self.B = LogisticRegression(max_iter=1000, C=1.0)
        self.use_judge, self.judge_auc, self.threshold = False, float("nan"), 0.5

    @staticmethod
    def feature_cols(df: pd.DataFrame) -> list[str]:
        extra = [c for c in df.columns if c.startswith(("st_", "en_", "in_", "ens_"))]
        base = [c for c in META_BASE if c != "judge_prob"]
        return [c for c in base + extra if c in df.columns]

    def _prep(self, df):
        X = df[self.cols].copy()
        for c in self.LOG:
            if c in X:
                X[c] = np.log(X[c].clip(lower=0) + 1e-3)
        return X.fillna(self.medians)

    def _logit_A(self, df):
        return self.A.decision_function(self.scaler.transform(self._prep(df)))

    @staticmethod
    def _jlogit(df):
        p = df["judge_prob"].fillna(0.5).clip(0.02, 0.98).values
        return np.log(p / (1 - p))

    def fit(self, oof: pd.DataFrame, calib: pd.DataFrame):
        from sklearn.metrics import roc_auc_score
        from sklearn.model_selection import GroupKFold, cross_val_predict
        self.cols = self.feature_cols(oof)
        self.medians = oof[self.cols].median().fillna(0.5)
        Xo = self._prep(oof)
        self.scaler.fit(Xo)
        y_o, y_c = 1 - oof["correct"].values, 1 - calib["correct"].values
        self.A.fit(self.scaler.transform(Xo), y_o)
        # honest (out-of-fold) stage-A scores on the pool, for threshold selection
        cv = cross_val_predict(LogisticRegression(max_iter=4000, class_weight="balanced"), self.scaler.transform(Xo),
                               y_o, cv=GroupKFold(5), groups=oof["doc_id"].values, method="decision_function")
        zc = self._logit_A(calib)
        has_j = calib["judge_prob"].notna().any()
        self.judge_auc = float(roc_auc_score(y_c, 1 - calib["judge_prob"].fillna(0.5))) if has_j and 0 < y_c.sum() < len(y_c) else float("nan")
        self.use_judge = bool(has_j and self.judge_auc >= self.min_judge_auc)
        if self.use_judge:
            self.B.fit(np.c_[zc, self._jlogit(calib)], y_c)
            scores, y = self.B.predict_proba(np.c_[zc, self._jlogit(calib)])[:, 1], y_c
        else:  # pooled: out-of-fold pool + calibration, ~5x more wrong visits to place the threshold
            sig = lambda z: 1 / (1 + np.exp(-z))
            scores, y = np.r_[sig(cv), sig(zc)], np.r_[y_o, y_c]
        self.threshold = self._pick_threshold(y, scores)
        return self

    def score(self, df: pd.DataFrame) -> np.ndarray:
        z = self._logit_A(df)
        if self.use_judge:
            return self.B.predict_proba(np.c_[z, self._jlogit(df)])[:, 1]
        return 1 / (1 + np.exp(-z))

    def _pick_threshold(self, y_wrong, p) -> float:
        best, best_key = 0.5, None
        for th in np.unique(np.round(np.linspace(0.02, 0.98, 193), 4)):
            flag = p >= th
            catch = flag[y_wrong == 1].mean() if (y_wrong == 1).any() else 0.0
            ff = flag[y_wrong == 0].mean() if (y_wrong == 0).any() else 0.0
            key = (0, ff) if catch >= self.target_catch else (1, -(catch - ff))
            if best_key is None or key < best_key:
                best, best_key = float(th), key
        return best

    def flag(self, df: pd.DataFrame) -> np.ndarray:
        return self.score(df) >= self.threshold


def catch_and_false_flag(correct: np.ndarray, flagged: np.ndarray) -> dict:
    wrong = correct == 0
    return {
        "error_catch_rate": float(flagged[wrong].mean()) if wrong.any() else float("nan"),
        "false_flag_rate": float(flagged[~wrong].mean()) if (~wrong).any() else float("nan"),
        "n_visits": int(len(correct)), "n_wrong": int(wrong.sum()), "n_flagged": int(flagged.sum()),
    }


def signal_ablation(df: pd.DataFrame, meta: MetaValidator) -> pd.DataFrame:
    """Catch / false-flag for each evidence source alone vs the combined validator."""
    c = df["correct"].values
    sig = {
        "rules only (any rule fails)": (df["n_rule_flags"] > 0).values,
        "cross-model agreement < 1": (df["agreement"].fillna(1) < 1).values,
        "judge only (P(valid) < 0.5)": (df["judge_prob"].fillna(1) < 0.5).values,
        "combined meta-validator": meta.flag(df),
    }
    rows = [{"signal": k, **catch_and_false_flag(c, v)} for k, v in sig.items()]
    return pd.DataFrame(rows)


# --------------------------------------------------------------- judge vs human
def simulate_human_verdicts(df: pd.DataFrame, noise: float = 0.04, seed: int = 0) -> np.ndarray:
    """SIMULATED reviewers: ground truth with `noise` label flips. Replace with real
    reviewer labels via load_human_reviews()."""
    rng = np.random.RandomState(seed)
    h = df["correct"].values.copy()
    flip = rng.rand(len(h)) < noise
    h[flip] = 1 - h[flip]
    return h


def load_human_reviews(path, df: pd.DataFrame) -> np.ndarray:
    """CSV columns: doc_id,start,end,human_valid (1/0). Visits without a review come back as NaN
    and are excluded from every human-based metric (you do not have to review all of them)."""
    hr = pd.read_csv(path)[["doc_id", "start", "end", "human_valid"]].dropna()
    m = df[["doc_id", "start", "end"]].merge(hr, on=["doc_id", "start", "end"], how="left")
    if m["human_valid"].notna().sum() == 0:
        raise ValueError(f"no visit in {path} matches the predicted visits (doc_id/start/end, 0-indexed inclusive)")
    return m["human_valid"].values.astype(float)


def judge_human_kappa(df: pd.DataFrame, human: np.ndarray) -> float:
    ok = df["judge_prob"].notna().values & ~np.isnan(human)
    verdict = (df["judge_prob"].values[ok] >= 0.5).astype(int)
    h = human[ok].astype(int)
    if len(set(h)) < 2 or len(set(verdict)) < 2:
        return float("nan")
    return float(cohen_kappa_score(h, verdict))


# ----------------------------------------------------------------- diagnostics
def tradeoff_table(correct: np.ndarray, score: np.ndarray) -> pd.DataFrame:
    """Operating curve of the validator on a labelled set: false-flag rate you pay for each
    catch rate, and the catch rate you get at each false-flag budget (+ ROC-AUC)."""
    from sklearn.metrics import roc_auc_score
    wrong = correct == 0
    rows = []
    for tc in (0.70, 0.75, 0.80, 0.85, 0.90):
        ths = np.unique(score)
        ok = [t for t in ths if (score[wrong] >= t).mean() >= tc]
        t = max(ok) if ok else ths.min()
        rows.append({"point": f"catch >= {tc:.2f}", "catch": (score[wrong] >= t).mean(), "false_flag": (score[~wrong] >= t).mean()})
    for fb in (0.05, 0.10, 0.15):
        ths = np.unique(score)
        ok = [t for t in ths if (score[~wrong] >= t).mean() <= fb]
        t = min(ok) if ok else ths.max() + 1
        rows.append({"point": f"false_flag <= {fb:.2f}", "catch": (score[wrong] >= t).mean(), "false_flag": (score[~wrong] >= t).mean()})
    df = pd.DataFrame(rows)
    df.attrs["auc"] = float(roc_auc_score(wrong, score)) if wrong.any() and (~wrong).any() else float("nan")
    return df


def judge_diagnostics(df: pd.DataFrame, human: np.ndarray, calib: pd.DataFrame | None = None) -> dict:
    """Why is kappa what it is?  Confusion matrix of judge vs human, judge AUC, and kappa both at
    the default 0.5 verdict cut and at a cut chosen on the calibration split."""
    from sklearn.metrics import roc_auc_score
    ok = df["judge_prob"].notna().values & ~np.isnan(human)
    pj, h = df["judge_prob"].values[ok], human[ok].astype(int)
    out = {"n": int(ok.sum()), "human_valid_rate": float(h.mean()),
           "judge_valid_rate@0.5": float((pj >= 0.5).mean())}
    v = (pj >= 0.5).astype(int)
    out["confusion@0.5 (rows=human 0/1, cols=judge 0/1)"] = [[int(((h == a) & (v == b)).sum()) for b in (0, 1)] for a in (0, 1)]
    out["kappa@0.5"] = float(cohen_kappa_score(h, v)) if len(set(h)) > 1 and len(set(v)) > 1 else float("nan")
    out["judge_auc_vs_human"] = float(roc_auc_score(h, pj)) if len(set(h)) > 1 else float("nan")
    if calib is not None and calib["judge_prob"].notna().any() and "correct" in calib:
        cj = calib["judge_prob"].dropna()
        cy = calib.loc[cj.index, "correct"].values
        best_t, best_k = 0.5, -1
        for t in np.linspace(0.05, 0.95, 91):
            vv = (cj.values >= t).astype(int)
            if len(set(vv)) > 1 and len(set(cy)) > 1:
                k = cohen_kappa_score(cy, vv)
                if k > best_k:
                    best_t, best_k = float(t), float(k)
        vt = (pj >= best_t).astype(int)
        out["calibrated_verdict_cut"] = best_t
        out["kappa@calibrated_cut"] = float(cohen_kappa_score(h, vt)) if len(set(vt)) > 1 and len(set(h)) > 1 else float("nan")
    return out
