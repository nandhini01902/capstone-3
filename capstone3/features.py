"""Page parsing + pairwise features for consecutive pages (Deliverable 2 inputs).

Features are extracted from RAW page text with regexes (no metadata is assumed),
so they work on OCR output. Missing fields become NaN; XGBoost handles NaN natively.
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass

import numpy as np
import pandas as pd

DATE_RE = re.compile(r"(?:Date of Service|Continued)?:?\s*(\d{1,2})[/-](\d{1,2})[/-](\d{4})")
CONT_RE = re.compile(r"Continued\s+(\d{1,2})[/-](\d{1,2})[/-](\d{4})", re.I)
DOS_RE = re.compile(r"Date of Service:\s*(\d{1,2})[/-](\d{1,2})[/-](\d{4})", re.I)
PROV_RE = re.compile(r"Provider:\s*(.+)", re.I)
MRN_RE = re.compile(r"MRN:?\s*([A-Za-z0-9]{5,10})")
PATIENT_RE = re.compile(r"Patient:\s*([A-Za-z\.\-' ]+?)(?:\s{2,}|\s+MRN|\s+Continued|\s*$|\|)", re.I)
MARK_RES = [re.compile(r"Page\s*(\d+)\s*of\s*(\d+)", re.I),
            re.compile(r"Pg\s*(\d+)\s*of\s*(\d+)", re.I),
            re.compile(r"^\s*(\d{1,3})\s*/\s*(\d{1,3})\s*$", re.M)]
TITLES = ["PROGRESS NOTE", "DISCHARGE SUMMARY", "RADIOLOGY REPORT", "LABORATORY RESULTS",
          "OPERATIVE REPORT", "EMERGENCY DEPARTMENT NOTE", "CONSULTATION NOTE"]
HEADER_KEYS = ("patient", "mrn", "date of service", "provider", "page", "pg ", "continued")


@dataclass
class PageInfo:
    date: tuple | None          # date of service from a full header, else the date on a "Continued" running header
    provider: str | None
    mrn: str | None
    facility: str | None
    title: str | None
    marker: tuple | None      # (x, N)
    header_tokens: frozenset
    has_full_header: bool
    body: str


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().lower())


def _normalize_provider(s: str) -> str:
    s = _norm(s)
    s = re.sub(r"\b(?:dr|doctor|md|m\.?d\.?)\.?\s*", "", s)
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s or None


def parse_page(text: str) -> PageInfo:
    lines = [l for l in text.split("\n") if l.strip()]
    head = "\n".join(lines[:7])
    m = DOS_RE.search(head)
    date = (int(m.group(3)), int(m.group(1)), int(m.group(2))) if m else None
    full_date = date is not None
    if date is None:  # continuation pages sometimes carry "Continued mm/dd/yyyy"
        mc = CONT_RE.search(head)
        date = (int(mc.group(3)), int(mc.group(1)), int(mc.group(2))) if mc else None
    m = PROV_RE.search(head)
    provider = _normalize_provider(m.group(1)) if m else None
    m = MRN_RE.search(head)
    mrn = m.group(1) if m else None
    facility = None
    if lines:
        first = lines[0].split("|")[0].strip()
        if not any(k in first.lower() for k in ("patient", "provider")) and not first.upper() in TITLES:
            facility = _norm(first)
    title = next((t for t in TITLES if re.search(re.escape(t), head, re.I)), None)
    marker = None
    tail = "\n".join(lines[-3:])
    for rx in MARK_RES:
        mm = rx.search(tail)
        if mm:
            marker = (int(mm.group(1)), int(mm.group(2)))
            break
    header_lines = lines[:5]
    toks = frozenset(re.findall(r"[a-z]{3,}", " ".join(header_lines).lower()))
    body_lines = [l for l in lines if not any(k in l.lower() for k in HEADER_KEYS) and l.strip() != "-----"]
    return PageInfo(date, provider, mrn, facility, title, marker, toks,
                    bool(full_date and provider), "\n".join(body_lines))


# ------------------------------------------------------------------ embedders
class Embedder:
    """Sentence-Transformers when available, otherwise TF-IDF + SVD (offline fallback)."""

    def __init__(self, kind: str = "auto", sbert_model: str = "sentence-transformers/all-MiniLM-L6-v2",
                 dim: int = 64):
        self.kind, self.sbert_model, self.dim = kind, sbert_model, dim
        self.model = None
        self.vec = None
        self.svd = None
        self._cache: dict[str, np.ndarray] = {}
        if kind in ("auto", "sbert"):
            try:
                from sentence_transformers import SentenceTransformer
                self.model = SentenceTransformer(sbert_model)
                self.kind = "sbert"
            except Exception as e:  # noqa: BLE001
                if kind == "sbert":
                    raise
                print(f"[embedder] sentence-transformers unavailable ({type(e).__name__}); using TF-IDF+SVD")
                self.kind = "tfidf"

    def fit(self, texts: list[str]) -> "Embedder":
        if self.kind == "tfidf":
            from sklearn.decomposition import TruncatedSVD
            from sklearn.feature_extraction.text import TfidfVectorizer
            self.vec = TfidfVectorizer(max_features=5000, ngram_range=(1, 2), sublinear_tf=True, min_df=2)
            X = self.vec.fit_transform(texts)
            self.svd = TruncatedSVD(n_components=min(self.dim, X.shape[1] - 1), random_state=0).fit(X)
        return self

    def encode(self, texts: list[str]) -> np.ndarray:
        keys = [hashlib.md5(t.encode()).hexdigest() for t in texts]
        todo = [(i, t) for i, (k, t) in enumerate(zip(keys, texts)) if k not in self._cache]
        if todo:
            batch = [t for _, t in todo]
            if self.kind == "sbert":
                E = self.model.encode(batch, batch_size=64, normalize_embeddings=True, show_progress_bar=False)
            else:
                E = self.svd.transform(self.vec.transform(batch))
                E = E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-9)
            for (i, _), e in zip(todo, E):
                self._cache[keys[i]] = e
        return np.vstack([self._cache[k] for k in keys])


def _cos(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))


def _jacc(a: frozenset, b: frozenset) -> float:
    return len(a & b) / len(a | b) if (a | b) else np.nan


def _days(d: tuple | None) -> float:
    return d[0] * 372 + d[1] * 31 + d[2] if d else np.nan


# --------------------------------------------------------------------- features
PAIR_BASE = [
    "date_changed", "date_missing", "days_gap", "provider_changed", "provider_missing",
    "facility_changed", "mrn_changed", "title_changed", "next_has_title", "next_has_full_header",
    "marker_reset", "marker_seq_ok", "prev_marker_last", "next_marker_first", "marker_missing",
    "marker_n_changed", "header_jaccard", "emb_cos", "body_len_ratio",
]
CONTEXT_COLS = ["marker_reset", "date_changed", "provider_changed", "emb_cos", "next_has_full_header"]
TEXT_ONLY = ["emb_cos", "header_jaccard", "emb_cos_prev", "emb_cos_next", "emb_dip", "next_has_title",
             "body_len_ratio"]


def pair_features(a: PageInfo, b: PageInfo, ea: np.ndarray, eb: np.ndarray) -> dict:
    nan = np.nan
    f = {}
    f["date_missing"] = int(a.date is None or b.date is None)
    f["date_changed"] = nan if f["date_missing"] else int(a.date != b.date)
    f["days_gap"] = nan if f["date_missing"] else abs(_days(b.date) - _days(a.date))
    f["provider_missing"] = int(a.provider is None or b.provider is None)
    f["provider_changed"] = nan if f["provider_missing"] else int(a.provider != b.provider)
    f["facility_changed"] = nan if (a.facility is None or b.facility is None) else int(a.facility != b.facility)
    f["mrn_changed"] = nan if (a.mrn is None or b.mrn is None) else int(a.mrn != b.mrn)
    f["title_changed"] = nan if (a.title is None or b.title is None) else int(a.title != b.title)
    f["next_has_title"] = int(b.title is not None)
    f["next_has_full_header"] = int(b.has_full_header)
    f["marker_missing"] = int(a.marker is None or b.marker is None)
    if b.marker is not None:
        f["next_marker_first"] = int(b.marker[0] == 1)
    else:
        f["next_marker_first"] = nan
    if a.marker is not None:
        f["prev_marker_last"] = int(a.marker[0] == a.marker[1])
    else:
        f["prev_marker_last"] = nan
    if a.marker is not None and b.marker is not None:
        f["marker_reset"] = int(b.marker[0] <= a.marker[0] and b.marker[0] == 1)
        f["marker_seq_ok"] = int(b.marker[0] == a.marker[0] + 1 and b.marker[1] == a.marker[1])
        f["marker_n_changed"] = int(b.marker[1] != a.marker[1])
    else:
        f["marker_reset"] = f["marker_seq_ok"] = f["marker_n_changed"] = nan
    f["header_jaccard"] = _jacc(a.header_tokens, b.header_tokens)
    f["emb_cos"] = _cos(ea, eb)
    la, lb = max(len(a.body), 1), max(len(b.body), 1)
    f["body_len_ratio"] = min(la, lb) / max(la, lb)
    return f


def build_pair_table(docs: list[dict], embedder: Embedder, with_labels: bool = True) -> pd.DataFrame:
    """One row per gap (consecutive page pair) with base + context features."""
    rows = []
    for d in docs:
        infos = [parse_page(t) for t in d["pages"]]
        E = embedder.encode([i.body[:1500] or "empty" for i in infos])
        n = len(infos)
        for g in range(n - 1):
            f = pair_features(infos[g], infos[g + 1], E[g], E[g + 1])
            f["doc_id"], f["gap"], f["n_pages"], f["rel_pos"] = d["doc_id"], g, n, g / max(n - 2, 1)
            if with_labels and "visit_ids" in d:
                f["label"] = int(d["visit_ids"][g] != d["visit_ids"][g + 1])
            rows.append(f)
    df = pd.DataFrame(rows)
    # context: neighbouring gaps' features (shift within document)
    for c in CONTEXT_COLS:
        df[f"{c}_prev"] = df.groupby("doc_id")[c].shift(1)
        df[f"{c}_next"] = df.groupby("doc_id")[c].shift(-1)
    df["emb_dip"] = df["emb_cos"] - 0.5 * (df["emb_cos_prev"].fillna(df["emb_cos"]) + df["emb_cos_next"].fillna(df["emb_cos"]))
    return df


def feature_columns(df: pd.DataFrame) -> list[str]:
    drop = {"doc_id", "gap", "label"}
    return [c for c in df.columns if c not in drop]
