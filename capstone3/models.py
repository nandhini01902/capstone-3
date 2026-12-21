"""Boundary models (Deliverable 3): rules baseline, XGBoost, fine-tuned cross-encoder, LLM.

Every model exposes   predict(docs) -> dict[doc_id] = np.ndarray of per-gap boundary
probabilities (hard 0/1 for models without calibrated scores)  and records wall-time,
LLM tokens and dollar cost so cost/latency can be reported per model.
"""
from __future__ import annotations

import json
import os
import re
import time
import json
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from .config import LLMConfig
from .features import Embedder, TEXT_ONLY, build_pair_table, feature_columns, parse_page


@dataclass
class Usage:
    seconds: float = 0.0
    n_docs: int = 0
    in_tokens: int = 0
    out_tokens: int = 0
    usd: float = 0.0
    call_latencies: list = field(default_factory=list)   # per API call, seconds (LLM only)

    def per_doc(self) -> dict:
        n = max(self.n_docs, 1)
        out = {"latency_s_per_doc": self.seconds / n, "usd_per_doc": self.usd / n,
               "in_tokens_per_doc": self.in_tokens / n, "out_tokens_per_doc": self.out_tokens / n}
        if self.call_latencies:  # wall time / doc is shrunk by concurrency, so also report real call latency
            out["call_latency_p50_s"] = float(np.percentile(self.call_latencies, 50))
            out["call_latency_p95_s"] = float(np.percentile(self.call_latencies, 95))
        return out


def tune_threshold(y_true: np.ndarray, p: np.ndarray) -> float:
    best, best_f = 0.5, -1.0
    for th in np.linspace(0.05, 0.95, 91):
        f = f1_score(y_true, p >= th, zero_division=0)
        if f > best_f:
            best, best_f = float(th), f
    return best


def probs_to_gaps(probs: dict, threshold: float) -> dict:
    return {k: (v >= threshold).astype(int) for k, v in probs.items()}


def _split_by_doc(df: pd.DataFrame, probs: np.ndarray) -> dict:
    out = {}
    for did, idx in df.groupby("doc_id").indices.items():
        order = np.argsort(df["gap"].values[idx])
        out[did] = probs[idx][order]
    return out


# ----------------------------------------------------------------- rules baseline
class RulesBaseline:
    name = "rules"
    threshold = 0.5

    def __init__(self, embedder: Embedder):
        self.embedder, self.usage = embedder, Usage()

    def predict(self, docs):
        t0 = time.time()
        df = build_pair_table(docs, self.embedder, with_labels=False)
        s = ((df["marker_reset"] == 1) | (df["date_changed"] == 1) | (df["provider_changed"] == 1) |
             ((df["marker_missing"] == 1) & (df["next_has_title"] == 1))).astype(float).values
        out = _split_by_doc(df, s)
        self.usage.seconds += time.time() - t0
        self.usage.n_docs += len(docs)
        return out


# --------------------------------------------------------------------- XGBoost
class XGBBoundary:
    def __init__(self, embedder: Embedder, name="xgboost", columns: list[str] | None = None, seed=0, **params):
        from xgboost import XGBClassifier
        self.name, self.embedder, self.usage, self.columns = name, embedder, Usage(), columns
        base = dict(n_estimators=600, max_depth=5, learning_rate=0.05, subsample=0.8,
                    colsample_bytree=0.8, min_child_weight=2, eval_metric="logloss",
                    early_stopping_rounds=40, random_state=seed, n_jobs=4)
        base.update(params)
        self.clf = XGBClassifier(**base)
        self.threshold = 0.5

    def fit(self, train_df: pd.DataFrame, val_df: pd.DataFrame):
        cols = self.columns or feature_columns(train_df)
        self.columns = [c for c in cols if c in train_df.columns]
        pos = max(train_df["label"].sum(), 1)
        self.clf.set_params(scale_pos_weight=(len(train_df) - pos) / pos * 0.5)
        self.clf.fit(train_df[self.columns], train_df["label"],
                     eval_set=[(val_df[self.columns], val_df["label"])], verbose=False)
        pv = self.clf.predict_proba(val_df[self.columns])[:, 1]
        self.threshold = tune_threshold(val_df["label"].values, pv)
        return self

    def predict_table(self, df: pd.DataFrame) -> np.ndarray:
        return self.clf.predict_proba(df[self.columns])[:, 1]

    def predict(self, docs):
        t0 = time.time()
        df = build_pair_table(docs, self.embedder, with_labels=False)
        out = _split_by_doc(df, self.predict_table(df))
        self.usage.seconds += time.time() - t0
        self.usage.n_docs += len(docs)
        return out

    def feature_importance(self) -> pd.Series:
        return pd.Series(self.clf.feature_importances_, index=self.columns).sort_values(ascending=False)


class XGBEnsemble:
    """Bagged XGBoost members (bootstrap rows, different seeds). Used ONLY as an uncertainty
    signal for the validator: members disagreeing about a gap means the primary model is
    guessing there. Not used as the primary predictor."""
    name = "xgb_ensemble"

    def __init__(self, embedder: Embedder, k: int = 7, seed: int = 100):
        self.embedder, self.k, self.seed, self.members = embedder, k, seed, []

    def fit(self, train_df: pd.DataFrame, val_df: pd.DataFrame):
        rng = np.random.RandomState(self.seed)
        docs = train_df["doc_id"].unique()
        for i in range(self.k):
            boot = rng.choice(docs, len(docs), replace=True)  # bootstrap by DOCUMENT
            sub = pd.concat([train_df[train_df["doc_id"] == d] for d in boot])
            m = XGBBoundary(self.embedder, name=f"xgb_bag{i}", seed=self.seed + i,
                            n_estimators=250, max_depth=4, subsample=0.7, colsample_bytree=0.7)
            self.members.append(m.fit(sub, val_df))
        return self

    def predict_table(self, df: pd.DataFrame):
        P = np.vstack([m.predict_table(df) for m in self.members])
        D = np.vstack([(m.predict_table(df) >= m.threshold) for m in self.members]).astype(float)
        return P, D

    def predict(self, docs):
        df = build_pair_table(docs, self.embedder, with_labels=False)
        P, D = self.predict_table(df)
        # returns {doc: (probs [k, gaps], hard votes [k, gaps])}
        out = {}
        for did, idx in df.groupby("doc_id").indices.items():
            order = np.argsort(df["gap"].values[idx]); ii = idx[order]
            out[did] = (P[:, ii], D[:, ii])
        return out


def make_text_only_model(embedder: Embedder, seed=1) -> XGBBoundary:
    """Diverse second opinion: sees only semantic / layout-similarity features, no
    date/provider/marker rules. Used for cross-model agreement in the validator."""
    return XGBBoundary(embedder, name="text_only", columns=TEXT_ONLY, seed=seed,
                       n_estimators=300, max_depth=3)


# ----------------------------------------------------------------- cross-encoder
class CrossEncoderBoundary:
    """Fine-tunes a transformer on (tail of page i, head of page i+1) -> boundary?

    Written against plain torch + transformers (not sentence-transformers' fit API)
    so it is stable across library versions. Needs: pip install torch transformers
    and internet access to download the base model once.
    """
    name = "cross_encoder"

    def __init__(self, base_model: str, epochs=2, batch_size=16, max_len=384, lr=3e-5, seed=0):
        self.base_model, self.epochs, self.bs, self.max_len, self.lr, self.seed = base_model, epochs, batch_size, max_len, lr, seed
        self.usage, self.threshold = Usage(), 0.5

    @staticmethod
    def _pair_texts(docs):
        pairs, keys = [], []
        for d in docs:
            raw = d["pages"]
            for g in range(len(raw) - 1):
                # keep the header of the next page: it is the strongest boundary cue
                pairs.append((raw[g][-500:], raw[g + 1][:700]))
                keys.append((d["doc_id"], g))
        return pairs, keys

    def _encode(self, pairs):
        return self.tok([a for a, _ in pairs], [b for _, b in pairs], truncation=True,
                        max_length=self.max_len, padding=True, return_tensors="pt")

    def fit(self, train_docs, val_docs):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        torch.manual_seed(self.seed)
        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else ("mps" if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available() else "cpu")
        self.tok = AutoTokenizer.from_pretrained(self.base_model)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            self.base_model, num_labels=2, ignore_mismatched_sizes=True).to(self.device)
        pairs, keys = self._pair_texts(train_docs)
        lab = {(d["doc_id"], g): int(d["visit_ids"][g] != d["visit_ids"][g + 1])
               for d in train_docs for g in range(len(d["pages"]) - 1)}
        y = np.array([lab[k] for k in keys])
        w = torch.tensor([1.0, float(min((len(y) - y.sum()) / max(y.sum(), 1), 5.0))], dtype=torch.float32, device=self.device)
        opt = torch.optim.AdamW(self.model.parameters(), lr=self.lr, weight_decay=0.01)
        n_steps = self.epochs * int(np.ceil(len(pairs) / self.bs))
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=self.lr, total_steps=n_steps, pct_start=0.1)
        rng = np.random.RandomState(self.seed)
        self.model.train()
        for ep in range(self.epochs):
            order = rng.permutation(len(pairs))
            for s in range(0, len(order), self.bs):
                idx = order[s:s + self.bs]
                enc = {k: v.to(self.device) for k, v in self._encode([pairs[i] for i in idx]).items()}
                logits = self.model(**enc).logits
                loss = torch.nn.functional.cross_entropy(logits, torch.tensor(y[idx], device=self.device), weight=w)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                opt.step(); sched.step(); opt.zero_grad()
            print(f"[cross-encoder] epoch {ep + 1}/{self.epochs} last loss {loss.item():.4f}")
        pv = self._score(val_docs)
        yv = np.concatenate([np.array([int(d["visit_ids"][g] != d["visit_ids"][g + 1]) for g in range(len(d["pages"]) - 1)]) for d in val_docs])
        pvf = np.concatenate([pv[d["doc_id"]] for d in val_docs])
        self.threshold = tune_threshold(yv, pvf)
        return self

    def _score(self, docs):
        torch = self.torch
        self.model.eval()
        pairs, keys = self._pair_texts(docs)
        probs = []
        with torch.no_grad():
            for s in range(0, len(pairs), 64):
                enc = {k: v.to(self.device) for k, v in self._encode(pairs[s:s + 64]).items()}
                probs.append(torch.softmax(self.model(**enc).logits, -1)[:, 1].cpu().numpy())
        probs = np.concatenate(probs) if probs else np.zeros(0)
        out = {d["doc_id"]: np.zeros(len(d["pages"]) - 1) for d in docs}
        for (did, g), p in zip(keys, probs):
            out[did][g] = p
        return out

    def predict(self, docs):
        t0 = time.time()
        out = self._score(docs)
        self.usage.seconds += time.time() - t0
        self.usage.n_docs += len(docs)
        return out


# --------------------------------------------------------------------- LLM baseline
SEG_SYSTEM = ("You segment scanned medical record files. A file holds several clinical visits "
              "(encounters / reports) back to back. Identify the page on which each NEW visit starts. "
              "Cues: change of date of service, provider, facility, document title, a page counter "
              "resetting to page 1, a new header block. Page 1 always starts a visit. "
              "Respond with JSON only.")


def _page_snippet(text: str, cfg: LLMConfig) -> str:
    t = text.strip()
    if len(t) <= cfg.chars_per_page_head + cfg.chars_per_page_tail:
        return t
    return t[:cfg.chars_per_page_head] + "\n[...]\n" + t[-cfg.chars_per_page_tail:]


class AnthropicClient:
    def __init__(self, cfg: LLMConfig):
        import anthropic
        self.cfg, self.client = cfg, anthropic.Anthropic()

    def complete(self, system: str, user: str, max_tokens: int = 400, retries: int = 5):
        """One call with exponential backoff on rate limits / transient 5xx. Raises after the last try."""
        import anthropic
        for attempt in range(retries):
            try:
                r = self.client.messages.create(model=self.cfg.model, max_tokens=max_tokens, system=system,
                                                temperature=0.0, messages=[{"role": "user", "content": user}])
                text = "".join(b.text for b in r.content if getattr(b, "type", "") == "text")
                return text, r.usage.input_tokens, r.usage.output_tokens
            except (anthropic.RateLimitError, anthropic.APIConnectionError, anthropic.InternalServerError):
                if attempt == retries - 1:
                    raise
                time.sleep(min(2 ** attempt, 30))


def parse_json(text: str):
    m = re.search(r"\{.*\}", text, re.S)
    return json.loads(m.group(0)) if m else None


class LLMBoundary:
    """Zero-shot baseline: one call per document returning the visit start pages."""

    def __init__(self, client, cfg: LLMConfig, name="llm"):
        self.client, self.cfg, self.name = client, cfg, name
        self.usage, self.threshold = Usage(), 0.5

    def _one(self, d):
        pages = "\n\n".join(f"=== PAGE {i + 1} ===\n{_page_snippet(t, self.cfg)}" for i, t in enumerate(d["pages"]))
        user = (f"The file has {len(d['pages'])} pages.\n\n{pages}\n\n"
                'Return JSON: {"visit_start_pages": [1, ...]} (1-indexed, ascending).')
        t0 = time.time()
        try:
            text, tin, tout = self.client.complete(SEG_SYSTEM, user, max_tokens=300)
            starts = set(parse_json(text)["visit_start_pages"])
        except Exception as e:  # noqa: BLE001  - a failed call counts as "no boundaries" and is logged
            print(f"[llm] doc {d['doc_id']} failed: {type(e).__name__}: {e}")
            text, tin, tout, starts = "", 0, 0, set()
        n = len(d["pages"])
        probs = np.array([1.0 if (g + 2) in starts else 0.0 for g in range(n - 1)])
        return d["doc_id"], probs, tin, tout, time.time() - t0

    def predict(self, docs):
        out = {}
        wall0 = time.time()
        with ThreadPoolExecutor(self.cfg.max_workers) as ex:
            for did, probs, tin, tout, dt in ex.map(self._one, docs):
                out[did] = probs
                self.usage.call_latencies.append(dt)
                self.usage.in_tokens += tin
                self.usage.out_tokens += tout
                self.usage.usd += tin / 1e6 * self.cfg.price_in_per_m + tout / 1e6 * self.cfg.price_out_per_m
        # latency = mean single-call latency would need per-call timing; report wall/doc under concurrency
        self.usage.seconds += time.time() - wall0
        self.usage.n_docs += len(docs)
        return out


class OllamaClient:
    """Free, local OpenAI-style replacement for the paid API baseline."""

    def __init__(self, model: str = "llama3.2:1b", base_url: str = "http://127.0.0.1:11434"):
        self.model = model
        self.base_url = base_url.rstrip("/")

    def complete(self, system: str, user: str, max_tokens: int = 400, retries: int = 3):
        payload = json.dumps({
            "model": self.model,
            "stream": False,
            "format": "json",
            "options": {"temperature": 0.0, "num_predict": max_tokens},
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        }).encode("utf-8")
        last_error = None
        for attempt in range(retries):
            try:
                req = urllib.request.Request(
                    f"{self.base_url}/api/chat",
                    data=payload,
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=180) as response:
                    r = json.loads(response.read().decode("utf-8"))
                text = r.get("message", {}).get("content", "")
                tin = int(r.get("prompt_eval_count", 0))
                tout = int(r.get("eval_count", 0))
                return text, tin, tout
            except Exception as e:  # noqa: BLE001
                last_error = e
                if attempt < retries - 1:
                    time.sleep(2 ** attempt)
        raise RuntimeError(f"Ollama request failed after {retries} attempts: {last_error}")


class MockLLMClient:
    """OFFLINE STAND-IN so the pipeline runs without an API key. It does NOT call a
    model: it applies a crude keyword/regex heuristic to the prompt. Its scores are
    not a real LLM result and must not be reported as one."""

    def complete(self, system: str, user: str, max_tokens: int = 400):
        pages = re.split(r"=== PAGE (\d+) ===", user)
        starts, prev_key = [], None
        for i in range(1, len(pages) - 1, 2):
            n, body = int(pages[i]), pages[i + 1]
            pi = parse_page(body)
            key = (pi.date, pi.provider)
            if n == 1 or (pi.has_full_header and key != prev_key) or (pi.marker and pi.marker[0] == 1) or pi.title:
                starts.append(n)
            if pi.has_full_header:
                prev_key = key
        return json.dumps({"visit_start_pages": starts}), len(user) // 4, 30


def estimate_llm_cost(docs, cfg: LLMConfig, avg_visits: float = 5.0) -> dict:
    """Rough token/cost preview BEFORE spending money (≈4 chars/token). Baseline = 1 call per
    document; judge = 1 call per predicted visit (3-4 page snippets each)."""
    base_in = sum(len(SEG_SYSTEM) + sum(len(_page_snippet(t, cfg)) + 20 for t in d["pages"]) for d in docs) / 4
    base_out = 30 * len(docs)
    n_vis = avg_visits * len(docs)
    j_in = n_vis * (700 + 4 * (cfg.chars_per_page_head + cfg.chars_per_page_tail)) / 4
    j_out = n_vis * 40
    usd = lambda i, o: i / 1e6 * cfg.price_in_per_m + o / 1e6 * cfg.price_out_per_m  # noqa: E731
    return {"baseline_calls": len(docs), "baseline_in_tokens": int(base_in), "baseline_usd": usd(base_in, base_out),
            "judge_calls": int(n_vis), "judge_in_tokens": int(j_in), "judge_usd": usd(j_in, j_out),
            "note": "USD is 0 until CAPSTONE_PRICE_IN/OUT are set"}
