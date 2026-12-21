import json

import numpy as np

from capstone3 import synth
from capstone3.config import LLMConfig
from capstone3.features import Embedder, build_pair_table, parse_page
from capstone3.models import LLMBoundary, parse_json
from capstone3.monitoring import f1_from_counts, stratified_sample
from capstone3.run_all import main
from capstone3.validation import LLMJudge, rule_checks


def test_synth_labels_consistent():
    docs = synth.make_dataset(20, seed=1, difficulty="hard")
    for d in docs:
        v = d["visit_ids"]
        assert len(v) == len(d["pages"]) and v[0] == 0
        assert all(b - a in (0, 1) for a, b in zip(v, v[1:]))


def test_parse_page_fields():
    t = ("Lakeview Clinic\nPROGRESS NOTE\nPatient: Ann Lee   MRN: 1234567   DOB: 01/02/1980\n"
         "Date of Service: 03/04/2023\nProvider: Dr. A. Thompson\n-----\nbody text\nPage 1 of 3")
    p = parse_page(t)
    assert p.date == (2023, 3, 4) and p.marker == (1, 3) and p.title == "PROGRESS NOTE" and p.has_full_header


def test_pair_table_shape():
    docs = synth.make_dataset(30, seed=2)
    emb = Embedder("tfidf").fit([parse_page(t).body for d in docs for t in d["pages"]])
    df = build_pair_table(docs, emb)
    assert len(df) == sum(len(d["pages"]) - 1 for d in docs)
    assert set(df["label"].unique()) <= {0, 1}


def test_rule_checks_flag_mixed_visit():
    a = synth.make_dataset(1, seed=3)[0]["pages"]
    b = synth.make_dataset(1, seed=99)[0]["pages"]
    assert rule_checks(a[:1] + b[:1])["r_mrn"] == 1


class FakeClient:
    def complete(self, system, user, max_tokens=300):
        if "visit_start_pages" in user:
            return 'Sure: {"visit_start_pages": [1, 3]}', 100, 10
        return '{"valid": true, "confidence": 0.9, "issue": ""}', 80, 8


def test_llm_paths_with_fake_client():
    docs = synth.make_dataset(3, seed=4)
    cfg = LLMConfig(price_in_per_m=1.0, price_out_per_m=2.0)
    m = LLMBoundary(FakeClient(), cfg)
    out = m.predict(docs)
    assert out[docs[0]["doc_id"]][1] == 1.0 and m.usage.usd > 0
    j = LLMJudge(FakeClient(), cfg)
    assert abs(j.judge(docs[0]["pages"], 0, 0) - 0.9) < 1e-9
    assert parse_json('x {"a": 1} y') == {"a": 1}


def test_monitoring_weights_unbiased_total():
    import pandas as pd
    rng = np.random.RandomState(0)
    wk = pd.DataFrame({"doc_id": range(200), "tp": 4, "fp": 0, "fn": 1, "risky": rng.rand(200) < 0.3})
    s = stratified_sample(wk, 40, rng)
    assert abs(s["weight"].sum() - 200) < 1e-6
    assert f1_from_counts(4, 0, 1) == 8 / 9


def test_end_to_end_small(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    main(["--n-docs", "150", "--weeks", "2", "--docs-per-week", "60", "--sample-size", "20",
          "--embedder", "tfidf", "--out", str(tmp_path / "res")])
    assert json.loads((tmp_path / "res" / "metrics.json").read_text())["boundary_models"]["xgboost"]
    assert (tmp_path / "res" / "report.md").exists()


def test_human_review_loader_partial(tmp_path):
    import pandas as pd
    from capstone3.validation import judge_human_kappa, load_human_reviews
    df = pd.DataFrame({"doc_id": [1, 1, 2], "start": [0, 3, 0], "end": [2, 5, 1], "judge_prob": [0.9, 0.2, 0.8]})
    pd.DataFrame({"doc_id": [1, 1], "start": [0, 3], "end": [2, 5], "human_valid": [1, 0]}).to_csv(tmp_path / "h.csv", index=False)
    h = load_human_reviews(tmp_path / "h.csv", df)
    assert np.isnan(h[2]) and h[0] == 1 and h[1] == 0
    assert judge_human_kappa(df, h) == 1.0


def test_ollama_client_configuration():
    from capstone3.models import OllamaClient
    client = OllamaClient(model="llama3.2:1b")
    assert client.model == "llama3.2:1b"
    assert client.base_url == "http://127.0.0.1:11434"


def test_cost_estimate():
    from capstone3.models import estimate_llm_cost
    docs = synth.make_dataset(3, seed=5)
    r = estimate_llm_cost(docs, LLMConfig(price_in_per_m=1.0, price_out_per_m=1.0))
    assert r["baseline_calls"] == 3 and r["baseline_usd"] > 0


def test_meta_validator_drops_uninformative_judge():
    import pandas as pd
    from capstone3.validation import MetaValidator
    rng = np.random.RandomState(0)
    def mk(n):
        x = rng.rand(n)
        return pd.DataFrame({"doc_id": rng.randint(0, 50, n), "correct": (x > 0.3).astype(int), "min_margin": 1 - x,
                             "n_pages": 2, "agreement": 1.0, "n_rule_flags": 0, "min_edge_prob": 0.9,
                             "max_internal_prob": 0.1, "n_uncertain": 0, "judge_prob": rng.rand(n)})
    m = MetaValidator().fit(mk(800), mk(300))
    assert not m.use_judge  # random judge must not be allowed into the validator
