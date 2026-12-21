"""End-to-end pipeline:  python -m capstone3.run_all --help"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import pickle

import numpy as np
import pandas as pd

from . import synth
from .config import BOUNDARY_TARGETS, VALIDATION_TARGETS, Config, meets
from .features import Embedder, TEXT_ONLY, build_pair_table, parse_page
from .metrics import evaluate_segmentation, gaps_to_labels
from .models import (AnthropicClient, OllamaClient, estimate_llm_cost, CrossEncoderBoundary, LLMBoundary, MockLLMClient, RulesBaseline,
                     XGBBoundary, XGBEnsemble, make_text_only_model, probs_to_gaps)
from .monitoring import doc_counts, plot_monitoring, run_monitoring
from .validation import (HeuristicJudge, LLMJudge, MetaValidator, build_visit_table, catch_and_false_flag,
                         judge_diagnostics, judge_human_kappa, load_human_reviews, signal_ablation,
                         simulate_human_verdicts, tradeoff_table)


def split_docs(docs, fracs, seed):
    rng = np.random.RandomState(seed)
    idx = rng.permutation(len(docs))
    cuts = np.cumsum([int(f * len(docs)) for f in fracs[:-1]])
    parts = np.split(idx, cuts)
    return [[docs[i] for i in p] for p in parts]


def to_labels(probs: dict, th: float, docs) -> list:
    g = probs_to_gaps(probs, th)
    return [gaps_to_labels(g[d["doc_id"]]) for d in docs]


def fmt_table(rows: list[dict], cols: list[str]) -> str:
    head = "| " + " | ".join(cols) + " |\n|" + "|".join("---" for _ in cols) + "|\n"
    body = ""
    for r in rows:
        body += "| " + " | ".join(f"{r[c]:.3f}" if isinstance(r[c], float) else str(r[c]) for c in cols) + " |\n"
    return head + body


def oof_visit_table(train_val_docs, emb, n_folds=3, seed=0):
    """Cross-fitted visit table for the validator: for each fold, retrain the primary model (and
    the diversity models) on the other folds and score the held-out fold. Every visit in the
    pool is therefore scored by models that never saw its document, which gives the validator
    ~5x more labelled right/wrong visits than the calibration split alone. No judge column."""
    rng = np.random.RandomState(seed)
    order = rng.permutation(len(train_val_docs))
    folds = np.array_split(order, n_folds)
    tables = []
    for k, idx in enumerate(folds):
        hold = [train_val_docs[i] for i in idx]
        fit_docs = [train_val_docs[i] for j, f in enumerate(folds) if j != k for i in f]
        cut = max(len(fit_docs) // 8, 1)
        f_tr, f_va = fit_docs[cut:], fit_docs[:cut]
        tr, va = build_pair_table(f_tr, emb), build_pair_table(f_va, emb)
        px = XGBBoundary(emb, n_estimators=220, max_depth=4).fit(tr, va)
        pt = XGBBoundary(emb, name="text_only", columns=TEXT_ONLY, seed=1,
                         n_estimators=160, max_depth=3).fit(tr, va)
        pe = XGBEnsemble(emb, k=3).fit(tr, va)
        rl = RulesBaseline(emb)
        P = {"xgboost": px.predict(hold)}
        oth = {"rules": (rl.predict(hold), 0.5), "text_only(xgb)": (pt.predict(hold), pt.threshold)}
        tables.append(build_visit_table(hold, P["xgboost"], px.threshold, oth, None,
                                        pair_df=build_pair_table(hold, emb, False), ens=pe.predict(hold)))
        print(f"[oof] fold {k + 1}/{n_folds} done")
    return pd.concat(tables, ignore_index=True)


def write_review_sheet(vt: pd.DataFrame, docs, path, n_unflagged: int = 100, seed: int = 0) -> None:
    """CSV for human reviewers: every flagged visit + a random sample of unflagged ones.
    Fill the blank `human_valid` column (1 = the page range is exactly one complete visit, 0 = not)
    and pass the file back with --human-csv. Page indices are 0-based, inclusive."""
    by_id = {d["doc_id"]: d["pages"] for d in docs}
    flagged = vt[vt["flagged"]]
    rest = vt[~vt["flagged"]]
    sheet = pd.concat([flagged, rest.sample(min(n_unflagged, len(rest)), random_state=seed)]).sort_values(["doc_id", "start"])
    sheet = sheet[["doc_id", "start", "end", "flagged", "p_wrong", "judge_prob"]].copy()
    sheet["first_page_preview"] = [by_id[r.doc_id][r.start][:300].replace("\n", " / ") for r in sheet.itertuples()]
    sheet["next_page_preview"] = [(by_id[r.doc_id][r.end + 1][:300].replace("\n", " / ") if r.end + 1 < len(by_id[r.doc_id]) else "") for r in sheet.itertuples()]
    sheet["human_valid"] = ""
    sheet.to_csv(path, index=False)


def cap_docs(docs, probs, th, max_visits):
    out, n = [], 0
    for d in docs:
        k = int((probs[d["doc_id"]] >= th).sum()) + 1
        if n + k > max_visits:
            break
        out.append(d); n += k
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n-docs", type=int, default=1500)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--difficulty", default="hard", choices=list(synth.PRESETS), help="synthetic data difficulty")
    ap.add_argument("--data", type=Path, help="JSONL with doc_id, pages, visit_ids (default: synthetic)")
    ap.add_argument("--embedder", default="auto", choices=["auto", "sbert", "tfidf"])
    ap.add_argument("--cross-encoder", action="store_true", help="fine-tune a cross-encoder (torch + HF download)")
    ap.add_argument("--ce-model", default=Config.ce_base_model)
    ap.add_argument("--ce-epochs", type=int, default=2)
    ap.add_argument("--ce-lr", type=float, default=3e-5, help="3e-5 for pretrained bases; ~1e-3 for the tiny scratch test model")
    ap.add_argument("--llm", default="mock", choices=["mock", "ollama", "anthropic", "off"])
    ap.add_argument("--llm-max-docs", type=int, default=100)
    ap.add_argument("--judge-max-visits", type=int, default=600)
    ap.add_argument("--estimate-cost", action="store_true", help="print LLM token/cost preview and exit")
    ap.add_argument("--human-csv", type=Path, help="real reviewer verdicts: doc_id,start,end,human_valid")
    ap.add_argument("--weeks", type=int, default=8)
    ap.add_argument("--docs-per-week", type=int, default=400)
    ap.add_argument("--sample-size", type=int, default=60)
    ap.add_argument("--out", type=Path, default=Path("results"))
    a = ap.parse_args(argv)
    cfg = Config(seed=a.seed, n_docs=a.n_docs)
    out = a.out
    out.mkdir(parents=True, exist_ok=True)

    # ---- 1. data -------------------------------------------------------------------
    if a.data:
        docs = synth.load_jsonl(a.data)
        print(f"loaded {len(docs)} docs from {a.data}")
    else:
        docs = synth.make_dataset(a.n_docs, a.seed, difficulty=a.difficulty)
        synth.save_jsonl(docs, Path("data/synthetic.jsonl"))
    train, val, calib, test = split_docs(docs, cfg.split, a.seed)
    print(f"docs  train={len(train)} val={len(val)} calib={len(calib)} test={len(test)}  "
          f"pages={sum(len(d['pages']) for d in docs)}")
    def _split_stats(name, subset):
        return {"name": name, "documents": len(subset),
                "pages": sum(len(d["pages"]) for d in subset),
                "visits": sum(len(set(d["visit_ids"])) for d in subset),
                "doc_ids": [d["doc_id"] for d in subset]}
    (out / "dataset_split.json").write_text(json.dumps(
        {"seed": a.seed, "split": cfg.split,
         "splits": [_split_stats(n, s) for n, s in (
             ("train", train), ("validation", val), ("calibration", calib), ("test", test))]},
        indent=2), encoding="utf-8")

    if a.estimate_cost:
        print(json.dumps(estimate_llm_cost(test[:a.llm_max_docs], cfg.llm_cfg), indent=2))
        return

    # ---- 2. features ---------------------------------------------------------------
    emb = Embedder(a.embedder, cfg.sbert_model)
    emb.fit([parse_page(t).body[:1500] or "empty" for d in train for t in d["pages"]])
    print(f"embedder: {emb.kind}")
    tr_df, va_df = (build_pair_table(x, emb) for x in (train, val))
    print(f"pair rows train={len(tr_df)} (boundary rate {tr_df['label'].mean():.3f})")

    # ---- 3. models -----------------------------------------------------------------
    xgb = XGBBoundary(emb).fit(tr_df, va_df)
    text_only = make_text_only_model(emb).fit(tr_df, va_df)
    ens = XGBEnsemble(emb).fit(tr_df, va_df)
    rules = RulesBaseline(emb)
    models = {"rules": rules, "xgboost": xgb, "text_only(xgb)": text_only}
    if a.cross_encoder:
        models["cross_encoder"] = CrossEncoderBoundary(a.ce_model, epochs=a.ce_epochs, lr=a.ce_lr).fit(train, val)
    llm_docs = test[:a.llm_max_docs]
    llm_model = None
    if a.llm != "off":
        if a.llm == "anthropic":
            client = AnthropicClient(cfg.llm_cfg)
            llm_name = "llm(anthropic)"
        elif a.llm == "ollama":
            import os
            ollama_model = os.environ.get("CAPSTONE_OLLAMA_MODEL", "llama3.2:1b")
            client = OllamaClient(model=ollama_model)
            llm_name = f"llm(ollama:{ollama_model})"
        else:
            client = MockLLMClient()
            llm_name = "llm(MOCK heuristic)"
        llm_model = LLMBoundary(client, cfg.llm_cfg, name=llm_name)

    # ---- 4. boundary-model evaluation (test split) -----------------------------------
    results, probs_test = {}, {}
    for name, m in models.items():
        probs_test[name] = m.predict(test)
        pl = to_labels(probs_test[name], m.threshold, test)
        results[name] = {**evaluate_segmentation([d["visit_ids"] for d in test], pl),
                         **m.usage.per_doc(), "n_docs": len(test), "threshold": m.threshold}
    if llm_model:
        p = llm_model.predict(llm_docs)
        pl = to_labels(p, 0.5, llm_docs)
        results[llm_model.name] = {**evaluate_segmentation([d["visit_ids"] for d in llm_docs], pl),
                                   **llm_model.usage.per_doc(), "n_docs": len(llm_docs), "threshold": 0.5}
        sub = to_labels({d["doc_id"]: probs_test["xgboost"][d["doc_id"]] for d in llm_docs}, xgb.threshold, llm_docs)
        results["xgboost (same docs as LLM)"] = {**evaluate_segmentation([d["visit_ids"] for d in llm_docs], sub),
                                                  "n_docs": len(llm_docs), "threshold": xgb.threshold}
    imp = xgb.feature_importance()
    imp.to_csv(out / "xgb_feature_importance.csv", header=["importance"])
    models_dir = out / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    with (models_dir / "xgboost.pkl").open("wb") as f:
        pickle.dump({"model": xgb.clf, "columns": xgb.columns, "threshold": xgb.threshold,
                     "embedder_kind": emb.kind, "seed": a.seed}, f)
    if "cross_encoder" in models:
        ce = models["cross_encoder"]
        ce.model.save_pretrained(models_dir / "cross_encoder")
        ce.tok.save_pretrained(models_dir / "cross_encoder")
        (models_dir / "cross_encoder" / "training.json").write_text(
            json.dumps({"base_model": ce.base_model, "epochs": ce.epochs, "learning_rate": ce.lr,
                        "threshold": ce.threshold, "seed": ce.seed}, indent=2),
            encoding="utf-8")
    (out / "boundary_predictions.json").write_text(json.dumps(
        {name: {str(did): [float(v) for v in values] for did, values in probabilities.items()}
         for name, probabilities in probs_test.items()}, indent=2),
        encoding="utf-8")
    (out / "run_config.json").write_text(json.dumps({
        "seed": a.seed, "n_docs": a.n_docs, "difficulty": a.difficulty,
        "split": cfg.split, "train_docs": len(train), "validation_docs": len(val),
        "calibration_docs": len(calib), "test_docs": len(test),
        "embedder": emb.kind, "cross_encoder_requested": a.cross_encoder,
        "llm_mode": a.llm, "llm_model": cfg.llm_cfg.model if a.llm != "mock" else None,
    }, indent=2), encoding="utf-8")

    # ---- 5. validation layer -----------------------------------------------------------
    for name in ("rules", "text_only(xgb)", "cross_encoder"):
        if name in models and name not in probs_test:
            probs_test[name] = models[name].predict(test)
    others_names = [n for n in ("rules", "text_only(xgb)", "cross_encoder") if n in models]
    calib_probs = {n: models[n].predict(calib) for n in others_names}
    calib_probs["xgboost"] = xgb.predict(calib)
    if a.llm in ("anthropic", "ollama"):
        judge = LLMJudge(client, cfg.llm_cfg)
        calib_j = cap_docs(calib, calib_probs["xgboost"], xgb.threshold, a.judge_max_visits // 2)
        test_j = cap_docs(test, probs_test["xgboost"], xgb.threshold, a.judge_max_visits // 2)
    else:
        judge = HeuristicJudge(emb)
        calib_j, test_j = calib, test
    mk_others = lambda P: {n: (P[n], models[n].threshold) for n in others_names}  # noqa: E731
    vt_calib = build_visit_table(calib_j, calib_probs["xgboost"], xgb.threshold, mk_others(calib_probs), judge,
                                 pair_df=build_pair_table(calib_j, emb, False), ens=ens.predict(calib_j))
    vt_test = build_visit_table(test_j, probs_test["xgboost"], xgb.threshold, mk_others(probs_test), judge,
                                pair_df=build_pair_table(test_j, emb, False), ens=ens.predict(test_j))
    vt_calib.to_csv(out / "visit_validation_calib.csv", index=False)
    vt_oof = oof_visit_table(train + val, emb)
    vt_oof.to_csv(out / "visit_validation_oof.csv", index=False)
    meta = MetaValidator().fit(vt_oof, vt_calib)
    val_res_meta = {"judge_used_by_validator": meta.use_judge, "judge_calib_auc": meta.judge_auc}
    flags = meta.flag(vt_test)
    val_res = catch_and_false_flag(vt_test["correct"].values, flags)
    ablation = signal_ablation(vt_test, meta)
    if a.human_csv:
        human, human_src = load_human_reviews(a.human_csv, vt_test), "real reviewers"
    else:
        human, human_src = simulate_human_verdicts(vt_test), "SIMULATED reviewers (4% label noise)"
    val_res["judge_human_kappa"] = judge_human_kappa(vt_test, human)
    if a.human_csv:  # validator accuracy against REAL reviewer verdicts on the reviewed visits
        rv = ~np.isnan(human)
        val_res["vs_human"] = catch_and_false_flag(human[rv].astype(int), flags[rv])
        val_res["vs_human"]["n_reviewed"] = int(rv.sum())
    jd = judge_diagnostics(vt_test, human, vt_calib)
    trade = tradeoff_table(vt_test["correct"].values, meta.score(vt_test))
    trade.to_csv(out / "validator_tradeoff.csv", index=False)
    val_res["validator_auc"] = trade.attrs["auc"]
    val_res["judge_diagnostics"] = jd
    val_res.update(val_res_meta)
    if hasattr(judge, "latencies") and judge.latencies:
        val_res["judge_calls"] = len(judge.latencies)
        val_res["judge_latency_p50_s"] = float(np.percentile(judge.latencies, 50))
        val_res["judge_latency_p95_s"] = float(np.percentile(judge.latencies, 95))
    write_review_sheet(vt_test.assign(flagged=flags, p_wrong=meta.score(vt_test)), test_j, out / "review_sheet.csv")
    val_res["judge_kind"] = judge.name
    val_res["judge_usd"] = getattr(judge, "usd", 0.0)
    vt_test.assign(flagged=flags, p_wrong=meta.score(vt_test)).to_csv(out / "visit_validation_test.csv", index=False)
    ablation.to_csv(out / "validator_ablation.csv", index=False)

    # ---- 6. monitoring (simulated production weeks with drift from week 5) ------------
    weeks = []
    half = a.weeks // 2
    if a.data:  # real labelled data: chunk the held-out test documents into "weeks" (verification only)
        week_sets = [c for c in np.array_split(np.arange(len(test)), a.weeks) if len(c)]
        week_docs = [[test[i] for i in c] for c in week_sets]
    else:
        week_docs = [None] * a.weeks
    for w in range(len(week_docs)):
        # from week half+1 on: simulated upstream change (worse scans, fewer page counters)
        if week_docs[w] is not None:
            wd = week_docs[w]
        else:
            kw = synth.drifted(a.difficulty) if w >= half else synth.PRESETS[a.difficulty]
            wd = synth.make_dataset(a.docs_per_week, seed=10_000 + a.seed * 100 + w, start_id=10_000_000 + w * 100_000, **kw)
        pr = xgb.predict(wd)
        vt = build_visit_table(wd, pr, xgb.threshold, {}, None, with_labels=False)
        rule_bad = set(vt.loc[vt["n_rule_flags"] > 0, "doc_id"])
        rows = []
        for d in wd:
            p = pr[d["doc_id"]]
            pred_l = gaps_to_labels((p >= xgb.threshold).astype(int))
            tp, fp, fn = doc_counts(d["visit_ids"], pred_l)
            uncertain = bool(((p > 0.15) & (p < 0.85)).any())
            rows.append({"doc_id": d["doc_id"], "tp": tp, "fp": fp, "fn": fn,
                         "risky": d["doc_id"] in rule_bad or uncertain})
        weeks.append(pd.DataFrame(rows))
    mon = run_monitoring(weeks, sample_size=a.sample_size, target_f1=BOUNDARY_TARGETS["boundary_f1_exact"][0], seed=a.seed)
    mon_srs = run_monitoring(weeks, sample_size=a.sample_size, seed=a.seed, stratify=False)
    mon.to_csv(out / "monitoring_weekly.csv", index=False)
    plot_monitoring(mon, BOUNDARY_TARGETS["boundary_f1_exact"][0], out / "monitoring.png")
    val_res["monitoring_error_pts"] = float(mon["mean_abs_error_pts_repeated"].mean())

    # ---- 7. report ---------------------------------------------------------------------
    (out / "metrics.json").write_text(json.dumps({"boundary_models": results, "validation": val_res,
                                                   "embedder": emb.kind}, indent=2, default=float))
    write_report(out, results, val_res, ablation, mon, mon_srs, imp, emb.kind, human_src, a, llm_model, judge, trade)


def _mark(v, key, table):
    t, d = table[key]
    return "✅" if meets(v, t, d) else "❌"


def write_report(out, results, val_res, ablation, mon, mon_srs, imp, emb_kind, human_src, a, llm_model, judge, trade=None):
    L = ["# Capstone 3 results", ""]
    L.append(f"Embedder: `{emb_kind}` · data: {'user file' if a.data else 'synthetic/' + a.difficulty} · seed {a.seed}")
    if a.llm == "mock":
        L.append("\n> ⚠️ `--llm mock`: the LLM row is a regex stand-in, NOT a real LLM result. Re-run with `--llm anthropic`.")
    if not a.cross_encoder:
        L.append("> ⚠️ Cross-encoder was not trained (`--cross-encoder` not set), so it is missing from the comparison.")
    L.append("\n## 1. Boundary model comparison (held-out test documents)\n")
    keys = list(BOUNDARY_TARGETS)
    rows = []
    for name, r in results.items():
        row = {"model": name, "n_docs": r["n_docs"]}
        for k in keys:
            row[k] = r[k]
        row["s/doc"] = r.get("latency_s_per_doc", float("nan"))
        row["USD/doc"] = r.get("usd_per_doc", float("nan"))
        row["call p50/p95 s"] = (f"{r['call_latency_p50_s']:.2f}/{r['call_latency_p95_s']:.2f}" if "call_latency_p50_s" in r else "-")
        rows.append(row)
    L.append(fmt_table(rows, ["model", "n_docs"] + keys + ["s/doc", "USD/doc", "call p50/p95 s"]))
    if a.llm != "anthropic" or llm_model is None or llm_model.cfg.price_in_per_m == 0:
        L.append("_USD/doc is 0 for local models, and for the LLM until you set CAPSTONE_PRICE_IN / CAPSTONE_PRICE_OUT._")
    best = results["xgboost"]
    L.append("\n### XGBoost vs targets\n")
    L.append("| metric | value | target | met |\n|---|---|---|---|")
    for k, (t, d) in BOUNDARY_TARGETS.items():
        L.append(f"| {k} | {best[k]:.3f} | {d} {t} | {_mark(best[k], k, BOUNDARY_TARGETS)} |")
    L.append("\nTop features: " + ", ".join(f"`{i}` ({v:.3f})" for i, v in imp.head(8).items()))
    L.append("\n## 2. AI validation layer (test split)\n")
    L.append(f"Judge: `{val_res['judge_kind']}` · human labels: {human_src}")
    L.append(f"Judge used by validator: **{val_res['judge_used_by_validator']}** (calibration AUC {val_res['judge_calib_auc']:.3f}; dropped if < 0.60)\n")
    L.append("| metric | value | target | met |\n|---|---|---|---|")
    for k in ("error_catch_rate", "false_flag_rate", "judge_human_kappa", "monitoring_error_pts"):
        v = val_res[k]
        L.append(f"| {k} | {v:.3f} | {VALIDATION_TARGETS[k][1]} {VALIDATION_TARGETS[k][0]} | {_mark(v, k, VALIDATION_TARGETS)} |")
    if "vs_human" in val_res:
        vh = val_res["vs_human"]
        L.append(f"\nAgainst REAL reviewer labels ({vh['n_reviewed']} reviewed visits): catch {vh['error_catch_rate']:.3f}, false-flag {vh['false_flag_rate']:.3f}. NOTE: the review sheet is enriched for flagged visits, so these two rates are biased; review a simple random sample of visits for unbiased rates.")
    if "judge_calls" in val_res:
        L.append(f"\nJudge: {val_res['judge_calls']} calls, ${val_res['judge_usd']:.4f}, latency p50 {val_res['judge_latency_p50_s']:.2f}s / p95 {val_res['judge_latency_p95_s']:.2f}s")
    L.append(f"\nVisits: {val_res['n_visits']} · wrong: {val_res['n_wrong']} · flagged: {val_res['n_flagged']}\n")
    L.append("Evidence-source ablation:\n")
    L.append(fmt_table(ablation.to_dict("records"), ["signal", "error_catch_rate", "false_flag_rate", "n_wrong", "n_flagged"]))
    if trade is not None:
        L.append(f"\nValidator operating curve on test (ROC-AUC of P(wrong) = {trade.attrs['auc']:.3f}); the flag threshold is fixed on the calibration split, so test catch/false-flag can land off-target:\n")
        L.append(fmt_table(trade.to_dict("records"), ["point", "catch", "false_flag"]))
    jd = val_res["judge_diagnostics"]
    L.append("\nJudge vs human diagnostics:\n")
    for k, v in jd.items():
        L.append(f"* {k}: {v if not isinstance(v, float) else round(v, 3)}")
    L.append("\n## 3. Weekly monitoring\n")
    cols = ["week", "n_reviewed", "true_f1", "est_f1", "ci_lo", "ci_hi", "error_pts",
            "mean_abs_error_pts_repeated", "rolling_error_pts", "alert_accuracy", "alert_drift"]
    L.append(fmt_table(mon.to_dict("records"), cols))
    L.append(f"\nMean |error| over weeks, stratified sampling: **{mon['mean_abs_error_pts_repeated'].mean():.2f} pts**; "
             f"simple random sampling: {mon_srs['mean_abs_error_pts_repeated'].mean():.2f} pts. "
             f"Rolling 4-week mean |error|: {mon['rolling_error_pts'].mean():.2f} pts. Plot: `monitoring.png`.")
    (out / "report.md").write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    main()
