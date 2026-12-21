# Capstone 3 — Assignment Implementation Matrix

This document maps each assignment requirement to the implemented source code and the evidence needed to claim that its acceptance target has been met.

## 1. Labeled multi-visit page-sequence dataset

**Implementation:** `capstone3/synth.py`

- Generates documents containing ordered page text and contiguous visit IDs.
- Supports multiple difficulty presets and drifted data for controlled experiments.
- Loads labeled JSONL records with `doc_id`, `pages`, and `visit_ids`.
- The end-to-end runner splits by document, not by page, to avoid page-level leakage.

**Evidence:** generated/loaded dataset and document-level split are recorded by `capstone3.run_all`.

## 2. Consecutive-page boundary classifier and features

**Implementation:** `capstone3/features.py`, `capstone3/models.py`, `capstone3/metrics.py`

- Pairwise features include date/provider changes, page-counter resets, header/title signals, and semantic/text similarity.
- Rules baseline and XGBoost classifier are implemented.
- TF-IDF is available offline; Sentence-Transformers SBERT is an optional semantic embedder.
- Exact boundary F1, ±1 boundary F1, Pk, WindowDiff, pairwise F1, ARI, and visit exact-match are implemented.

**Evidence:** held-out metrics are written to `results*/metrics.json` and `results*/report.md`. The report must be checked against every target in `capstone3/config.py`.

## 3. Model comparison

**Implementation:** `capstone3/models.py`, orchestrated by `capstone3/run_all.py`

- XGBoost model.
- Fine-tunable pretrained transformer cross-encoder (`--cross-encoder`).
- LLM boundary baseline using the Anthropic adapter (`--llm anthropic`).
- Explicit mock/offline LLM stand-in (`--llm mock`) for testing without network/API credentials.
- Per-document latency, API call latency, token counts, and estimated USD cost are recorded where available.

**Evidence required:** run the pretrained cross-encoder and real LLM path on the same held-out document set; verify the report identifies the actual model used. A mock result is not an LLM experiment.

## 4. AI validation layer

**Implementation:** `capstone3/validation.py`, orchestrated by `capstone3/run_all.py`

- Deterministic rule checks over each proposed visit.
- Cross-model agreement and ensemble uncertainty signals.
- Per-visit LLM judge adapter, plus a clearly named heuristic offline stand-in.
- Meta-validator trained on out-of-fold/calibration predictions; threshold selection occurs outside the final test split.
- Human-review CSV import and Cohen's kappa calculation.

**Evidence required:** independently completed human-review labels are required to report judge-human kappa and human-referenced catch/false-flag rates. Simulated reviewer labels are only a software demonstration.

## 5. Weekly monitoring

**Implementation:** `capstone3/monitoring.py`, `capstone3/monitor_csv.py`

- Stratified and simple-random sampling.
- Sampling weights, bootstrap confidence intervals, repeated-sampling error, rolling estimates, and drift/accuracy alerts.
- CSV interface for actual weekly human-reviewed TP/FP/FN counts.

**Evidence required:** actual weekly reviewed records and an independent fully adjudicated reference sample are required to claim the monitoring-error target. Synthetic weeks verify the pipeline only.

## Reproducible commands (Windows PowerShell)

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\setup_windows.ps1
.\.venv\Scripts\python.exe -m pytest -q
.\run_offline_windows.ps1 -Documents 400 -Difficulty hard
```

For the real pretrained-model/API experiment, see `README.md` and `run_full_windows.ps1`. For human validation and weekly monitoring, see `ANNOTATION_GUIDE.md`, `templates/`, and `COMPLETION_STATUS_AND_RUNBOOK.md`.

## Completion language

- **Implementation complete:** the code paths for all five requested deliverables exist in this repository.
- **Offline verification complete:** tests and offline pipeline execute successfully.
- **Empirical target achieved:** only claim this when a run on the designated held-out dataset reports the target as passing.
- **Human/production evidence complete:** only claim this after independent human review and real weekly monitoring data have been supplied and evaluated.

Do not convert implementation completeness into a claim that every numerical target has passed. Do not fabricate reviewer labels, real LLM calls, or production monitoring observations.
