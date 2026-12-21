# Capstone 3 — Complete implementation package and runbook

## Scope

This package contains code paths for all five assignment deliverables:

1. Multi-visit labeled sequence generation and JSONL ingestion.
2. Pairwise boundary features (date, provider, page-counter reset, header/title, text similarity) and XGBoost.
3. Model comparison paths for XGBoost, a fine-tunable pretrained transformer cross-encoder, and an LLM baseline; TF-IDF and SBERT embedding modes.
4. Rule checks, cross-model agreement, per-visit LLM judge, and a calibrated visit-level validator.
5. Weekly sampling/monitoring, human-review CSV templates, confidence intervals, and monitoring alerts.

## Important: code completeness is not the same as evidence of passing every target

No code archive can honestly guarantee 100% measured completion before the following external work is performed:

- Download and run the selected pretrained embedding and cross-encoder models.
- Run the LLM baseline and judge with a valid provider key and supported model.
- Obtain independent human labels for judge agreement and validator performance.
- Run weekly monitoring on actual reviewed documents.

The included offline reports are synthetic demonstrations. They must not be described as real clinical validation. The supplied test suite verifies software behavior, not the clinical validity of the models.

## Windows setup

Open PowerShell in this folder:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\setup_windows.ps1
.\.venv\Scripts\python.exe -m pytest -q
```

Run the reproducible offline pipeline (no external API calls):

```powershell
.\run_offline_windows.ps1 -Documents 400 -Difficulty hard
```

This run uses TF-IDF and mock/offline stand-ins. It is for pipeline testing, not the final three-model comparison.

## Full pretrained-model and LLM run

Install optional dependencies:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-optional.txt
```

Set credentials and model configuration in the current PowerShell session. Do not commit API keys:

```powershell
$env:ANTHROPIC_API_KEY = "YOUR_API_KEY"
$env:CAPSTONE_LLM_MODEL = "YOUR_CURRENT_SUPPORTED_MODEL_ID"
$env:CAPSTONE_PRICE_IN = "INPUT_USD_PER_MILLION_TOKENS"
$env:CAPSTONE_PRICE_OUT = "OUTPUT_USD_PER_MILLION_TOKENS"
```

Run the real model path:

```powershell
.\run_full_windows.ps1 -Documents 1500 -LlmMaxDocs 100 -JudgeMaxVisits 600 -CrossEncoderEpochs 2
```

This requests SBERT, fine-tunes the configured pretrained cross-encoder, and calls the configured LLM for boundary predictions and visit judging. Model downloads, runtime, API availability, rate limits and charges depend on your machine and provider account. Check the generated report to confirm which model actually ran; do not infer success merely because code exists.

## Human review workflow

1. Run the pipeline to generate `results_full/review_sheet.csv`.
2. Have an independent reviewer assess whether each proposed `[start, end]` span is exactly one complete visit.
3. Fill `human_valid`: `1` for valid, `0` for invalid. Do not guess labels.
4. Re-run with `--human-csv results_full/review_sheet.csv` (use the same dataset/split and documented run settings).
5. Report Cohen's kappa only from actual independent human labels. A blank or simulated review sheet is not evidence.

The generated sheet deliberately includes flagged visits plus sampled unflagged visits. Because this is a case-enriched sample, use its sampling design/weights when estimating population-level catch and false-flag rates. Do not treat unweighted case-enriched results as population rates.

## Weekly monitoring with real reviewed documents

Create one row per human-reviewed document with columns:

`week,doc_id,tp,fp,fn,stratum,weight`

`tp`, `fp`, and `fn` are exact-boundary counts against adjudicated human boundaries. For simple random sampling use `stratum=all` and `weight=N/n`; for stratified sampling use `weight=N_h/n_h`.

Run:

```powershell
.\.venv\Scripts\python.exe -m capstone3.monitor_csv reviewed_weekly.csv --target 0.90 --out results_real_monitoring.csv
```

Compare the monitored estimate with an independently adjudicated reference F1 for each week. Monitoring error is the absolute difference in F1 points. Keep the reference sample independent of the monitoring sample.

## Final acceptance checklist

- [ ] Dataset split by document (never split pages from one document across train/test).
- [ ] Real SBERT experiment completed and logged.
- [ ] Pretrained cross-encoder fine-tuned and evaluated on held-out documents.
- [ ] Real LLM baseline evaluated on the same held-out documents.
- [ ] Per-model cost and latency reported.
- [ ] Real LLM judge evaluated against independent human reviewers.
- [ ] Validator catch rate >= 0.85, false-flag rate <= 0.10, and Cohen's kappa >= 0.70 on appropriately sampled human-reviewed data.
- [ ] Weekly monitoring run on real human-reviewed samples; monitoring error <= 3 F1 points against an independent reference.
- [ ] Boundary metrics checked on held-out documents against every target.
- [ ] Any failed target reported honestly; do not tune on the final test set or hardcode a pass.

## Privacy and safety

Use synthetic or properly de-identified data for development. Do not send identifiable medical records to an external LLM unless the institution has approved the data flow and the required contractual, security, and privacy safeguards are in place.
