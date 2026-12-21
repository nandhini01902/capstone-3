# Capstone 3 — Full implementation and completion guide

This archive contains code paths for every deliverable in the Capstone 3 brief:

1. Labeled multi-visit page-sequence data generation and JSONL loading.
2. Consecutive-page feature extraction (date, provider, page-counter reset, header/title, and text embedding similarity) and an XGBoost boundary model.
3. Model comparison paths for XGBoost, a trainable pretrained transformer cross-encoder, and an LLM baseline. SBERT and TF-IDF embeddings are supported.
4. Rule checks, cross-model agreement, a per-visit LLM judge, and a calibrated meta-validator.
5. Weekly sampled accuracy monitoring, reviewer templates, weighted estimates, confidence intervals, and drift/accuracy alerts.

## Important distinction: implementation vs. achieved results

The code implements the full requested workflow. It is not scientifically possible to pre-fill the real-model or human-review results in a ZIP. A real cross-encoder run requires downloading the pretrained model and training it; a real LLM run requires a valid provider API key and current model access; Cohen's kappa requires independent human labels; and real weekly monitoring requires actual weekly reviewed documents. The included `results/` reports are clearly marked synthetic/offline demonstrations. Do not present them as real clinical validation.

## Windows quick start

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\setup_windows.ps1
.\.venv\Scripts\python.exe -m pytest -q
.\run_offline_windows.ps1 -Documents 400 -Difficulty hard
```

The offline run exercises the pipeline without external model/API access. It uses TF-IDF and mock LLM/heuristic judge stand-ins, which are explicitly labeled as such.

## Full model comparison

Install optional packages:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-optional.txt
```

Set an API key and current model pricing in the PowerShell session (do not commit secrets):

```powershell
$env:ANTHROPIC_API_KEY = "YOUR_API_KEY"
$env:CAPSTONE_LLM_MODEL = "YOUR_CURRENT_SUPPORTED_MODEL_ID"
$env:CAPSTONE_PRICE_IN = "INPUT_USD_PER_MILLION_TOKENS"
$env:CAPSTONE_PRICE_OUT = "OUTPUT_USD_PER_MILLION_TOKENS"
```

Then run:

```powershell
.\run_full_windows.ps1 -Documents 1500 -LlmMaxDocs 100 -JudgeMaxVisits 600
```

This downloads/loads SBERT and a pretrained cross-encoder, fine-tunes the cross-encoder, calls the LLM boundary baseline, and calls the LLM judge for selected visits. Model downloads, CPU/GPU runtime, provider availability, rate limits and API charges depend on the user's environment and account.

## Human review is required

1. Run the pipeline to create `results_full/review_sheet.csv`.
2. A qualified reviewer fills `human_valid` (`1` = proposed range is exactly one complete visit; `0` = incorrect).
3. Preserve `doc_id`, `start`, and `end` exactly.
4. Run the pipeline again with `--human-csv results_full/review_sheet.csv`.

The generated review sheet intentionally includes flagged visits plus a sample of unflagged visits. It is useful for review but is not an unbiased population sample; use a simple random sample or appropriate sampling weights when estimating population-level false-flag/catch rates.

## Real weekly monitoring

Create one row per human-reviewed document with columns:

`week,doc_id,tp,fp,fn,stratum,weight`

`tp`, `fp`, and `fn` are exact boundary counts against adjudicated human boundaries. For simple random sampling use `stratum=all` and `weight=N/n`. For stratified sampling, use `weight=N_h/n_h` for each stratum. Run:

```powershell
.\.venv\Scripts\python.exe -m capstone3.monitor_csv reviewed_weekly.csv --target 0.90 --out results_real_monitoring.csv
```

## Submission checklist

- [ ] Keep the data split by document; never split pages from one document across train/test.
- [ ] Run the full SBERT + pretrained cross-encoder + real LLM experiment.
- [ ] Compare all models on the same held-out documents and report cost/latency per document.
- [ ] Obtain independent human review and report Cohen's kappa only on those labels.
- [ ] Tune validator threshold on calibration data only, not the final test set.
- [ ] Run weekly monitoring on human-reviewed samples and compare it with an independently adjudicated reference sample.
- [ ] Report every target as pass/fail; do not hardcode thresholds or claim a metric passed without measured evidence.
- [ ] Do not upload identifiable patient information to an external model without institutional approval and appropriate safeguards.
