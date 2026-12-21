# Capstone 3 — Page Boundary Prediction and AI Validation Layer

A complete, configurable reference implementation for segmenting a multi-visit medical record into visits, comparing boundary models, validating predicted visits, and monitoring reviewed documents.

> **Important honesty note:** code can implement all requested workflows, but it cannot manufacture real pretrained-model results, API responses, human annotations, or passing validation metrics. The included reports are synthetic/offline reference runs. Run the real-model and human-review steps below before claiming the assignment targets are achieved.

## 1. What is included

| Assignment requirement | Implementation |
|---|---|
| 1. Labeled multi-visit dataset | `capstone3/synth.py` generates labeled multi-visit documents; JSONL loader supports approved external labels. |
| 2. Pairwise page-boundary classifier | `capstone3/features.py` extracts date/provider changes, page-counter resets, header/title changes, and text similarity; XGBoost is in `models.py`. TF-IDF/SVD works offline; SBERT is optional. |
| 3. Model comparison | XGBoost, trainable pretrained transformer cross-encoder, and LLM boundary baseline (Anthropic adapter); all report segmentation metrics, latency, and cost where measurable. |
| 4. AI validation | Rule checks, agreement among distinct boundary models, per-visit LLM judge, and calibrated meta-validator. Offline heuristic judge is clearly labeled as a stand-in, not an LLM. |
| 5. Weekly monitoring | Sampling/estimation pipeline plus `monitor_csv.py` for human-reviewed weekly TP/FP/FN data, confidence intervals and alerts. |

The assignment's metrics are in `capstone3/config.py`. The report marks each target pass/fail.

## 2. Windows setup (PowerShell / VS Code)

Open PowerShell in the extracted `capstone3` folder:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\setup_windows.ps1
.\.venv\Scripts\python.exe -m pytest -q
```

Python 3.12 is recommended. If `py -3.12` is unavailable, install Python 3.12 and retry. The core setup installs XGBoost, scikit-learn, pandas, NumPy, matplotlib and pytest.

### Offline baseline (no API key; no transformer download)

```powershell
.\run_offline_windows.ps1 -Documents 400 -Difficulty hard
```

Equivalent command:

```powershell
.\.venv\Scripts\python.exe -m capstone3.run_all --n-docs 400 --difficulty hard --embedder tfidf --llm mock --out results_offline
```

This exercises the pipeline, but the mock LLM and heuristic judge are **not** real LLM experiments. The offline report says so.

## 3. Run the complete real-model comparison

### Free local LLM option with Ollama

No paid API key is required. Install Ollama once, pull a local model, and run:

```powershell
winget install --id Ollama.Ollama --exact --accept-package-agreements --accept-source-agreements
& "$env:LOCALAPPDATA\Programs\Ollama\ollama.exe" pull llama3.2:1b
$env:CAPSTONE_OLLAMA_MODEL = "llama3.2:1b"
$env:CAPSTONE_LLM_WORKERS = "1"
.\.venv\Scripts\python.exe -m capstone3.run_all --n-docs 100 --embedder tfidf --llm ollama --llm-max-docs 20 --judge-max-visits 100 --out results_ollama
```

This executes the real local Ollama model, not a mock LLM. It reports local latency and token counts and sets USD cost to zero. Ollama quality is hardware/model dependent; synthetic local-LLM metrics are not human-reviewed clinical evidence.

Install optional packages (PyTorch/Transformers/Sentence-Transformers can be large):

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-optional.txt
```

Set your API key in the current PowerShell session. Never put a real key in source control:

```powershell
$env:ANTHROPIC_API_KEY = "YOUR_API_KEY"
$env:CAPSTONE_LLM_MODEL = "claude-haiku-5-5"
```

Set the current model's token prices (USD per 1M tokens) before reporting cost. Keep zero only if you explicitly label the monetary estimate unavailable:

```powershell
$env:CAPSTONE_PRICE_IN = "YOUR_INPUT_PRICE_PER_MILLION"
$env:CAPSTONE_PRICE_OUT = "YOUR_OUTPUT_PRICE_PER_MILLION"
```

Check model downloads and API access:

```powershell
.\.venv\Scripts\python.exe scripts\check_env.py
```

Preview LLM usage/cost before the full run:

```powershell
.\.venv\Scripts\python.exe -m capstone3.run_all --estimate-cost --llm-max-docs 100
```

Run SBERT + pretrained fine-tuned cross-encoder + real LLM baseline + real per-visit LLM judge:

```powershell
.\run_full_windows.ps1 -Documents 1500 -LlmMaxDocs 100 -JudgeMaxVisits 600
```

Equivalent command:

```powershell
.\.venv\Scripts\python.exe -m capstone3.run_all --n-docs 1500 --embedder sbert --cross-encoder --ce-epochs 2 --llm anthropic --llm-max-docs 100 --judge-max-visits 600 --out results_full
```

The default cross-encoder base is `cross-encoder/ms-marco-MiniLM-L-6-v2`. Change it with `--ce-model` if needed. The first run downloads models. On CPU, transformer training and LLM calls can take considerable time and cost money. Start with smaller document/LLM limits to smoke-test.

## 4. Use a labeled dataset

Provide one JSON object per line:

```json
{"doc_id":"record-001","pages":["OCR text page 1","OCR text page 2","OCR text page 3"],"visit_ids":[0,0,1]}
```

Run:

```powershell
.\.venv\Scripts\python.exe -m capstone3.run_all --data path\to\approved_labeled_records.jsonl --embedder sbert --cross-encoder --llm anthropic --out results_real_data
```

Each document must contain `doc_id`, `pages` (ordered page text), and `visit_ids` (one visit ID per page). IDs must identify contiguous visits. The pipeline splits by document to prevent page-level leakage. Keep real PHI out of this project unless you have explicit approval and appropriate security controls. Do not send PHI to an external LLM without institutional approval.

A tiny synthetic JSONL example is in `data/sample_labeled_sequences.jsonl` for schema inspection; it is not large enough for meaningful model training/evaluation.

## 5. Human review and Cohen's kappa

Every run creates `results_*/review_sheet.csv`. It includes all flagged visits plus a sample of unflagged visits. A reviewer fills `human_valid`:

- `1` = the proposed range is exactly one complete visit.
- `0` = the range is incorrect (split, merged, or otherwise incomplete).

`start` and `end` are zero-based inclusive page indices. Preserve document IDs and page ranges exactly. Review a simple random sample of unflagged visits as well as flagged visits; the default sheet is enriched for flagged visits, so its raw false-flag rate is not an unbiased population estimate.

After completing the sheet, rerun with the same data and seed:

```powershell
.\.venv\Scripts\python.exe -m capstone3.run_all --n-docs 1500 --difficulty hard --embedder sbert --cross-encoder --llm anthropic --human-csv results_full\review_sheet.csv --out results_human_reviewed
```

The report will distinguish real reviewer labels from simulated reviewer labels. Cohen's kappa is meaningful only when there are enough human-reviewed cases with both classes represented.

See `ANNOTATION_GUIDE.md` and `templates/human_review_template.csv`.

## 6. Weekly human-reviewed production monitoring

Prepare a CSV with one row per human-reviewed document and these columns:

`week,doc_id,tp,fp,fn,stratum,weight`

- `tp`, `fp`, `fn`: exact-boundary counts versus the adjudicated human ground truth.
- `stratum`: sampling group (`all` for simple random sampling).
- `weight`: population count in that stratum divided by the number reviewed in that stratum for that week (`N/n`).

Run:

```powershell
.\.venv\Scripts\python.exe -m capstone3.monitor_csv reviewed_weekly.csv --target 0.90 --out results_real_monitoring.csv
```

A template is in `templates/weekly_review_template.csv`. Monitoring error must be checked against a sufficiently large, independently human-labeled weekly reference sample; synthetic simulated weeks are only a pipeline demonstration.

## 7. Outputs

Each run writes to the selected output directory:

- `report.md` — model comparison, targets, validation and monitoring summary.
- `metrics.json` — machine-readable results.
- `xgb_feature_importance.csv`.
- `visit_validation_test.csv`, `visit_validation_calib.csv`, `visit_validation_oof.csv`.
- `review_sheet.csv` — reviewer input sheet.
- `validator_tradeoff.csv`, `validator_ablation.csv`.
- `monitoring_weekly.csv`, `monitoring.png`.

## 8. Metric definitions and interpretation

- Boundary F1 exact / ±1, Pk, WindowDiff, pairwise F1, ARI and visit exact-match are calculated in `capstone3/metrics.py`.
- Error catch rate = proportion of incorrect predicted visits flagged.
- False flag rate = proportion of correct predicted visits flagged.
- Cohen's kappa compares judge verdicts to human verdicts; do not interpret the offline heuristic's kappa as LLM performance.
- Monitoring error is the absolute difference between estimated weekly F1 and the fully labeled reference F1, in percentage points.

The calibration split chooses the meta-validator threshold; the test split estimates generalization. Do not tune against the test set. The target of catch ≥0.85 and false-flag ≤0.10 may not be achieved by every dataset/model; report failures honestly and investigate signal quality, annotation quality, sampling and calibration rather than hardcoding thresholds.

## 9. Repository structure

```text
capstone3/
  capstone3/       # package: config, data generation, features, models, metrics,
                   # validation, monitoring, end-to-end runner
  scripts/         # environment check and cross-encoder smoke-test helper
  tests/           # automated unit/pipeline tests
  data/            # small synthetic schema example
  templates/       # human-review and weekly-monitoring CSV templates
  results/         # included synthetic/offline example reports
  results_medium/  # second synthetic/offline example reports
  setup_windows.ps1
  run_offline_windows.ps1
  run_full_windows.ps1
  requirements*.txt
  ANNOTATION_GUIDE.md
```
