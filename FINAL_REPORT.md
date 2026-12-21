# Capstone 3 Final Status Report

## Final acceptance status

The implementation is substantially complete, but the assignment cannot be claimed as 100% complete without independent human evidence and a real local or approved external judge validated on a sufficiently large held-out set.

| Area | Status |
|---|---|
| Tests | PASS - 17 tests |
| XGBoost boundary metrics on 1,500 synthetic documents | PASS |
| Cross-encoder implementation and completed 20-document experiment | IMPLEMENTED / UNDER-SIZED |
| Ollama local LLM implementation and completed 4-document experiment | IMPLEMENTED / UNDER-SIZED |
| LLM judge implementation | IMPLEMENTED / synthetic evaluation only |
| Validation catch/false flags | NOT PASS on large synthetic evidence |
| Human kappa | NOT AVAILABLE |
| Real weekly monitoring | NOT AVAILABLE |

## Executed evidence

The project was kept as the implementation base. The environment was rebuilt with Python 3.12, dependencies were installed, and the test suite passes: **17/17 tests**.

Two reproducible offline/evaluation runs were executed:

- `results_acceptance_1500/`: 1,500 synthetic documents; 750 train, 150 validation, 300 calibration, 300 held-out test documents; TF-IDF embedding.
- `results_sbert/`: 300 synthetic documents; 150 train, 30 validation, 60 calibration, 60 held-out test documents; SBERT `all-MiniLM-L6-v2`.

The 1,500-document TF-IDF XGBoost run met all seven boundary targets:

| Metric | Result | Target | Status |
|---|---:|---:|---|
| Boundary F1 exact | 0.9602 | >= 0.90 | PASS |
| Boundary F1 +/-1 | 0.9611 | >= 0.95 | PASS |
| Pk | 0.0428 | <= 0.10 | PASS |
| WindowDiff | 0.0571 | <= 0.12 | PASS |
| Pairwise F1 | 0.9356 | >= 0.92 | PASS |
| Adjusted Rand Index | 0.9318 | >= 0.90 | PASS |
| Visit exact-match | 0.8951 | >= 0.80 | PASS |

The real SBERT run also met all seven boundary targets on its held-out test set, but it is a smaller 60-document test run and should not replace the larger held-out evidence.

The 1,500-document validation run measured:

| Metric | Result | Target | Status |
|---|---:|---:|---|
| Error catch rate | 0.8173 | >= 0.85 | FAIL |
| False flag rate | 0.1344 | <= 0.10 | FAIL |
| Judge-human kappa | -0.0023 | >= 0.70 | FAIL |
| Monitoring error | 1.1384 percentage points | <= 3 points | PASS |

The offline judge and human labels in these runs are not real clinical evidence. The heuristic judge and simulated reviewer labels are explicitly marked in the report and metrics files.

## Implemented improvements

- Document-level train, validation, calibration, and test split with saved split membership.
- Provider-name normalization and SBERT/TF-IDF pair features.
- XGBoost threshold tuning on validation data only.
- XGBoost model artifact, run configuration, predictions, feature importance, and dataset split evidence.
- Real pretrained SBERT download and measured run.
- Cross-encoder fine-tuning path with model and tokenizer saving.
- Real Anthropic adapter with structured JSON parsing, retries, latency and token/cost accounting.
- Validator rule additions for missing final page cues, duplicate ranges, and suspicious visit length.
- Human-review CSV, real review loader, judge-kappa diagnostics, and weekly monitoring workflow.

## External work not present

The following cannot be truthfully manufactured in this environment:

1. A sufficiently large cross-encoder test. Hugging Face base weights downloaded successfully and a one-epoch pretrained run completed on 20 test documents. Larger CPU runs exceeded the practical execution window.
2. A sufficiently large LLM baseline. Ollama is real and free, but the recorded Ollama run evaluated only four test documents.
3. Genuine human annotations or independent adjudication. No real reviewer data was provided.
4. Real-world clinical pass/fail acceptance. Synthetic and mock/simulated evidence must not be presented as clinical validation.

## Remaining run commands

Set approved provider credentials and use de-identified or synthetic data only:

```powershell
$env:ANTHROPIC_API_KEY = "approved-secret"
$env:CAPSTONE_LLM_MODEL = "approved-model-id"
$env:CAPSTONE_PRICE_IN = "input-usd-per-million"
$env:CAPSTONE_PRICE_OUT = "output-usd-per-million"
.\.venv\Scripts\python.exe scripts\check_env.py
.\.venv\Scripts\python.exe -m capstone3.run_all --n-docs 1500 --embedder sbert --cross-encoder --llm anthropic --llm-max-docs 100 --judge-max-visits 600 --out results_full
```

Human review:

1. Fill `human_valid` in `review_sheet.csv`.
2. Re-run with `--human-csv results_full/review_sheet.csv`.
3. Record real weekly TP/FP/FN counts and run `monitor_csv.py`.

## Evidence paths

- `results_acceptance_1500/metrics.json`
- `results_acceptance_1500/report.md`
- `results_acceptance_1500/dataset_split.json`
- `results_acceptance_1500/boundary_predictions.json`
- `results_acceptance_1500/models/xgboost.pkl`
- `results_sbert/metrics.json`
- `results_sbert/report.md`
- `results_sbert/models/xgboost.pkl`

## Free local implementation completed

Ollama was installed locally and `llama3.2:1b` was downloaded. The pipeline now supports `--llm ollama`, including:

- real local boundary predictions,
- real local visit-judging calls,
- structured JSON parsing,
- retry and malformed-response handling,
- per-document local latency,
- prompt/evaluation token counts,
- zero USD cost for local inference.

An executed Ollama run is preserved in `results_ollama/`. It is a small synthetic experiment, not real human or clinical evidence.

## Remaining evidence that cannot be manufactured

Genuine human annotations, independent human adjudication, and a human-reviewed weekly reference sample require authorized outside reviewers. Real-anthropic API execution requires an approved paid account and is intentionally not used in the free implementation.
