# Delivery verification record

## Package verification performed in this environment

- Automated tests: **16 passed** (`python -m pytest -q`).
- End-to-end offline pipeline: **completed successfully** on 100 synthetic hard-difficulty documents using TF-IDF and the mock LLM stand-in.
- Fresh run outputs: `results_acceptance/` (`report.md`, `metrics.json`, feature importance, validation CSVs, monitoring CSV/plot, and reviewer sheet).

## Interpretation of the fresh smoke run

This small smoke run verifies that the end-to-end workflow executes and produces the expected artifacts. It is deliberately not presented as a final model benchmark: its 20-document test split is too small for reliable target claims. In that run, XGBoost met exact boundary F1 (0.912) but missed several other boundary targets; the validation false-flag rate and judge-human kappa also missed their targets. The judge and reviewer labels were offline heuristic/simulated values, not an actual LLM judge or independent human review.

The larger pre-existing `results/` and `results_medium/` directories are also synthetic/offline reference experiments. Read each report's configuration and caveats before citing its metrics.

## What must still happen outside this package

1. Run the SBERT and pretrained cross-encoder experiments on the same held-out documents.
2. Run the Anthropic LLM baseline and judge with a currently supported model ID, approved data, API credentials, and current token prices.
3. Obtain independent human labels and rerun validator evaluation; do not use simulated labels for the kappa target.
4. Collect actual weekly reviewed production samples plus an independent adjudicated reference sample to verify monitoring error.
5. Report all target failures honestly; never tune on the final test split or alter labels to force a pass.
