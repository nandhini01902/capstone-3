# Capstone 3 results

Embedder: `tfidf` · data: synthetic/hard · seed 42

> ⚠️ `--llm mock`: the LLM row is a regex stand-in, NOT a real LLM result. Re-run with `--llm anthropic`.
> ⚠️ Cross-encoder was not trained (`--cross-encoder` not set), so it is missing from the comparison.

## 1. Boundary model comparison (held-out test documents)

| model | n_docs | boundary_f1_exact | boundary_f1_pm1 | pk | windowdiff | pairwise_f1 | ari | visit_exact_match | s/doc | USD/doc | call p50/p95 s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| rules | 400 | 0.743 | 0.744 | 0.247 | 0.283 | 0.632 | 0.592 | 0.457 | 0.003 | 0.000 | - |
| xgboost | 400 | 0.964 | 0.965 | 0.034 | 0.049 | 0.943 | 0.943 | 0.901 | 0.001 | 0.000 | - |
| text_only(xgb) | 400 | 0.889 | 0.906 | 0.087 | 0.136 | 0.879 | 0.856 | 0.737 | 0.001 | 0.000 | - |
| llm(MOCK heuristic) | 100 | 0.831 | 0.831 | 0.160 | 0.204 | 0.724 | 0.742 | 0.593 | 0.001 | 0.000 | 0.00/0.01 |
| xgboost (same docs as LLM) | 100 | 0.960 | 0.963 | 0.039 | 0.054 | 0.918 | 0.935 | 0.889 | nan | nan | - |

_USD/doc is 0 for local models, and for the LLM until you set CAPSTONE_PRICE_IN / CAPSTONE_PRICE_OUT._

### XGBoost vs targets

| metric | value | target | met |
|---|---|---|---|
| boundary_f1_exact | 0.964 | >= 0.9 | ✅ |
| boundary_f1_pm1 | 0.965 | >= 0.95 | ✅ |
| pk | 0.034 | <= 0.1 | ✅ |
| windowdiff | 0.049 | <= 0.12 | ✅ |
| pairwise_f1 | 0.943 | >= 0.92 | ✅ |
| ari | 0.943 | >= 0.9 | ✅ |
| visit_exact_match | 0.901 | >= 0.8 | ✅ |

Top features: `next_has_title` (0.270), `emb_dip` (0.185), `prev_marker_last` (0.106), `next_has_full_header` (0.092), `next_marker_first` (0.070), `provider_missing` (0.048), `provider_changed_next` (0.030), `emb_cos` (0.027)

## 2. AI validation layer (test split)

Judge: `heuristic_judge` · human labels: SIMULATED reviewers (4% label noise)
Judge used by validator: **False** (calibration AUC 0.537; dropped if < 0.60)

| metric | value | target | met |
|---|---|---|---|
| error_catch_rate | 0.839 | >= 0.85 | ❌ |
| false_flag_rate | 0.192 | <= 0.1 | ❌ |
| judge_human_kappa | -0.001 | >= 0.7 | ❌ |
| monitoring_error_pts | 1.075 | <= 3.0 | ✅ |

Visits: 1922 · wrong: 112 · flagged: 442

Evidence-source ablation:

| signal | error_catch_rate | false_flag_rate | n_wrong | n_flagged |
|---|---|---|---|---|
| rules only (any rule fails) | 0.679 | 0.356 | 112 | 721 |
| cross-model agreement < 1 | 0.777 | 0.560 | 112 | 1100 |
| judge only (P(valid) < 0.5) | 0.536 | 0.552 | 112 | 1060 |
| combined meta-validator | 0.839 | 0.192 | 112 | 442 |


Validator operating curve on test (ROC-AUC of P(wrong) = 0.898); the flag threshold is fixed on the calibration split, so test catch/false-flag can land off-target:

| point | catch | false_flag |
|---|---|---|
| catch >= 0.70 | 0.705 | 0.128 |
| catch >= 0.75 | 0.750 | 0.136 |
| catch >= 0.80 | 0.804 | 0.145 |
| catch >= 0.85 | 0.857 | 0.200 |
| catch >= 0.90 | 0.902 | 0.243 |
| false_flag <= 0.05 | 0.482 | 0.050 |
| false_flag <= 0.10 | 0.661 | 0.100 |
| false_flag <= 0.15 | 0.804 | 0.150 |


Judge vs human diagnostics:

* n: 1922
* human_valid_rate: 0.91
* judge_valid_rate@0.5: 0.448
* confusion@0.5 (rows=human 0/1, cols=judge 0/1): [[95, 78], [965, 784]]
* kappa@0.5: -0.001
* judge_auc_vs_human: 0.488
* calibrated_verdict_cut: 0.16
* kappa@calibrated_cut: -0.0

## 3. Weekly monitoring

| week | n_reviewed | true_f1 | est_f1 | ci_lo | ci_hi | error_pts | mean_abs_error_pts_repeated | rolling_error_pts | alert_accuracy | alert_drift |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 60 | 0.966 | 0.951 | 0.927 | 0.972 | 1.430 | 0.836 | 1.430 | False | False |
| 2 | 60 | 0.947 | 0.958 | 0.933 | 0.978 | 1.143 | 0.933 | 0.153 | False | False |
| 3 | 60 | 0.961 | 0.948 | 0.914 | 0.972 | 1.281 | 0.868 | 0.514 | False | False |
| 4 | 60 | 0.956 | 0.966 | 0.946 | 0.985 | 0.991 | 0.921 | 0.119 | False | False |
| 5 | 60 | 0.895 | 0.878 | 0.844 | 0.914 | 1.710 | 1.135 | 0.171 | True | True |
| 6 | 60 | 0.875 | 0.871 | 0.831 | 0.903 | 0.394 | 1.205 | 0.537 | True | True |
| 7 | 60 | 0.891 | 0.872 | 0.838 | 0.902 | 1.901 | 1.367 | 0.623 | True | True |
| 8 | 60 | 0.893 | 0.904 | 0.869 | 0.938 | 1.137 | 1.333 | 0.770 | False | True |


Mean |error| over weeks, stratified sampling: **1.07 pts**; simple random sampling: 0.97 pts. Rolling 4-week mean |error|: 0.54 pts. Plot: `monitoring.png`.