"""Weekly monitoring from REAL reviewer output (no simulation).

Input CSV (one row per human-reviewed document), columns:
    week, doc_id, tp, fp, fn, stratum, weight
tp/fp/fn = exact-boundary counts of the model's prediction vs the reviewer's corrected boundaries.
stratum/weight = how the document was sampled (weight = N_stratum / n_sampled_in_stratum that
week; use stratum="all" and weight = N/n for simple random sampling).

    python -m capstone3.monitor_csv reviewed.csv --target 0.90 --out results/real_monitoring.csv
"""
import argparse

import pandas as pd

from .monitoring import bootstrap_ci, estimate_f1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--target", type=float, default=0.90)
    ap.add_argument("--out", default="results/real_monitoring.csv")
    a = ap.parse_args()
    df = pd.read_csv(a.csv)
    rows = []
    for w, g in df.groupby("week"):
        lo, hi = bootstrap_ci(g)
        est = estimate_f1(g)
        rows.append({"week": w, "n_reviewed": len(g), "est_f1": est, "ci_lo": lo, "ci_hi": hi,
                     "alert_accuracy": bool(hi < a.target)})
    out = pd.DataFrame(rows)
    out.to_csv(a.out, index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
