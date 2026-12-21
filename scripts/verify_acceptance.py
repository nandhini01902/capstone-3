"""Print the assignment target status from a metrics.json file."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


BOUNDARY = {
    "boundary_f1_exact": (0.90, ">="),
    "boundary_f1_pm1": (0.95, ">="),
    "pk": (0.10, "<="),
    "windowdiff": (0.12, "<="),
    "pairwise_f1": (0.92, ">="),
    "ari": (0.90, ">="),
    "visit_exact_match": (0.80, ">="),
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("metrics", type=Path)
    args = parser.parse_args()
    data = json.loads(args.metrics.read_text(encoding="utf-8"))
    xgb = data["boundary_models"]["xgboost"]
    print("Synthetic/Held-out XGBoost acceptance:")
    for name, (target, direction) in BOUNDARY.items():
        value = float(xgb[name])
        met = value >= target if direction == ">=" else value <= target
        print(f"{name}: {value:.4f} target {direction} {target:.2f} {'PASS' if met else 'FAIL'}")
    validation = data["validation"]
    print("Validation evidence:")
    print(json.dumps(validation, indent=2))


if __name__ == "__main__":
    main()
