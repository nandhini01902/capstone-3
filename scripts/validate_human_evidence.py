"""Validate genuine human-review evidence before accepting kappa or monitoring claims."""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def validate_review_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    required = {"doc_id", "start", "end", "human_valid"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"missing required human-review columns: {sorted(missing)}")
    df = df.dropna(subset=["human_valid"])
    if len(df) < 100:
        raise ValueError("at least 100 independently reviewed visit records are required")
    vals = set(df["human_valid"].astype(int).unique())
    if vals != {0, 1}:
        raise ValueError("human_valid must contain both 0 and 1")
    if "reviewer_id" in df.columns and df["reviewer_id"].nunique() < 2:
        raise ValueError("at least two independent reviewers or an adjudication workflow are required")
    duplicates = df.duplicated(["doc_id", "start", "end"], keep=False)
    if duplicates.any():
        raise ValueError("duplicate visit annotations found; use adjudicated one-row-per-visit evidence")
    return df


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("human_csv", type=Path)
    args = parser.parse_args()
    df = validate_review_csv(args.human_csv)
    print(f"VALID: {len(df)} human-reviewed visits, valid={int(df.human_valid.sum())}, invalid={int((1-df.human_valid).sum())}")


if __name__ == "__main__":
    main()
