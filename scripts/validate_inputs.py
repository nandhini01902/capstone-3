"""Validate Capstone 3 JSONL data, visit-review CSV, or weekly monitoring CSV."""
from __future__ import annotations
import argparse, json
from pathlib import Path
import pandas as pd


def validate_jsonl(path: Path) -> None:
    count = 0
    with path.open(encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as e:
                raise SystemExit(f"{path}:{line_no}: invalid JSON: {e}")
            missing = {"doc_id", "pages", "visit_ids"} - row.keys()
            if missing:
                raise SystemExit(f"{path}:{line_no}: missing keys {sorted(missing)}")
            if not isinstance(row["pages"], list) or not isinstance(row["visit_ids"], list):
                raise SystemExit(f"{path}:{line_no}: pages and visit_ids must be lists")
            if len(row["pages"]) != len(row["visit_ids"]) or len(row["pages"]) < 2:
                raise SystemExit(f"{path}:{line_no}: need >=2 pages and one visit_id per page")
            ids = row["visit_ids"]
            # A visit ID may not reappear after a different visit starts.
            closed = set()
            previous = ids[0]
            for value in ids[1:]:
                if value != previous:
                    closed.add(previous)
                    if value in closed:
                        raise SystemExit(f"{path}:{line_no}: visit_ids must form contiguous visits")
                    previous = value
            count += 1
    if not count:
        raise SystemExit(f"{path}: no records found")
    print(f"OK: {count} labeled documents validated in {path}")


def validate_review(path: Path) -> None:
    df = pd.read_csv(path)
    required = {"doc_id", "start", "end", "human_valid"}
    missing = required - set(df.columns)
    if missing:
        raise SystemExit(f"{path}: missing columns {sorted(missing)}")
    labels = pd.to_numeric(df["human_valid"], errors="coerce").dropna()
    if not labels.isin([0, 1]).all():
        raise SystemExit("human_valid must contain only 0, 1, or blank")
    if labels.empty:
        raise SystemExit("No human_valid labels have been filled in")
    if df[["doc_id", "start", "end"]].isna().any().any():
        raise SystemExit("doc_id/start/end cannot be blank")
    print(f"OK: {len(labels)} human-reviewed visits validated in {path}")


def validate_weekly(path: Path) -> None:
    df = pd.read_csv(path)
    required = {"week", "doc_id", "tp", "fp", "fn", "stratum", "weight"}
    missing = required - set(df.columns)
    if missing:
        raise SystemExit(f"{path}: missing columns {sorted(missing)}")
    for c in ("tp", "fp", "fn", "weight"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
        if df[c].isna().any() or (df[c] < 0).any():
            raise SystemExit(f"{c} must contain non-negative numeric values")
    if (df["weight"] <= 0).any():
        raise SystemExit("weight must be greater than zero")
    print(f"OK: {len(df)} reviewed documents across {df['week'].nunique()} weeks validated in {path}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("kind", choices=["jsonl", "review", "weekly"])
    p.add_argument("path", type=Path)
    a = p.parse_args()
    if not a.path.exists():
        raise SystemExit(f"File not found: {a.path}")
    {"jsonl": validate_jsonl, "review": validate_review, "weekly": validate_weekly}[a.kind](a.path)
