"""Central configuration: targets from the capstone brief, paths, LLM settings."""
import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"

# --- Targets taken verbatim from the assignment -----------------------------
# (metric name, target value, direction)  direction: ">=" or "<="
BOUNDARY_TARGETS = {
    "boundary_f1_exact": (0.90, ">="),
    "boundary_f1_pm1": (0.95, ">="),
    "pk": (0.10, "<="),
    "windowdiff": (0.12, "<="),
    "pairwise_f1": (0.92, ">="),
    "ari": (0.90, ">="),
    "visit_exact_match": (0.80, ">="),
}
VALIDATION_TARGETS = {
    "error_catch_rate": (0.85, ">="),
    "false_flag_rate": (0.10, "<="),
    "judge_human_kappa": (0.70, ">="),
    "monitoring_error_pts": (3.0, "<="),
}


def meets(value: float, target: float, direction: str) -> bool:
    return value >= target if direction == ">=" else value <= target


@dataclass
class LLMConfig:
    # Any Claude model id works here. Override with env var CAPSTONE_LLM_MODEL.
    model: str = os.environ.get("CAPSTONE_LLM_MODEL", "claude-haiku-5-5")
    # USD per 1M tokens. LEFT AT 0 ON PURPOSE: look up current pricing for your
    # model and export CAPSTONE_PRICE_IN / CAPSTONE_PRICE_OUT to get cost numbers.
    price_in_per_m: float = float(os.environ.get("CAPSTONE_PRICE_IN", 0.0))
    price_out_per_m: float = float(os.environ.get("CAPSTONE_PRICE_OUT", 0.0))
    max_workers: int = int(os.environ.get("CAPSTONE_LLM_WORKERS", "1"))
    chars_per_page_head: int = 700
    chars_per_page_tail: int = 250

@dataclass
class Config:
    seed: int = 42
    n_docs: int = 1500
    embedder: str = "auto"          # auto | sbert | tfidf
    sbert_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    cross_encoder: bool = False     # fine-tune a cross-encoder (needs torch + HF download)
    ce_base_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    ce_epochs: int = 2
    ce_batch_size: int = 16
    ce_max_len: int = 384
    llm: str = "mock"               # mock | ollama | anthropic | off
    llm_max_docs: int = 100         # cap LLM cost: only the first N test docs
    judge_max_visits: int = 600     # cap judge cost
    split: tuple = (0.50, 0.10, 0.20, 0.20)  # train / val / calibration / test
    llm_cfg: LLMConfig = field(default_factory=LLMConfig)
