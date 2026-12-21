"""Run this FIRST on your own machine. It checks every optional component the capstone needs
and tells you exactly which one is missing (embedding model, cross-encoder base, API key)."""
import os
import sys

ok = True


def check(name, fn):
    global ok
    try:
        print(f"[ OK ] {name}: {fn()}")
    except Exception as e:  # noqa: BLE001
        ok = False
        print(f"[FAIL] {name}: {type(e).__name__}: {str(e)[:200]}")


def sbert():
    from sentence_transformers import SentenceTransformer
    m = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    return f"embedding dim {m.encode(['hello']).shape[1]}"


def ce():
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    name = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    AutoTokenizer.from_pretrained(name)
    AutoModelForSequenceClassification.from_pretrained(name, num_labels=2, ignore_mismatched_sizes=True)
    import torch
    return f"loaded {name}; cuda={torch.cuda.is_available()}"


def llm():
    import anthropic
    if not os.environ.get("ANTHROPIC_API_KEY"):
        raise RuntimeError("ANTHROPIC_API_KEY not set")
    c = anthropic.Anthropic()
    model = os.environ.get("CAPSTONE_LLM_MODEL", "claude-haiku-5-5")
    r = c.messages.create(model=model, max_tokens=10, messages=[{"role": "user", "content": "say ok"}])
    return f"{model} replied {r.content[0].text!r}"


check("xgboost", lambda: __import__("xgboost").__version__)
check("sentence-transformers + MiniLM download", sbert)
check("cross-encoder base model download", ce)
check("Anthropic API", llm)
sys.exit(0 if ok else 1)
