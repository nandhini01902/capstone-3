"""Build a TINY, randomly initialised BERT cross-encoder (+ tokenizer) from the synthetic corpus.

Purpose: smoke-test the cross-encoder training/inference code path with NO internet and no
Hugging Face download (CI, sandboxes). It is NOT a pretrained model, so its accuracy is not
representative. For real results use the default pretrained base (--ce-model is left at its
default, cross-encoder/ms-marco-MiniLM-L-6-v2, or any other HF model id).

    python scripts/make_tiny_cross_encoder.py data/synthetic.jsonl models/tiny_ce
    python -m capstone3.run_all --cross-encoder --ce-model models/tiny_ce --ce-epochs 3
"""
import json
import sys
from pathlib import Path

from tokenizers import BertWordPieceTokenizer
from transformers import BertConfig, BertForSequenceClassification, BertTokenizerFast

src, out = Path(sys.argv[1]), Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
texts = []
for line in src.read_text().splitlines()[:600]:
    texts += json.loads(line)["pages"]
(out / "corpus.txt").write_text("\n".join(texts))
wp = BertWordPieceTokenizer(lowercase=True)
wp.train([str(out / "corpus.txt")], vocab_size=4000, min_frequency=2)
wp.save_model(str(out))
tok = BertTokenizerFast(vocab_file=str(out / "vocab.txt"), do_lower_case=True)
tok.save_pretrained(out)
cfg = BertConfig(vocab_size=tok.vocab_size, hidden_size=128, num_hidden_layers=2, num_attention_heads=4,
                 intermediate_size=256, max_position_embeddings=512, num_labels=2)
BertForSequenceClassification(cfg).save_pretrained(out)
print("tiny cross-encoder written to", out)
