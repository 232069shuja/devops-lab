"""Optional BERT engine. Loaded only if weights are present and torch/transformers import.

Weights (about 420 MB) are not stored in git. Put the fine-tuned model directory (the one written
by research/train_bert.py: config.json, model.safetensors, tokenizer files) at ml-service/models/bert/,
or point BERT_DIR at it, then: pip install -r requirements-bert.txt
"""
import os
from pathlib import Path

DEFAULT_DIR = Path(__file__).resolve().parent / "models" / "bert"
MAX_LEN = 128


class BertEngine:
    def __init__(self, directory: Path):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self._torch = torch
        self.tok = AutoTokenizer.from_pretrained(directory)
        self.model = AutoModelForSequenceClassification.from_pretrained(directory).eval()
        self.threshold = 0.5

    def predict_many(self, texts):
        torch = self._torch
        with torch.no_grad():
            enc = self.tok(list(texts), truncation=True, max_length=MAX_LEN, padding=True, return_tensors="pt")
            probs = torch.sigmoid(self.model(**enc).logits.squeeze(-1))
        return [float(p) for p in probs.reshape(-1)]


def try_load():
    """Return (engine | None, reason). Never raises: BERT is optional."""
    directory = Path(os.environ.get("BERT_DIR", DEFAULT_DIR))
    if not (directory / "config.json").exists():
        return None, f"no weights at {directory}"
    try:
        return BertEngine(directory), "ok"
    except Exception as exc:  # missing torch/transformers, corrupt weights...
        return None, f"could not load: {type(exc).__name__}: {exc}"
