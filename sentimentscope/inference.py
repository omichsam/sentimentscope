"""Load a trained SentimentScope checkpoint and classify raw review texts."""
from __future__ import annotations

from typing import Iterable

import torch
from transformers import AutoTokenizer

from .model import MAX_LENGTH, DemoGPT

LABELS = {0: "negative", 1: "positive"}


class SentimentPredictor:
    """Batch inference on raw text with a saved SentimentScope checkpoint.

    Example:
        >>> predictor = SentimentPredictor("sentimentscope_model.pt")
        >>> predictor.predict(["A wonderful film.", "Two hours wasted."])
        [{'label': 'positive', ...}, {'label': 'negative', ...}]
    """

    def __init__(self, checkpoint_path: str, tokenizer=None, device: str | None = None,
                 max_length: int = MAX_LENGTH):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        self.config = checkpoint["config"]
        self.model = DemoGPT(self.config).to(self.device)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.eval()
        self.tokenizer = tokenizer or AutoTokenizer.from_pretrained("bert-base-uncased")
        self.max_length = max_length

    @torch.no_grad()
    def predict_proba(self, texts: Iterable[str], batch_size: int = 64) -> torch.Tensor:
        """Return a (N, 2) tensor of [P(negative), P(positive)] for each text."""
        texts = list(texts)
        out = []
        for i in range(0, len(texts), batch_size):
            enc = self.tokenizer(texts[i:i + batch_size], truncation=True, padding="max_length",
                                 max_length=self.max_length, return_tensors="pt")
            out.append(self.model.predict_proba(enc["input_ids"].to(self.device)).cpu())
        return torch.cat(out) if out else torch.empty(0, 2)

    def predict(self, texts: Iterable[str], batch_size: int = 64) -> list[dict]:
        """Return one dict per text: predicted label, confidence and class probabilities."""
        results = []
        for p in self.predict_proba(texts, batch_size):
            pred = int(p.argmax())
            results.append({
                "label": LABELS[pred],
                "confidence": round(float(p[pred]), 4),
                "p_negative": round(float(p[0]), 4),
                "p_positive": round(float(p[1]), 4),
            })
        return results
