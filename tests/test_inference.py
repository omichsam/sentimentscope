"""Smoke tests for the model and the inference interface.

Run with:  python -m pytest -q
"""
import os

import pytest
import torch

from sentimentscope import DEFAULT_CONFIG, DemoGPT

CHECKPOINT = os.path.join(os.path.dirname(__file__), "..", "sentimentscope_model.pt")


def test_model_output_shape():
    model = DemoGPT(DEFAULT_CONFIG).eval()
    token_ids = torch.randint(0, DEFAULT_CONFIG["vocabulary_size"], (4, DEFAULT_CONFIG["context_size"]))
    logits = model(token_ids)
    assert logits.shape == (4, DEFAULT_CONFIG["num_classes"])


def test_probabilities_sum_to_one():
    model = DemoGPT(DEFAULT_CONFIG).eval()
    token_ids = torch.randint(0, DEFAULT_CONFIG["vocabulary_size"], (3, 16))
    probs = model.predict_proba(token_ids)
    assert torch.allclose(probs.sum(dim=-1), torch.ones(3))


def test_checkpoint_loads():
    checkpoint = torch.load(CHECKPOINT, map_location="cpu")
    model = DemoGPT(checkpoint["config"])
    model.load_state_dict(checkpoint["model_state_dict"])


def test_predictor_on_clear_reviews():
    pytest.importorskip("transformers")
    from sentimentscope import SentimentPredictor

    try:
        predictor = SentimentPredictor(CHECKPOINT, device="cpu")
    except OSError:
        pytest.skip("bert-base-uncased tokenizer not available offline")
    results = predictor.predict([
        "A brilliant, moving film with superb acting.",
        "This was the worst movie I have ever seen. Awful.",
    ])
    assert [r["label"] for r in results] == ["positive", "negative"]
    assert all(0.5 <= r["confidence"] <= 1.0 for r in results)
