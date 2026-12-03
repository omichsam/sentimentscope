"""SentimentScope: a from-scratch transformer for IMDB sentiment classification."""
from .inference import LABELS, SentimentPredictor
from .model import DEFAULT_CONFIG, MAX_LENGTH, DemoGPT

__all__ = ["DemoGPT", "SentimentPredictor", "DEFAULT_CONFIG", "MAX_LENGTH", "LABELS"]
__version__ = "1.0.0"
