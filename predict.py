#!/usr/bin/env python3
"""Classify movie reviews from the command line.

Examples:
    python predict.py "An absolute masterpiece." "A complete waste of time."
    python predict.py --file reviews.txt          # one review per line
    echo "Loved every minute of it" | python predict.py
"""
import argparse
import json
import sys

from sentimentscope import SentimentPredictor


def main() -> None:
    parser = argparse.ArgumentParser(description="SentimentScope review classifier")
    parser.add_argument("reviews", nargs="*", help="review texts to classify")
    parser.add_argument("--file", help="text file with one review per line")
    parser.add_argument("--checkpoint", default="sentimentscope_model.pt", help="path to the model checkpoint")
    parser.add_argument("--json", action="store_true", help="print results as JSON")
    args = parser.parse_args()

    texts = list(args.reviews)
    if args.file:
        with open(args.file, encoding="utf-8") as f:
            texts += [line.strip() for line in f if line.strip()]
    if not texts and not sys.stdin.isatty():
        texts += [line.strip() for line in sys.stdin if line.strip()]
    if not texts:
        parser.error("give at least one review (as arguments, --file, or stdin)")

    results = SentimentPredictor(args.checkpoint).predict(texts)

    if args.json:
        print(json.dumps([{"review": t, **r} for t, r in zip(texts, results)], indent=2))
        return
    for text, r in zip(texts, results):
        bar = "#" * round(r["p_positive"] * 20)
        print(f"{r['label']:>8}  {r['confidence']:6.1%}  pos [{bar:<20}]  {text[:70]}")


if __name__ == "__main__":
    main()
