# SentimentScope 🎬

**Movie review sentiment analysis with a transformer built and trained from scratch in PyTorch.**

[![tests](https://github.com/omichsam/sentimentscope/actions/workflows/tests.yml/badge.svg)](https://github.com/omichsam/sentimentscope/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/python-3.10-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.3-ee4c2c)
![Test accuracy](https://img.shields.io/badge/IMDB%20test%20accuracy-77.78%25-success)

SentimentScope classifies IMDB movie reviews as **positive** or **negative**. It takes a GPT-style transformer, usually used to generate text one token at a time, and adapts it for classification: it pools the outputs of all tokens into one vector and adds a 2-class head. No pre-trained weights are used. Only the `bert-base-uncased` tokenizer is borrowed.

Built as the *SentimentScope* project of Udacity's transformers course (CineScope recommendation scenario).

| | |
|---|---|
| **Test accuracy** | **77.78%** on the 25,000-review IMDB test set (goal: > 75%) |
| **Model size** | 4.7M parameters · 4 transformer blocks · 4 attention heads |
| **Input** | `bert-base-uncased` subword tokens, padded or truncated to 128 |
| **Training** | 5 epochs · AdamW · lr 3e-4 · batch size 32 |

---

## Contents

- [How it works](#how-it-works)
- [The data](#the-data)
- [Training](#training)
- [Results](#results)
- [Try it](#try-it)
- [Project structure](#project-structure)
- [Reproduce the training](#reproduce-the-training)
- [Limitations and next steps](#limitations-and-next-steps)

---

## How it works

![SentimentScope architecture](assets/architecture.png)

1. **Tokenize.** The review is split into WordPiece subwords with the `bert-base-uncased` tokenizer (for example, "transformers" becomes `trans` + `##formers`). The result is padded or truncated to 128 token IDs.
2. **Embed.** Each token ID becomes a 128-dimensional vector, and a learned position embedding is added so the model knows word order.
3. **Transform.** Four transformer blocks (pre-LayerNorm, multi-head self-attention and a feed-forward network, each with a residual connection) let every token gather context from the others.
4. **Pool.** The 128 token vectors are averaged into **one vector that represents the whole review**. This is the key change from a generation model, which would read only the last token's output.
5. **Classify.** `Linear(128 → 2)` gives one logit per class, and softmax turns them into probabilities.

**From generation to classification.** These are the changes from a text-generation transformer:

| | Generation | SentimentScope (classification) |
|---|---|---|
| Data | One text stream cut into overlapping windows | One review = one example with one label |
| Tokens | Character-level | Subword (`bert-base-uncased`) |
| Output | Next-token prediction from the last position | Mean-pooled vector → 2 class logits |
| Training | Random sampling for N steps | Epochs (full passes), shuffled by `DataLoader` |

---

## The data

The [IMDB Large Movie Review Dataset](https://ai.stanford.edu/~amaas/data/sentiment/) has 25,000 training and 25,000 test reviews. The training set is split 90/10 into **22,500 training** and **2,500 validation** reviews, shuffled with a fixed seed.

![Dataset overview](assets/dataset_overview.png)

- **Balanced classes.** Exactly 12,500 positive and 12,500 negative reviews in each split, so accuracy is a fair metric and guessing scores 50%.
- **Long-tailed lengths.** The median review is 174 words, and some exceed 2,000. Length looks the same for both classes, so it gives the model no shortcut.
- **Truncation matters.** 128 tokens cover about 100 words, so most reviews are cut short. This turns out to be the model's biggest limitation (see [Results](#results)).

---

## Training

![Training curves](assets/training_curves.png)

| Epoch | Train loss | Validation loss | Validation accuracy |
|:---:|:---:|:---:|:---:|
| 1 | 0.624 | 0.539 | 72.92% |
| 2 | 0.501 | 0.484 | 76.60% |
| 3 | 0.428 | 0.456 | 77.76% |
| 4 | 0.371 | 0.466 | 79.04% |
| 5 | 0.318 | 0.449 | **80.20%** |

Validation accuracy rises every epoch. Training loss keeps falling, but validation loss levels off around 0.45 after epoch 3. That widening gap is the first sign of overfitting, so training longer without more regularization would add little.

---

## Results

### Test set (25,000 unseen reviews)

| Class | Precision | Recall | F1 |
|---|:---:|:---:|:---:|
| negative | 0.770 | 0.791 | 0.781 |
| positive | 0.786 | 0.764 | 0.775 |
| **accuracy** | | | **0.778** |

![Test evaluation](assets/test_evaluation.png)

- **Errors are balanced** between the two classes (2,607 false positives, 2,947 false negatives), so the model isn't biased toward one label.
- **Most predictions are confident:** 35% of reviews get more than 95% confidence, and those are **94% accurate**.
- **The confidence score is useful.** Accuracy rises steadily with confidence, from 53% for near-coin-flip predictions to 94%. A downstream system could flag low-confidence reviews for a human or a bigger model.

### Where it struggles: long reviews

![Accuracy by review length](assets/accuracy_by_length.png)

Accuracy drops from **83.8%** on short reviews to **68.3%** on reviews over 500 words. Those reviews are truncated to their first ~100 words, and the verdict often comes at the end ("…but in the end, I loved it").

### Example predictions

Real outputs from the trained checkpoint:

| Review | Prediction | P(positive) |
|---|---|:---:|
| "A brilliant, moving film with superb acting." | ✅ positive | 0.998 |
| "Great cast, beautiful photography and a soundtrack I keep listening to." | ✅ positive | 0.985 |
| "This was the worst movie I have ever seen. Awful." | ✅ negative | 0.001 |
| "The plot was predictable, and the acting was subpar. A waste of time." | ✅ negative | 0.008 |
| "I wanted to like it, but the script was a mess and I nearly fell asleep." | ✅ negative | 0.295 |
| "An absolute masterpiece, I loved every minute of it." | ❌ negative | 0.394 |
| "It had some good moments, but overall I found it rather forgettable." | ❌ positive | 0.409 |

The two errors show what a small model trained from scratch can't do. "Absolute" usually appears in negative reviews ("absolute waste", "absolute garbage"), which outweighs "masterpiece" in a very short text. Mixed reviews ("good moments, *but*… forgettable") need an understanding of contrast that word-level patterns miss. Both errors come with low confidence (around 60%), which the confidence chart above would flag.

---

## Try it

### Command line

```bash
python predict.py "A brilliant, moving film with superb acting." "Two hours of dull, predictable nonsense."
```

```
positive   99.8%  pos [####################]  A brilliant, moving film with superb acting.
negative   99.9%  pos [                    ]  Two hours of dull, predictable nonsense.
```

Other inputs: `--file reviews.txt` (one review per line), piped stdin, and `--json` for machine-readable output.

### Python

```python
from sentimentscope import SentimentPredictor

predictor = SentimentPredictor("sentimentscope_model.pt")
predictor.predict([
    "Great cast, beautiful photography and a soundtrack I keep listening to.",
    "I wanted to like it, but the script was a mess and I nearly fell asleep.",
])
# [{'label': 'positive', 'confidence': 0.9853, 'p_negative': 0.0147, 'p_positive': 0.9853},
#  {'label': 'negative', 'confidence': 0.7051, 'p_negative': 0.7051, 'p_positive': 0.2949}]
```

`predict_proba(texts)` returns the raw `(N, 2)` probability tensor for batch work.

### Setup

```bash
git clone https://github.com/omichsam/sentimentscope.git
cd sentimentscope
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m pytest -q                                   # optional: run the tests
```

The tokenizer is downloaded from the Hugging Face Hub on first use.

---

## Project structure

```
sentimentscope/
├── SentimentScope.ipynb        # the full project: data → EDA → model → training → evaluation
├── sentimentscope_model.pt     # trained checkpoint (weights + config), 77.78% test accuracy
├── sentimentscope/             # reusable package
│   ├── model.py                #   transformer classes (same as the notebook)
│   └── inference.py            #   SentimentPredictor: load checkpoint, classify batches
├── predict.py                  # command-line interface
├── tests/test_inference.py     # model shape, probabilities, checkpoint and prediction tests
├── scripts/make_figures.py     # regenerates every figure in this README
├── assets/                     # README figures
├── .github/workflows/tests.yml # CI: runs the tests on every push
└── requirements.txt
```

---

## Reproduce the training

1. Download [`aclImdb_v1.tar.gz`](https://ai.stanford.edu/~amaas/data/sentiment/aclImdb_v1.tar.gz) and put it next to the notebook. The notebook unpacks it to `/tmp/sentimentscope-data`, outside the project, so the ~100,000 review files never get committed.
2. Install the requirements plus Jupyter: `pip install -r requirements.txt jupyter`.
3. Run `SentimentScope.ipynb` top to bottom. On a GPU training takes a few minutes; on a 2-core CPU it took about 30 minutes.
4. Optionally, regenerate the figures with `python scripts/make_figures.py`.

Expect roughly 76–80% test accuracy on a rerun, since random initialization and GPU non-determinism shift the result by a point or two.

---

## Limitations and next steps

| Limitation | Effect | Fix |
|---|---|---|
| Input cut at 128 tokens | Long reviews lose the verdict (68% accuracy on >500 words) | `MAX_LENGTH` 256–512, or classify chunks and average |
| Causal attention mask (kept from the generation model) | Early tokens can't see later context | Bidirectional attention, as in an encoder |
| `[PAD]` tokens included in mean pooling | Short reviews get diluted | Pass an attention mask and pool only real tokens |
| No pre-training | Misses idioms, irony and contrast | Fine-tune pre-trained `bert-base-uncased`, typically ~93% on IMDB |
| Constant learning rate, no early stopping | Mild overfitting after epoch 3 | Warm-up plus cosine decay, more dropout, early stopping on validation loss |

---

## Acknowledgements

- [Udacity](https://www.udacity.com/) for the project and starter notebook ([starter repo](https://github.com/udacity/cd13905-transformers-project-starter))
- Maas et al. (2011), *Learning Word Vectors for Sentiment Analysis*, for the [IMDB dataset](https://ai.stanford.edu/~amaas/data/sentiment/)
- Hugging Face for the `bert-base-uncased` tokenizer
