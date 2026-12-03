"""Regenerate every figure in the README (assets/*.png).

Usage:
    python scripts/make_figures.py        # IMDB_DIR defaults to /tmp/sentimentscope-data/aclImdb

Needs the unpacked IMDB dataset (run the notebook's unpack cell first) and
the trained checkpoint. Evaluating the 25,000 test reviews takes ~1-2 min on CPU.
"""
import os, sys, json
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(REPO, "assets")
os.makedirs(OUT, exist_ok=True)
sys.path.insert(0, REPO)

# ---- style (reference palette, light mode) ----
POS, NEG = "#257de0", "#f47230"
TXT, TXT2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 11, "axes.edgecolor": "#bdbdbd",
    "axes.labelcolor": TXT2, "xtick.color": TXT2, "ytick.color": TXT2,
    "axes.titlesize": 13, "axes.titleweight": "bold", "axes.titlecolor": TXT,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "figure.dpi": 150, "savefig.bbox": "tight", "savefig.facecolor": "white",
})


def save(fig, name):
    fig.savefig(os.path.join(OUT, name))
    plt.close(fig)
    print("saved", name)


# ---- data ----
D = os.environ.get("IMDB_DIR", "/tmp/sentimentscope-data/aclImdb")  # unpacked by the notebook
def load(split):
    rows = []
    for lab, y in (("pos", 1), ("neg", 0)):
        d = os.path.join(D, split, lab)
        for f in sorted(os.listdir(d)):
            with open(os.path.join(d, f), encoding="utf-8") as fh:
                rows.append((fh.read(), y))
    return pd.DataFrame(rows, columns=["review", "label"])

train_df, test_df = load("train"), load("test")
train_df["n_words"] = train_df.review.str.split().str.len()
test_df["n_words"] = test_df.review.str.split().str.len()

# ================= 1. Dataset overview =================
fig, axes = plt.subplots(1, 2, figsize=(13, 4.2), gridspec_kw={"width_ratios": [1, 2]})
ax = axes[0]
splits = ["Train", "Test"]
neg_c = [int((train_df.label == 0).sum()), int((test_df.label == 0).sum())]
pos_c = [int((train_df.label == 1).sum()), int((test_df.label == 1).sum())]
x = np.arange(2); w = 0.36
b1 = ax.bar(x - w/2 - 0.01, neg_c, w, color=NEG, label="negative (0)")
b2 = ax.bar(x + w/2 + 0.01, pos_c, w, color=POS, label="positive (1)")
for bars in (b1, b2):
    for b in bars:
        ax.text(b.get_x() + b.get_width()/2, b.get_height() + 150, f"{int(b.get_height()):,}",
                ha="center", va="bottom", color=TXT, fontsize=10)
ax.set_xticks(x, splits); ax.set_ylabel("reviews"); ax.set_ylim(0, 15000)
ax.set_title("Perfectly balanced labels"); ax.legend(frameon=False, loc="upper center", ncol=2, fontsize=9)
ax.grid(axis="x", visible=False)

ax = axes[1]
bins = np.arange(0, 1201, 20)
ax.hist(train_df.loc[train_df.label == 0, "n_words"], bins=bins, color=NEG, alpha=0.55, label="negative")
ax.hist(train_df.loc[train_df.label == 1, "n_words"], bins=bins, color=POS, alpha=0.55, label="positive")
med = train_df.n_words.median()
ax.axvline(med, color=TXT, ls="--", lw=1.2)
ax.text(med + 12, ax.get_ylim()[1] * 0.92, f"median {med:.0f} words", color=TXT, fontsize=10)
ax.axvline(100, color=TXT2, ls=":", lw=1.2)
ax.annotate("≈100 words ≈ 128 tokens\n(model input limit)", xy=(100, ax.get_ylim()[1] * 0.6),
            xytext=(420, ax.get_ylim()[1] * 0.6), color=TXT2, fontsize=9.5, va="center",
            arrowprops=dict(arrowstyle="-|>", color=TXT2, lw=1))
ax.set_xlim(0, 1200); ax.set_xlabel("review length (words), train set"); ax.set_ylabel("reviews")
ax.set_title("Long-tailed review lengths, similar for both sentiments"); ax.legend(frameon=False)
fig.suptitle("")
save(fig, "dataset_overview.png")

# ================= 2. Pipeline / architecture diagram =================
fig, ax = plt.subplots(figsize=(15.5, 4.8))
ax.set_xlim(0, 15.5); ax.set_ylim(0, 4.6); ax.axis("off")

def box(x, y, w, h, title, sub, fc="#f4f8fd", ec=POS):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12",
                                fc=fc, ec=ec, lw=1.6))
    ax.text(x + w/2, y + h*0.64, title, ha="center", va="center", fontsize=11, weight="bold", color=TXT)
    ax.text(x + w/2, y + h*0.30, sub, ha="center", va="center", fontsize=8.6, color=TXT2)

def arrow(x1, x2, y=2.3):
    ax.annotate("", xy=(x2, y), xytext=(x1, y),
                arrowprops=dict(arrowstyle="-|>", color="#8a8a8a", lw=1.5))

Y, H = 1.6, 1.4
box(0.1, Y, 2.0, H, "Raw review", '"A moving film\nwith superb acting"', fc="#fafafa", ec="#bdbdbd")
arrow(2.13, 2.45)
box(2.45, Y, 2.2, H, "Tokenizer", "bert-base-uncased\nWordPiece, 128 tokens")
arrow(4.68, 5.0)
box(5.0, Y, 2.2, H, "Embeddings", "token (30,522 × 128)\n+ position (128 × 128)")
arrow(7.23, 7.55)
# transformer stack
ax.add_patch(FancyBboxPatch((7.55, 0.55), 2.7, 3.5, boxstyle="round,pad=0.02,rounding_size=0.12",
                            fc="white", ec=POS, lw=1.6, ls="--"))
ax.text(8.9, 3.75, "Transformer block × 4", ha="center", fontsize=10.5, weight="bold", color=TXT)
for i, (t, s) in enumerate([("LayerNorm → Multi-head", "attention (4 heads × 32)"),
                            ("+ residual", ""),
                            ("LayerNorm → Feed-forward", "128 → 512 → 128 (GELU)"),
                            ("+ residual", "")]):
    yy = 3.25 - i * 0.72
    if s:
        ax.add_patch(FancyBboxPatch((7.7, yy - 0.28), 2.4, 0.58, boxstyle="round,pad=0.01,rounding_size=0.08",
                                    fc="#f4f8fd", ec="#9cc3ef", lw=1))
        ax.text(8.9, yy + 0.08, t, ha="center", fontsize=8.6, color=TXT, weight="bold")
        ax.text(8.9, yy - 0.15, s, ha="center", fontsize=8, color=TXT2)
    else:
        ax.text(8.9, yy, t, ha="center", fontsize=8.4, color=TXT2, style="italic")
arrow(10.28, 10.6)
box(10.6, Y, 2.2, H, "Mean pooling", "average of the 128 token\nvectors → one 128-d vector")
arrow(12.83, 13.15)
box(13.15, Y, 2.2, H, "Classifier head", "Linear(128 → 2)\n→ softmax", fc="#fff6f0", ec=NEG)
ax.text(14.25, 1.15, "P(negative)  P(positive)", ha="center", fontsize=9.5, color=TXT)
ax.text(14.25, 0.8, "0.02           0.98", ha="center", fontsize=9.5, color=POS, weight="bold")
ax.text(7.75, 4.5, "SentimentScope model: 4.7M parameters, trained from scratch",
        ha="center", fontsize=13, weight="bold", color=TXT)
save(fig, "architecture.png")

# ================= 3. Training curves =================
# per-epoch metrics logged by the training loop in SentimentScope.ipynb
hist = {"train_loss": [0.6240, 0.5013, 0.4283, 0.3705, 0.3182],
        "val_loss": [0.5385, 0.4840, 0.4557, 0.4656, 0.4485],
        "val_acc": [72.92, 76.60, 77.76, 79.04, 80.20]}
ep = np.arange(1, 6)
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
ax = axes[0]
ax.plot(ep, hist["train_loss"], "-o", color=POS, lw=2, ms=8, mec="white", mew=2, label="train loss")
ax.plot(ep, hist["val_loss"], "-o", color=NEG, lw=2, ms=8, mec="white", mew=2, label="validation loss")
ax.text(5.08, hist["train_loss"][-1], "train", color=TXT, va="center", fontsize=10)
ax.text(5.08, hist["val_loss"][-1], "validation", color=TXT, va="center", fontsize=10)
ax.set_xticks(ep); ax.set_xlim(0.7, 5.8); ax.set_xlabel("epoch"); ax.set_ylabel("cross-entropy loss")
ax.set_title("Loss per epoch"); ax.legend(frameon=False, loc="upper right")
ax = axes[1]
ax.plot(ep, hist["val_acc"], "-o", color=POS, lw=2, ms=8, mec="white", mew=2, label="validation accuracy")
ax.axhline(75, color=TXT2, ls="--", lw=1.2)
ax.text(3.3, 74.4, "project goal 75%", color=TXT2, fontsize=9.5)
ax.axhline(77.78, color="#00b894", ls=":", lw=1.5)
ax.text(3.3, 77.15, "final test accuracy 77.78%", color=TXT, fontsize=9.5)
for e, a in zip(ep, hist["val_acc"]):
    if e in (1, 5):
        ax.text(e, a + 0.45, f"{a:.1f}%", ha="center", color=TXT, fontsize=10)
ax.set_xticks(ep); ax.set_ylim(70, 82.5); ax.set_xlabel("epoch"); ax.set_ylabel("accuracy (%)")
ax.set_title("Validation accuracy per epoch")
save(fig, "training_curves.png")

# ================= 4. Test-set evaluation =================
from transformers import AutoTokenizer
from sentimentscope import SentimentPredictor
tok = AutoTokenizer.from_pretrained("bert-base-uncased")
pred = SentimentPredictor(os.path.join(REPO, "sentimentscope_model.pt"), tokenizer=tok, device="cpu")
probs = pred.predict_proba(test_df.review.tolist(), batch_size=256).numpy()
p_pos = probs[:, 1]
y = test_df.label.values
yhat = (p_pos >= 0.5).astype(int)
acc = (yhat == y).mean()
print("test accuracy", acc)

cm = np.array([[((y == t) & (yhat == p)).sum() for p in (0, 1)] for t in (0, 1)])
tp, fp, fn = cm[1, 1], cm[0, 1], cm[1, 0]
tn = cm[0, 0]
metrics = {
    "accuracy": acc,
    "precision_pos": tp / (tp + fp), "recall_pos": tp / (tp + fn),
    "precision_neg": tn / (tn + fn), "recall_neg": tn / (tn + fp),
}
metrics["f1_pos"] = 2 * metrics["precision_pos"] * metrics["recall_pos"] / (metrics["precision_pos"] + metrics["recall_pos"])
metrics["f1_neg"] = 2 * metrics["precision_neg"] * metrics["recall_neg"] / (metrics["precision_neg"] + metrics["recall_neg"])

fig, axes = plt.subplots(1, 3, figsize=(18, 4.8), gridspec_kw={"width_ratios": [1, 1.35, 1.35], "wspace": 0.3})
ax = axes[0]
ramp = matplotlib.colors.LinearSegmentedColormap.from_list("blue", ["#eef5fd", "#257de0", "#0b3d7a"])
ax.imshow(cm, cmap=ramp, vmin=0, vmax=12500)
for i in range(2):
    for j in range(2):
        v = cm[i, j]
        ax.text(j, i, f"{v:,}\n{v / cm[i].sum():.1%}", ha="center", va="center", fontsize=12,
                color="white" if v > 6000 else TXT, weight="bold")
ax.set_xticks([0, 1], ["negative", "positive"]); ax.set_yticks([0, 1], ["negative", "positive"])
ax.set_xlabel("predicted"); ax.set_ylabel("actual"); ax.grid(False)
ax.set_title("Confusion matrix (n = 25,000)")
for s in ax.spines.values(): s.set_visible(False)

ax = axes[1]
b = np.linspace(0, 1, 41)
ax.hist(p_pos[y == 0], bins=b, color=NEG, alpha=0.6, label="actually negative")
ax.hist(p_pos[y == 1], bins=b, color=POS, alpha=0.6, label="actually positive")
ax.axvline(0.5, color=TXT, ls="--", lw=1.2); ax.text(0.52, ax.get_ylim()[1] * 0.45, "decision\nthreshold 0.5", fontsize=9, color=TXT)
ax.set_xlabel("predicted P(positive)"); ax.set_ylabel("test reviews")
ax.set_title("Predicted P(positive) by true class"); ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(0.12, 0.98))

ax = axes[2]
conf = np.maximum(p_pos, 1 - p_pos)
edges = [0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.0001]
labels, accs, shares = [], [], []
for lo, hi in zip(edges[:-1], edges[1:]):
    m = (conf >= lo) & (conf < hi)
    labels.append(f"{lo*100:.0f}–{min(hi, 1)*100:.0f}"); accs.append((yhat[m] == y[m]).mean() * 100); shares.append(m.mean() * 100)
bars = ax.bar(range(len(accs)), accs, color=POS, width=0.7)
for i, (a, s) in enumerate(zip(accs, shares)):
    ax.text(i, a + 1, f"{a:.0f}%", ha="center", color=TXT, fontsize=10, weight="bold")
    ax.text(i, 4, f"{s:.0f}% of\nreviews", ha="center", color="white", fontsize=8)
ax.set_xticks(range(len(accs)), labels, fontsize=9); ax.set_ylim(0, 108)
ax.set_xlabel("model confidence (%)"); ax.set_ylabel("accuracy (%)"); ax.grid(axis="x", visible=False)
ax.set_title("Accuracy by model confidence")
save(fig, "test_evaluation.png")

# ================= 5. Accuracy by review length =================
nb = pd.cut(test_df.n_words, [0, 100, 200, 300, 500, 3000], labels=["≤100", "101–200", "201–300", "301–500", ">500"])
g = pd.DataFrame({"bin": nb, "ok": yhat == y}).groupby("bin", observed=True)["ok"].agg(["mean", "size"])
fig, ax = plt.subplots(figsize=(8, 3.8))
ax.bar(range(len(g)), g["mean"] * 100, color=POS, width=0.65)
for i, (m, n) in enumerate(zip(g["mean"], g["size"])):
    ax.text(i, m * 100 + 0.8, f"{m:.1%}", ha="center", color=TXT, fontsize=10, weight="bold")
    ax.text(i, 52, f"n={n:,}", ha="center", color="white", fontsize=9)
ax.axhline(acc * 100, color=TXT2, ls="--", lw=1.1); ax.text(len(g) - 0.5, acc * 100 + 0.6, "overall", ha="right", color=TXT2, fontsize=9)
ax.set_xticks(range(len(g)), g.index); ax.set_ylim(50, 90)
ax.set_xlabel("review length (words)"); ax.set_ylabel("test accuracy (%)"); ax.grid(axis="x", visible=False)
ax.set_title("Long reviews are cut at 128 tokens and lose accuracy")
save(fig, "accuracy_by_length.png")

print(json.dumps({k: round(float(v), 4) for k, v in metrics.items()} | {"confusion_matrix": cm.tolist()}, indent=1))
