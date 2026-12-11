"""Fig 2: where each embedding's variance goes (eta-squared). Topic = prompt, author = model.
Transformer embeddings: standardised per dimension, as the classifier sees them (fig2_eta.py).
fastText: part 2 notebook (cesare_word_embeddings.ipynb, step 2.3), mean of all tokens, ft-crawl."""
import pandas as pd, matplotlib
from pathlib import Path
matplotlib.use("Agg"); import matplotlib.pyplot as plt
HERE = Path(__file__).resolve().parent
INK, INK2, BASE = "#0b0b0b", "#52514e", "#c3c2b7"; TOPIC, AUTH, REST = "#c9b48a", "#2a78d6", "#ecebe6"
plt.rcParams.update({"font.family": "sans-serif", "font.size": 13, "text.color": INK, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.edgecolor": BASE, "savefig.facecolor": "white"})
E = pd.read_csv(HERE / "fig2_eta2.csv"); E = E[E.scale == "standardised"].set_index("embedding")
rows = [(n, E.loc[n, "prompt"], E.loc[n, "model"], E.loc[n, "model_after_centring"]) for n in E.index]
rows.append(("fastText, mean of words", 0.658, 0.042, 0.123))
rows.sort(key=lambda r: r[1])  # least topic at the bottom after inversion below
labels = {"LUSR": "LUSR (style embedder)", "Qwen3-Embedding": "Qwen3-Embedding (semantic)"}
fig, ax = plt.subplots(figsize=(12, 5.4))
for y, (n, p, m, mc) in enumerate(rows):
    ax.barh(y, p, color=TOPIC, height=0.62); ax.barh(y, m, left=p, color=AUTH, height=0.62)
    ax.barh(y, 1 - p - m, left=p + m, color=REST, height=0.62)
    ax.text(p / 2, y, f"topic {p:.0%}", ha="center", va="center", fontsize=12.5, color=INK, weight="bold")
    ax.text(p + m + 0.012, y, f"author {m:.0%}", ha="left", va="center", fontsize=12.5, color=AUTH, weight="bold")
    ax.text(1.03, y, f"{mc:.0%}", ha="left", va="center", fontsize=13, color=AUTH, weight="bold",
            transform=ax.get_yaxis_transform(), clip_on=False)
ax.text(1.03, len(rows) - 0.35, "author share\nafter centring", ha="left", va="bottom", fontsize=11.5, color=INK2,
        transform=ax.get_yaxis_transform(), clip_on=False)
ax.set_yticks(range(len(rows))); ax.set_yticklabels([labels.get(r[0], r[0]) for r in rows], fontsize=13)
ax.set_xlim(0, 1); ax.set_ylim(-0.6, len(rows) - 0.4)
ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
ax.set_xlabel("Share of the embedding's total variance (η²)")
for s in ("top", "right", "left"): ax.spines[s].set_visible(False)
ax.tick_params(axis="y", length=0)
fig.suptitle("General-purpose embeddings mostly encode the prompt; the author barely shows",
             x=0.02, ha="left", fontsize=17, weight="bold")
fig.text(0.02, 0.015, "η²: share of the variance explained by the group means, summed over dimensions. 2,159 training texts, 120 prompts. "
         "By chance alone, 120 prompt groups\nwould explain 5.5% "
         "and 18 author groups 0.8%. Grey: everything else (the prompt-author interaction and noise).\nTransformer embeddings are "
         "standardised per dimension, as the classifier sees them; fastText as in our part 2 analysis.", fontsize=10.5, color=INK2)
fig.tight_layout(rect=(0, 0.1, 0.9, 0.93)); fig.savefig(HERE / "fig2_variance_topic_vs_author.png", dpi=200)
