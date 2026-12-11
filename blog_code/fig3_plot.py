"""Fig 3: where each embedding's variance goes (eta-squared). Topic = prompt, author = model.
Transformer embeddings: standardised per dimension, as the classifier sees them (fig3_eta.py).
fastText: part 2 notebook (cesare_word_embeddings.ipynb, step 2.3), mean of all tokens, ft-crawl."""

from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker
import pandas as pd
from style import ACCENT, ACCENT_LIGHT, BLANK, FIG_DIR, INK, INK_MUTED, finish

HERE = Path(__file__).resolve().parent
E = pd.read_csv(HERE / "fig3_eta2.csv")
E = E[E.scale == "standardised"].set_index("embedding")
rows = [
    (n, E.loc[n, "prompt"], E.loc[n, "model"], E.loc[n, "model_after_centring"]) for n in E.index
]
rows.append(("fastText, mean of words", 0.658, 0.042, 0.123))
rows.sort(key=lambda r: r[1])  # least topic at the bottom
labels = {"LUSR": "LUSR (style embedder)", "Qwen3-Embedding": "Qwen3-Embedding (semantic)"}

fig, ax = plt.subplots(figsize=(9, 3.4))
for y, (n, p, m, mc) in enumerate(rows):
    ax.barh(y, p, color=ACCENT_LIGHT, height=0.62)
    ax.barh(y, m, left=p, color=ACCENT, height=0.62)
    ax.barh(y, 1 - p - m, left=p + m, color=BLANK, height=0.62)
    ax.text(p / 2, y, f"topic {p:.0%}", ha="center", va="center", fontsize=8.5, color=INK)
    ax.text(
        p + m + 0.012,
        y,
        f"author {m:.0%}",
        ha="left",
        va="center",
        fontsize=8.5,
        color=ACCENT,
        weight="bold",
    )
    ax.text(
        1.03,
        y,
        f"{mc:.0%}",
        ha="left",
        va="center",
        fontsize=9,
        color=ACCENT,
        weight="bold",
        transform=ax.get_yaxis_transform(),
        clip_on=False,
    )
ax.text(
    1.03,
    len(rows) - 0.4,
    "author share\nafter centring",
    ha="left",
    va="bottom",
    fontsize=8.5,
    color=INK_MUTED,
    transform=ax.get_yaxis_transform(),
    clip_on=False,
)
ax.set_yticks(range(len(rows)), [labels.get(r[0], r[0]) for r in rows], color=INK)
ax.set_xlim(0, 1)
ax.set_ylim(-0.6, len(rows) - 0.4)
ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
ax.set_xlabel("Share of the embedding's total variance (η²)")
ax.spines["left"].set_visible(False)
ax.tick_params(axis="y", length=0)

finish(
    fig,
    ax,
    FIG_DIR / "fig3_variance_topic_vs_author.png",
    base=30,
    title="General-purpose embeddings mostly encode the prompt; the author barely shows",
    subtitle="Share of each embedding's variance explained by the prompt (topic) and by the model (author)",
    caption="Figure 3. Variance by topic and author: η² is the share of the variance explained by the group means, "
    "summed over dimensions, on 2,159 training texts and 120 prompts. By chance alone, 120 prompt groups would "
    "explain 5.5% and 18 author groups 0.8%. Pale: everything else (the prompt-author interaction and noise). "
    "Transformer embeddings are standardised per dimension, as the classifier sees them; fastText as in our "
    "part 2 analysis.",
)
