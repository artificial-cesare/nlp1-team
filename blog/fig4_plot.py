"""Fig 6: balanced accuracy against the number of same-prompt texts available to centre a test text."""

from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker
import pandas as pd
from style import ACCENT, DASH, INK_MUTED, RAW, RULE, finish

HERE = Path(__file__).resolve().parent
D = pd.read_csv(HERE / "fig4_texts_per_prompt.csv")
per_fold = D.groupby(["m", "fold"])["centred"].mean().unstack()
c_mean, c_lo, c_hi = per_fold.mean(axis=1), per_fold.min(axis=1), per_fold.max(axis=1)
raw = D.groupby("fold")["raw"].first()
M = c_mean.index.to_numpy()

fig, ax = plt.subplots(figsize=(9, 4.8))
ax.axvspan(0.6, 2.4, color="#f2f2f2", lw=0, zorder=0)
ax.text(
    0.7,
    0.535,
    "Hidden Kaggle test?\nForum reports 1–2 texts\nper prompt (unconfirmed)",
    fontsize=8.5,
    color=INK_MUTED,
    va="top",
)
ax.fill_between([0.6, 18.4], raw.min(), raw.max(), color=RAW, alpha=0.2, lw=0)
ax.axhline(raw.mean(), color=RAW, lw=1.6, ls=DASH)
ax.text(
    18.3,
    raw.mean() - 0.022,
    f"raw embedding, no centring: {raw.mean():.1%}",
    ha="right",
    fontsize=9,
    color=INK_MUTED,
)
ax.fill_between(M, c_lo, c_hi, color=ACCENT, alpha=0.15, lw=0)
ax.plot(M, c_mean, "-o", color=ACCENT, lw=2, ms=6.5, markeredgecolor="white", markeredgewidth=1.2)
for m in (1, 2, 3, 18):
    ax.annotate(
        f"{c_mean[m]:.1%}",
        (m, c_mean[m]),
        xytext=(0, 9) if m == 18 else (7, -13),
        textcoords="offset points",
        fontsize=8.5,
        color=ACCENT,
        weight="bold",
        ha="right" if m == 18 else "left",
    )
ax.text(9.2, c_mean[9] + 0.03, "prompt-centred", color=ACCENT, fontsize=9.5, weight="bold")
ax.axhline(1 / 18, color=RULE, lw=0.8, ls=DASH, zorder=0)
ax.text(18.3, 1 / 18 + 0.008, "chance", ha="right", fontsize=8, color=INK_MUTED)
ax.set_xticks(M)
ax.set_xlim(0.6, 18.4)
ax.set_ylim(0, 0.56)
ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
ax.set_xlabel("Texts per prompt available at test time (the text itself + its same-prompt mates)")
ax.set_ylabel("Balanced accuracy")

finish(
    fig,
    ax,
    HERE / "fig4_texts_per_prompt.png",
    base=12,
    title="Centring only pays off with at least 3 texts per prompt",
    subtitle="Balanced accuracy when each test text is centred with the mean of itself and m−1 same-prompt texts",
    caption="Figure 6. Texts per prompt: Qwen3-0.6B-Base layer 14, logistic regression trained on fully centred "
    "folds; the m−1 same-prompt texts are drawn at random 3 times. Mean over the 5 prompt-grouped folds of "
    "CV repeat 0; bands show the fold range. With 1 text, centring leaves a zero vector.",
)
print(c_mean.round(3).to_dict(), raw.mean().round(3))
