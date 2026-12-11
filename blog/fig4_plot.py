import numpy as np, pandas as pd, matplotlib
from pathlib import Path
HERE = Path(__file__).resolve().parent
matplotlib.use("Agg"); import matplotlib.pyplot as plt
INK, INK2, BASE = "#0b0b0b", "#52514e", "#c3c2b7"; RAW, CEN = "#9a9890", "#2a78d6"
plt.rcParams.update({"font.family": "sans-serif", "font.size": 13, "text.color": INK, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.edgecolor": BASE, "savefig.facecolor": "white"})
D = pd.read_csv(HERE / "fig4_texts_per_prompt.csv")
per_fold = D.groupby(["m", "fold"])["centred"].mean().unstack()
c_mean, c_lo, c_hi = per_fold.mean(axis=1), per_fold.min(axis=1), per_fold.max(axis=1)
raw = D.groupby("fold")["raw"].first(); M = c_mean.index.to_numpy()
fig, ax = plt.subplots(figsize=(11, 6))
ax.axvspan(0.6, 2.4, color="#f3eee0", zorder=0)
ax.text(0.7, 0.535, "Hidden Kaggle test?\nForum reports 1–2 texts\nper prompt (unconfirmed)", fontsize=11.5, color=INK2, va="top")
ax.fill_between([0.6, 18.4], raw.min(), raw.max(), color=RAW, alpha=0.18, lw=0)
ax.axhline(raw.mean(), color=RAW, lw=2.2, ls="--")
ax.text(18.3, raw.mean() - 0.022, f"raw embedding, no centring: {raw.mean():.1%}", ha="right", fontsize=12.5, color=INK2)
ax.fill_between(M, c_lo, c_hi, color=CEN, alpha=0.18, lw=0)
ax.plot(M, c_mean, "-o", color=CEN, lw=2.5, ms=8)
for m in (1, 2, 3, 18):
    ax.annotate(f"{c_mean[m]:.1%}", (m, c_mean[m]), xytext=((-58, 6) if m == 3 else (8, -16) if m != 18 else (0, 10)), textcoords="offset points",
                fontsize=12, color=CEN, weight="bold", ha="left" if m != 18 else "right")
ax.text(9.2, c_mean[9] + 0.03, "prompt-centred", color=CEN, fontsize=13, weight="bold")
ax.axhline(1 / 18, color=BASE, ls=":", lw=1.2); ax.text(18.3, 1 / 18 + 0.008, "chance", ha="right", fontsize=11, color=INK2)
ax.set_xticks(M); ax.set_xlim(0.6, 18.4); ax.set_ylim(0, 0.56)
ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
ax.set_xlabel("Texts per prompt available at test time (the text itself + its same-prompt mates)")
ax.set_ylabel("Balanced accuracy")
for s in ("top", "right"): ax.spines[s].set_visible(False)
fig.suptitle("Centring only pays off with at least 3 texts per prompt", x=0.02, ha="left", fontsize=18, weight="bold")
fig.text(0.02, 0.012, "Qwen3-0.6B-Base layer 14, logistic regression trained on fully centred folds. Each test text is centred with the "
         "mean of itself and m−1 random\nsame-prompt texts (3 draws). Mean over the 5 prompt-grouped folds of CV repeat 0; bands show the fold range.\n"
         "With 1 text, centring leaves a zero vector.", fontsize=10.5, color=INK2)
fig.tight_layout(rect=(0, 0.09, 1, 0.95)); fig.savefig(HERE / "fig4_texts_per_prompt.png", dpi=200)
print(c_mean.round(3).to_dict(), raw.mean().round(3))
