"""Fig 3: balanced accuracy before -> after prompt-centring, per representation (50 prompt-grouped folds).
Gain and its 95% interval come from the Bayesian correlated t-test used in the repo (shared/eval_harness.py)."""
import json, numpy as np, scipy.stats as st, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt

from pathlib import Path
ROOT = str(Path(__file__).resolve().parents[1]) + "/"
R = ROOT + "shared/results/"
INK, INK2, BASE = "#0b0b0b", "#52514e", "#c3c2b7"
RAW, CEN = "#9a9890", "#2a78d6"
plt.rcParams.update({"font.family": "sans-serif", "font.size": 13, "text.color": INK, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.edgecolor": BASE, "savefig.facecolor": "white"})
ROWS = [("Qwen3-0.6B-Base, layer 14", "qwen3-base-L14-mean"),
        ("Qwen3-0.6B-Base, layer 28", "qwen3-base-L28-mean"),
        ("LUSR (style embedder)", "lusr"),
        ("fastText, mean of words", "emb-ft-crawl-mean"),
        ("Qwen3-Embedding (semantic)", "qwen3-emb")]

def folds(name):
    d = json.load(open(R + name + "__logreg.json"))
    return d["folds"]

def gain(a, b):
    """Posterior of mean(b - a) under the correlated t-test: mean and 95% interval."""
    d = np.array([y["balanced_accuracy"] for y in b]) - np.array([x["balanced_accuracy"] for x in a])
    rho = np.mean([f["n_test"] / f["n_total"] for f in a]); n = len(d)
    t = st.t(n - 1, loc=d.mean(), scale=np.sqrt(d.var(ddof=1) * (1 / n + rho / (1 - rho))))
    return d.mean(), t.ppf(0.025), t.ppf(0.975), 1 - t.cdf(0.01)

fig, ax = plt.subplots(figsize=(11.5, 6.6))
for i, (label, key) in enumerate(ROWS):
    a, b = folds(key), folds(key.replace("-mean", "-mean-promptcentred") if "mean" in key else key + "-promptcentred")
    ra, rb = (np.mean([f["balanced_accuracy"] for f in x]) for x in (a, b))
    sa, sb = (np.std([f["balanced_accuracy"] for f in x]) for x in (a, b))
    m, lo, hi, p = gain(a, b)
    y = len(ROWS) - 1 - i
    ax.plot([ra, rb], [y, y], color=BASE, lw=2.5, zorder=1, alpha=0.7, solid_capstyle="round")
    for v, s, c in ((ra, sa, RAW), (rb, sb, CEN)):
        ax.errorbar(v, y, xerr=s, fmt="o", ms=11, color=c, ecolor=c, elinewidth=1.5, capsize=0, zorder=3, alpha=1)
    ax.text(ra - 0.012, y + 0.22, f"{ra:.1%}", ha="right", va="bottom", fontsize=12, color=INK2)
    ax.text(rb + 0.012, y + 0.22, f"{rb:.1%}", ha="left", va="bottom", fontsize=12, color=CEN, weight="bold")
    ax.text(1.03, y, f"+{m*100:.1f} pp  [{lo*100:.1f}, {hi*100:.1f}]", va="center", fontsize=12.5, color=INK, transform=ax.get_yaxis_transform(), clip_on=False)
    print(label, f"{ra:.3f} -> {rb:.3f}  gain {m*100:.1f} [{lo*100:.1f},{hi*100:.1f}] P={p:.3f}")
ax.text(1.03, len(ROWS) - 0.45, "Gain [95% interval]", transform=ax.get_yaxis_transform(), clip_on=False, fontsize=12.5, color=INK2, weight="bold")
ax.axvline(1 / 18, color=BASE, ls=":", lw=1.2); ax.text(1 / 18 + 0.004, -0.62, "chance 5.6%", fontsize=11, color=INK2)
ax.set_yticks(range(len(ROWS))); ax.set_yticklabels([r[0] for r in ROWS][::-1], fontsize=13)
ax.set_xlim(0, 0.56); ax.set_ylim(-0.8, len(ROWS) - 0.2)
ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0)); ax.set_xticks(np.arange(0, 0.56, 0.1))
ax.set_xlabel("Balanced accuracy (mean over 50 prompt-grouped folds; whiskers: ±1 SD across folds)")
for s in ("top", "right", "left"): ax.spines[s].set_visible(False)
ax.tick_params(axis="y", length=0)
from matplotlib.lines import Line2D
fig.legend(handles=[Line2D([], [], marker="o", ls="", ms=10, color=RAW, label="raw embedding"),
                   Line2D([], [], marker="o", ls="", ms=10, color=CEN, label="prompt-centred")],
          loc="upper left", bbox_to_anchor=(0.02, 0.93), ncol=2, frameon=False, fontsize=13)
fig.suptitle("Subtracting the prompt helps every representation by 8 to 15 points", x=0.02, ha="left",
             fontsize=18, weight="bold")
fig.text(0.02, 0.01, "Logistic regression on each embedding. Interval: Bayesian correlated t-test on the 50 paired folds "
         "\n(Benavoli et al. 2017). P(gain > 1 pp) = 1.00 for all five.", fontsize=11, color=INK2)
fig.tight_layout(rect=(0, 0.07, 0.8, 0.88))
fig.savefig(ROOT + "blog/fig3_centring_gains.png", dpi=200)
