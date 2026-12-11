"""Fig 5: balanced accuracy before -> after prompt-centring, per representation (50 prompt-grouped folds).
Gain and its 95% interval come from the Bayesian correlated t-test used in the repo (shared/eval_harness.py).
"""

import json

import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import scipy.stats as st
from matplotlib.lines import Line2D
from style import ACCENT, DASH, FIG_DIR, INK, INK_MUTED, RAW, ROOT, RULE, finish

R = ROOT / "shared" / "results"
ROWS = [
    ("Qwen3-0.6B-Base, layer 14", "qwen3-base-L14-mean"),
    ("Qwen3-0.6B-Base, layer 28", "qwen3-base-L28-mean"),
    ("LUSR (style embedder)", "lusr"),
    ("fastText, mean of words", "emb-ft-crawl-mean"),
    ("Qwen3-Embedding (semantic)", "qwen3-emb"),
]


def folds(name):
    return json.load(open(R / f"{name}__logreg.json"))["folds"]


def gain(a, b):
    """Posterior of mean(b - a) under the correlated t-test: mean and 95% interval."""
    d = np.array([y["balanced_accuracy"] for y in b]) - np.array(
        [x["balanced_accuracy"] for x in a]
    )
    rho = np.mean([f["n_test"] / f["n_total"] for f in a])
    n = len(d)
    t = st.t(n - 1, loc=d.mean(), scale=np.sqrt(d.var(ddof=1) * (1 / n + rho / (1 - rho))))
    return d.mean(), t.ppf(0.025), t.ppf(0.975), 1 - t.cdf(0.01)


fig, ax = plt.subplots(figsize=(9, 4.4))
for i, (label, key) in enumerate(ROWS):
    a, b = folds(key), folds(
        key.replace("-mean", "-mean-promptcentred") if "mean" in key else key + "-promptcentred"
    )
    ra, rb = (np.mean([f["balanced_accuracy"] for f in x]) for x in (a, b))
    sa, sb = (np.std([f["balanced_accuracy"] for f in x]) for x in (a, b))
    m, lo, hi, p = gain(a, b)
    y = len(ROWS) - 1 - i
    ax.plot([ra, rb], [y, y], color=RULE, lw=2, zorder=1, solid_capstyle="round")
    for v, s, c in ((ra, sa, RAW), (rb, sb, ACCENT)):
        ax.errorbar(
            v,
            y,
            xerr=s,
            fmt="o",
            ms=8,
            color=c,
            ecolor=c,
            elinewidth=1.2,
            capsize=0,
            markeredgecolor="white",
            markeredgewidth=1.2,
            zorder=3,
        )
    ax.text(
        ra - 0.008, y + 0.18, f"{ra:.1%}", ha="right", va="bottom", fontsize=8.5, color=INK_MUTED
    )
    ax.text(
        rb + 0.008,
        y + 0.18,
        f"{rb:.1%}",
        ha="left",
        va="bottom",
        fontsize=8.5,
        color=ACCENT,
        weight="bold",
    )
    ax.text(
        1.03,
        y,
        f"+{m*100:.1f} pp  [{lo*100:.1f}, {hi*100:.1f}]",
        va="center",
        fontsize=9,
        color=INK,
        transform=ax.get_yaxis_transform(),
        clip_on=False,
    )
    print(label, f"{ra:.3f} -> {rb:.3f}  gain {m*100:.1f} [{lo*100:.1f},{hi*100:.1f}] P={p:.3f}")
ax.text(
    1.03,
    len(ROWS) - 0.45,
    "gain [95% interval]",
    fontsize=8.5,
    color=INK_MUTED,
    transform=ax.get_yaxis_transform(),
    clip_on=False,
)
ax.axvline(1 / 18, color=RULE, lw=0.8, ls=DASH, zorder=0)
ax.text(1 / 18 + 0.004, -0.62, "chance 5.6%", fontsize=8, color=INK_MUTED)
ax.set_yticks(range(len(ROWS)), [r[0] for r in ROWS][::-1], color=INK)
ax.set_xlim(0, 0.56)
ax.set_ylim(-0.8, len(ROWS) - 0.2)
ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
ax.set_xticks(np.arange(0, 0.56, 0.1))
ax.set_xlabel("Balanced accuracy")
ax.spines["left"].set_visible(False)
ax.tick_params(axis="y", length=0)
ax.legend(
    handles=[
        Line2D([], [], ls="", marker="o", ms=8, color=c, markeredgecolor="white", label=l)
        for c, l in ((RAW, "raw embedding"), (ACCENT, "prompt-centred"))
    ],
    loc="lower left",
    bbox_to_anchor=(0, 1.01),
    ncol=2,
    frameon=False,
    fontsize=9,
    labelcolor=INK,
    handletextpad=0.2,
    columnspacing=1.2,
    borderaxespad=0,
    borderpad=0,
)

finish(
    fig,
    ax,
    FIG_DIR / "fig5_centring_gains.png",
    base=26,
    title="Subtracting the prompt helps every representation by 8 to 15 points",
    subtitle="Balanced accuracy of logistic regression on each embedding, mean over 50 prompt-grouped folds; "
    "whiskers ±1 SD across folds",
    caption="Figure 5. Centring gains: Gain and 95% interval from a Bayesian correlated t-test on the 50 paired folds "
    "(Benavoli et al. 2017). P(gain > 1 pp) = 1.00 for all five representations.",
)
