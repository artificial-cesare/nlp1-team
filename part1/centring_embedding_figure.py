"""Figure: UMAP of Qwen3-0.6B-Base layer-14 embeddings before and after prompt-centring (notebook step 7b).

    uv run --no-sync --with umap-learn python part1/centring_embedding_figure.py

umap-learn is not a project dependency, so `--with` adds it to a throwaway environment for this run only.
Reads the cached mean-pooled embeddings of all 2,699 passages (cache/, written by neural_project.ipynb) and writes
part1/figures/s7b_centring_embeddings.png. Each column is standardised first, as in the logistic-regression
pipeline: without it one dimension (SD 28 against a median of 0.2) fills the projection. The inset zooms in on one
prompt's island to show that every family sits inside it.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import umap  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402
from sklearn.neighbors import NearestNeighbors  # noqa: E402

from shared.data import FAMILIES, FAMILY_COLOR, family, load_data  # noqa: E402
from shared.prompt_groups import prompt_centre  # noqa: E402

EMB = ROOT / "cache" / "Qwen--Qwen3-0.6B-Base_L14_mean_d5deeba2cd.npy"
OUT = ROOT / "part1" / "figures" / "s7b_centring_embeddings.png"
INK, INK2, BASE = "#0b0b0b", "#52514e", "#c3c2b7"
plt.rcParams.update({"font.family": "sans-serif", "font.size": 13, "text.color": INK, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.edgecolor": BASE, "savefig.facecolor": "white"})


def standardise(X):
    return (X - X.mean(0)) / X.std(0)


def umap_2d(X, seed: int = 0):
    """2-D UMAP of X, computed on its top 50 principal components."""
    return umap.UMAP(random_state=seed).fit_transform(PCA(50, random_state=seed).fit_transform(X))


def knn_share(P, labels, k: int = 10) -> float:
    """Share of each point's k nearest neighbours in P that carry the same label, averaged over points."""
    labels = np.asarray(labels)
    idx = NearestNeighbors(n_neighbors=k + 1).fit(P).kneighbors(P, return_distance=False)[:, 1:]
    return float((labels[idx] == labels[:, None]).mean())


def island_to_zoom(P, groups):
    """A clean, readable island: no stray point (farthest point within 2.5x the median distance to the group's
    median), points spread out (top half by median distance), and isolated (farthest from other groups)."""
    groups = np.asarray(groups)
    ids = np.unique(groups)
    meds = np.array([np.median(P[groups == g], 0) for g in ids])
    dist = [np.linalg.norm(P[groups == g] - m, axis=1) for g, m in zip(ids, meds)]
    spread = np.array([np.median(r) for r in dist])
    clean = np.array([r.max() <= 2.5 * np.median(r) for r in dist]) & (spread >= np.median(spread))
    d = np.linalg.norm(meds[:, None] - meds[None], axis=-1)
    np.fill_diagonal(d, np.inf)
    return ids[np.where(clean, d.min(1), -np.inf).argmax()]


def zoom_inset(ax, P, colours, mask, size: float = 0.38):
    """Inset showing the points in `mask` at a larger size, in the corner of ax that covers the fewest points
    and does not cover the points in `mask`."""
    lo, hi = P[mask].min(0), P[mask].max(0)
    pad = 0.3 * (hi - lo).max()
    frac = (P - P.min(0)) / (P.max(0) - P.min(0))  # roughly the axes-fraction position of each point
    corners = [(x, y) for x in (0.02, 0.98 - size) for y in (0.02, 0.98 - size)]

    def covers(c, pts):
        return ((pts[:, 0] > c[0]) & (pts[:, 0] < c[0] + size) & (pts[:, 1] > c[1]) & (pts[:, 1] < c[1] + size))

    x0, y0 = min((c for c in corners if not covers(c, frac[mask]).any()), key=lambda c: covers(c, frac).sum())
    ins = ax.inset_axes([x0, y0, size, size])
    ins.scatter(P[mask, 0], P[mask, 1], s=80, c=np.asarray(colours)[mask], linewidths=0.8, edgecolors="white")
    ins.set_xlim(lo[0] - pad, hi[0] + pad), ins.set_ylim(lo[1] - pad, hi[1] + 3 * pad)  # headroom for the label
    ins.set_xticks([]), ins.set_yticks([])
    n_fam = len({c for c in np.asarray(colours)[mask]})
    ins.text(0.04, 0.95, f"Zoom: one prompt,\n{mask.sum()} answers, {n_fam} families", transform=ins.transAxes,
             va="top", fontsize=14, color=INK2)
    ax.indicate_inset_zoom(ins, edgecolor=INK2)


def main():
    D = load_data()
    X = np.load(EMB).astype(np.float64)
    assert len(X) == len(D.full), (X.shape, len(D.full))
    prompts, models = D.full["prompt_id"].to_numpy(), D.full["model"].to_numpy()
    families = np.array([family(m) for m in models])
    colours = [FAMILY_COLOR[f] for f in families]

    panels = {"Before centring": standardise(X), "After prompt-centring": standardise(prompt_centre(X, prompts))}
    fig, axes = plt.subplots(1, 2, figsize=(15, 8.4))
    for ax, (title, Z) in zip(axes, panels.items()):
        P = umap_2d(Z)
        ax.scatter(P[:, 0], P[:, 1], s=9, c=colours, alpha=0.9, linewidths=0.2, edgecolors="white")
        ax.set_xticks([]), ax.set_yticks([])
        ax.set_xlabel("UMAP 1"), ax.set_ylabel("UMAP 2")
        ax.set_title(f"{title}\n10 nearest neighbours: {knn_share(P, prompts):.0%} same prompt, "
                     f"{knn_share(P, families):.0%} same family", loc="left", fontsize=15)
        if title == "Before centring":
            zoom_inset(ax, P, colours, prompts == island_to_zoom(P, prompts))

    handles = [Line2D([], [], marker="o", ls="", ms=11, color=FAMILY_COLOR[f], label=f) for f in FAMILIES]
    fig.legend(handles=handles, loc="upper left", ncol=6, frameon=False, bbox_to_anchor=(0.02, 0.925),
               fontsize=15, handletextpad=0.3, columnspacing=1.6)
    fig.suptitle("Before centring, Qwen3 embeddings group by prompt; after, they group by model family",
                 x=0.025, ha="left", fontsize=20, weight="bold", y=0.975)
    fig.text(0.025, 0.02, "2,699 passages: 150 prompts × 18 models, coloured by model family. Each small island on the left "
             "is one prompt.\nQwen3-0.6B-Base layer 14, mean-pooled, columns standardised. Neighbours are counted "
             "in the 2-D UMAP layout.", fontsize=12.5, color=INK2)
    fig.tight_layout(rect=(0, 0.06, 1, 0.885))
    fig.savefig(OUT, dpi=200)
    print("wrote", OUT.relative_to(ROOT))


if __name__ == "__main__":
    main()
