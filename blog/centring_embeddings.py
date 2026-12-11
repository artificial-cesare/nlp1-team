"""Figure: UMAP of Qwen3-0.6B-Base layer-14 embeddings before and after prompt-centring (part 1 notebook step 7b).

    uv run --no-sync --with umap-learn python blog/centring_embeddings.py

umap-learn is not a project dependency, so `--with` adds it to a throwaway environment for this run only.
Reads the cached mean-pooled embeddings of all 2,699 passages (cache/, written by neural_project.ipynb) and writes
blog/centring_embeddings.png. Each column is standardised first, as in the logistic-regression
pipeline: without it one dimension (SD 28 against a median of 0.2) fills the projection. The inset zooms in on one
prompt's island to show that every family sits inside it.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import umap  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.transforms import ScaledTranslation  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402
from sklearn.neighbors import NearestNeighbors  # noqa: E402
from style import FAMILY_PALETTE, INK, INK_MUTED, RULE, finish  # noqa: E402

from shared.data import family, load_data  # noqa: E402
from shared.prompt_groups import prompt_centre  # noqa: E402

EMB = ROOT / "cache" / "Qwen--Qwen3-0.6B-Base_L14_mean_d5deeba2cd.npy"
OUT = Path(__file__).resolve().parent / "centring_embeddings.png"
FAMILY_NAME = {
    "GPT": "OpenAI",
    "Claude": "Anthropic",
    "Gemini": "Google",
    "GLM": "GLM",
    "Qwen": "Qwen",
    "Kimi": "Kimi",
}


def standardise(X):
    return (X - X.mean(0)) / X.std(0)


def umap_2d(X, seed: int = 0):
    """2-D UMAP of X, computed on its top 50 principal components."""
    return umap.UMAP(random_state=seed).fit_transform(PCA(50, random_state=seed).fit_transform(X))


def knn_share(P, labels, k: int = 10) -> float:
    """Share of each point's k nearest neighbours in P that carry the same label, averaged over
    points."""
    labels = np.asarray(labels)
    idx = NearestNeighbors(n_neighbors=k + 1).fit(P).kneighbors(P, return_distance=False)[:, 1:]
    return float((labels[idx] == labels[:, None]).mean())


def island_to_zoom(P, groups):
    """A clean, readable island: no stray point (farthest point within 2.5x the median distance to
    the group's median), points spread out (top half by median distance), and isolated (farthest
    from other groups)."""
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
    """Inset showing the points in `mask` at a larger size, in the corner of ax that covers the
    fewest points and does not cover the points in `mask`."""
    lo, hi = P[mask].min(0), P[mask].max(0)
    pad = 0.3 * (hi - lo).max()
    frac = (P - P.min(0)) / (
        P.max(0) - P.min(0)
    )  # roughly the axes-fraction position of each point
    corners = [(x, y) for x in (0.02, 0.98 - size) for y in (0.02, 0.98 - size)]

    def covers(c, pts):
        return (
            (pts[:, 0] > c[0])
            & (pts[:, 0] < c[0] + size)
            & (pts[:, 1] > c[1])
            & (pts[:, 1] < c[1] + size)
        )

    x0, y0 = min(
        (c for c in corners if not covers(c, frac[mask]).any()), key=lambda c: covers(c, frac).sum()
    )
    ins = ax.inset_axes([x0, y0, size, size])
    ins.scatter(
        P[mask, 0],
        P[mask, 1],
        s=30,
        c=np.asarray(colours)[mask],
        linewidths=0.8,
        edgecolors="white",
    )
    ins.set_xlim(lo[0] - pad, hi[0] + pad), ins.set_ylim(
        lo[1] - pad, hi[1] + 3 * pad
    )  # headroom for the label
    ins.set_xticks([]), ins.set_yticks([])
    for spine in ins.spines.values():
        spine.set(visible=True, color=RULE)
    n_fam = len({tuple(c) for c in np.asarray(colours)[mask]})
    ins.text(
        0.05,
        0.94,
        f"Zoom: one prompt,\n{mask.sum()} answers, {n_fam} families",
        transform=ins.transAxes,
        va="top",
        fontsize=8,
        color=INK_MUTED,
    )
    ax.indicate_inset_zoom(ins, edgecolor=INK_MUTED, alpha=0.6)


def main(out: Path = OUT):
    D = load_data()
    X = np.load(EMB).astype(np.float64)
    assert len(X) == len(D.full), (X.shape, len(D.full))
    prompts, models = D.full["prompt_id"].to_numpy(), D.full["model"].to_numpy()
    families = np.array([FAMILY_NAME[family(m)] for m in models])
    colours = [FAMILY_PALETTE[f] for f in families]

    panels = {
        "Before centring": standardise(X),
        "After prompt-centring": standardise(prompt_centre(X, prompts)),
    }
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.1))
    for ax, (title, Z) in zip(axes, panels.items()):
        P = umap_2d(Z)
        ax.scatter(P[:, 0], P[:, 1], s=5, c=colours, alpha=0.9, linewidths=0.15, edgecolors="white")
        ax.set_xticks([]), ax.set_yticks([])
        ax.set_xlabel("UMAP 1")
        if ax is axes[0]:  # one y label for both panels, so they can sit closer
            ax.set_ylabel("UMAP 2")
        ax.annotate(
            title,
            (0, 1),
            xycoords="axes fraction",
            xytext=(0, 19),
            textcoords="offset points",
            fontsize=10,
            weight="bold",
            color=INK,
        )
        ax.annotate(
            f"10 nearest neighbours: {knn_share(P, prompts):.0%} same prompt, "
            f"{knn_share(P, families):.0%} same family",
            (0, 1),
            xycoords="axes fraction",
            xytext=(0, 6),
            textcoords="offset points",
            fontsize=9,
            color=INK_MUTED,
        )
        if title == "Before centring":
            zoom_inset(ax, P, colours, prompts == island_to_zoom(P, prompts))

    # Family legend above the left panel's heading, as in the PCA figure
    present = [f for f in FAMILY_PALETTE if f in set(families)]
    legend = axes[0].legend(
        handles=[
            Line2D(
                [],
                [],
                ls="",
                marker="o",
                ms=8,
                color=FAMILY_PALETTE[f],
                markeredgecolor="white",
                label=f,
            )
            for f in present
        ],
        loc="lower left",
        bbox_to_anchor=(0, 1),
        bbox_transform=axes[0].transAxes + ScaledTranslation(0, 40 / 72, fig.dpi_scale_trans),
        ncol=len(present),
        frameon=False,
        fontsize=9,
        labelcolor=INK,
        handletextpad=0.2,
        columnspacing=1.2,
        borderaxespad=0,
        borderpad=0,
    )
    legend.set_in_layout(
        False
    )  # it spans both panels: left in the layout, it would push them apart

    finish(
        fig,
        list(axes),
        out,
        base=10,
        title="Before centring, Qwen3 embeddings group by prompt; after, they group by model family",
        subtitle="UMAP of 2,699 passages (150 prompts × 18 models), coloured by model family",
        caption="Figure 4. Centring the embeddings: Each small island on the left is one prompt. Qwen3-0.6B-Base "
        "layer 14, mean-pooled, columns standardised. Neighbours are counted in the 2-D UMAP layout.",
    )
    print("wrote", Path(out).resolve().relative_to(ROOT))


if __name__ == "__main__":
    main()
