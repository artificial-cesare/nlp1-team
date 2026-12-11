"""Blog figure: how many texts per prompt does prompt-centring need?

Accuracy of the best part-1 system (Qwen3-0.6B-Base layer 14, mean-pooled, logistic regression) when each test
prompt has only m texts, for two ways of finding the texts to centre with:

- blue, true prompt ids: each text is centred with the mean of its prompt's m texts;
- orange, clustered prompts: the prompt ids are hidden. The test pool (m texts for each of the fold's prompts) is
  clustered on Qwen3-Embedding vectors (shared/prompt_groups.py: average linkage, cosine distance, threshold tuned
  on the training fold), and each text is centred with the mean of its cluster.

Protocol: the prompt-grouped folds of shared/folds.json (repeat 0 by default, --repeats 10 for all 50). The
classifier is trained on the training fold centred with the true prompt ids (all 18 texts per prompt), nested C
with the seeds of eval_harness.run_cv. On the validation fold, each prompt's texts are shuffled and split into
chunks of m; a short last chunk is topped up with other texts of the same prompt, which serve as mates only.
Chunk j of every prompt forms test pool j, so each pool has m texts per prompt and every validation text is scored
once per draw. 3 draws; mean over the folds. Band: fold range for 5 folds, 10th-90th percentile for more. A group
of one text is centred to the zero vector (no fallback), as in the original figure.

Run from the repo root:
    python blog_plots/centring_group_size.py [--repeats 10] [--notebook-cache [DIR]] [--plot-only]
Embeddings: by default part 3's (part3/data/emb/train.npy, computed on CPU) plus Qwen3-Embedding vectors computed
here on the first run (about 15-20 min, cached in cache/blog_plots/). These differ slightly from the notebook's
(other hardware and batching; bfloat16), so the 18-text points land about 0.1-0.2 pp off its CV scores.
--notebook-cache reads the notebook's own cached arrays instead (step 5 of part1/neural_project.ipynb), which
makes the 18-text points the notebook's CV scores; the script prints that check.
Then about 25 s per fold, folds in parallel. Writes centring_group_size[_50folds][_notebook-emb].png and .csv,
plus _recovery.csv: per fold, how well clustering the whole validation fold recovers its prompts (clusters,
prompts split, clusters mixing prompts, ARI), summarised in the printout. --plot-only redraws from the CSVs.
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter
from sklearn.metrics import adjusted_rand_score, balanced_accuracy_score

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "part3" / "utils")]

from shared import eval_harness as H  # noqa: E402
from shared.data import load_data  # noqa: E402
from shared.prompt_groups import cluster_prompts, prompt_centre, tune_threshold  # noqa: E402
from shared.tokenization import preprocess  # noqa: E402

OUT = Path(__file__).with_suffix("")
M_VALUES = [1, 2, 3, 4, 6, 9, 12, 18]
DRAWS = 3
TOPIC_CACHE = ROOT / "cache" / "blog_plots" / "qwen3-emb_train.npy"
NOTEBOOK_CACHE = ["Qwen--Qwen3-0.6B-Base_L14_mean", "Qwen3-Embedding-0.6B_native"]  # style, topic

BLUE, ORANGE, GREY, INK, INK2 = "#2a78d6", "#e8833a", "#8c8c8c", "#111111", "#555555"


def style_embedding(D):
    """Qwen3-0.6B-Base layer 14, mean-pooled (cached by part 3 in part3/data/emb/train.npy)."""
    import best_part1

    X = best_part1.embed("train", D.train["text"])
    assert X.shape[0] == len(D.train)
    return X


def topic_embedding(D):
    """Qwen3-Embedding-0.6B, native pooling (last token + L2 norm), as `qwen3-emb` in part1/neural_project.ipynb."""
    if not TOPIC_CACHE.exists():
        from sentence_transformers import SentenceTransformer

        print("computing Qwen3-Embedding vectors for the train split (CPU, about 15-20 min) ...", flush=True)
        model = SentenceTransformer("Qwen/Qwen3-Embedding-0.6B", device="cpu")
        Z = model.encode([preprocess(t) for t in D.train["text"]], batch_size=16, show_progress_bar=True)
        TOPIC_CACHE.parent.mkdir(parents=True, exist_ok=True)
        np.save(TOPIC_CACHE, Z.astype(np.float32))
    Z = np.load(TOPIC_CACHE)
    assert Z.shape[0] == len(D.train)
    return Z


def notebook_embeddings(D, cache_dir):
    """Both embeddings as part1/neural_project.ipynb cached them (step 5): one row per passage of train.csv, the
    file name ending in a hash of the NFC texts. Returns the train split's rows, so results match the notebook's."""
    import hashlib

    h = hashlib.sha1("\x1e".join(preprocess(t) for t in D.full["text"]).encode()).hexdigest()[:10]
    paths = [Path(cache_dir) / f"{name}_{h}.npy" for name in NOTEBOOK_CACHE]
    missing = [p.name for p in paths if not p.exists()]
    if missing:
        sys.exit(f"not in {cache_dir}: {', '.join(missing)} (run step 5 of part1/neural_project.ipynb first)")
    row = {pid: i for i, pid in enumerate(D.full["id"])}
    idx = np.array([row[pid] for pid in D.train["id"]])
    X, Z = (np.load(p)[idx] for p in paths)
    return X, Z


def test_pools(val_idx, groups, m, rng):
    """Pools of m texts per prompt covering every validation text once. Returns [(rows, owned, prompt_ids)]."""
    pools = defaultdict(lambda: ([], [], []))
    for p, rows in pd.Series(val_idx).groupby(groups[val_idx]):
        rows = rng.permutation(rows.to_numpy())
        k = min(m, len(rows))
        for j, start in enumerate(range(0, len(rows), k)):
            own = rows[start:start + k]
            fill = rng.choice(np.setdiff1d(rows, own), k - len(own), replace=False)
            R, O, G = pools[j]
            R.extend([*own, *fill])
            O.extend([True] * len(own) + [False] * len(fill))
            G.extend([p] * k)
    return [tuple(map(np.asarray, v)) for v in pools.values()]


def one_fold(X, Z, y, groups, r, k, tr, va):
    """All rows of one fold. Seeds as in eval_harness.run_cv (SEED + repeat), so the C chosen per fold matches the
    notebook's CV; the draws use their own generator per fold, so they don't depend on the order folds finish in."""
    seed = H.SEED + r
    H.set_seed(seed)
    spec, idx = H.MODELS["logreg"], np.arange(len(tr))
    raw, _ = H.fit_tuned(spec, X[tr], y[tr], groups[tr], idx, seed=seed)
    cen, _ = H.fit_tuned(spec, prompt_centre(X[tr], groups[tr]), y[tr], groups[tr], idx, seed=seed)
    thr, _ = tune_threshold(Z[tr], groups[tr])
    raw_ba = balanced_accuracy_score(y[va], raw.predict(X[va]))
    rng = np.random.default_rng([H.SEED, r, k])
    pos = {i: j for j, i in enumerate(va)}
    fold, rows = r * H.N_SPLITS + k, []
    for m in M_VALUES:
        for d in range(DRAWS):
            pred = {"true prompt ids": np.empty(len(va), int), "clustered prompts": np.empty(len(va), int)}
            aris = []
            for R, owned, G in test_pools(va, groups, m, rng):
                clusters = cluster_prompts(Z[R], thr)
                aris.append(adjusted_rand_score(G, clusters))
                at = [pos[i] for i in R[owned]]
                pred["true prompt ids"][at] = cen.predict(prompt_centre(X[R], G))[owned]
                pred["clustered prompts"][at] = cen.predict(prompt_centre(X[R], clusters))[owned]
            for how, p in pred.items():
                rows.append({"fold": fold, "repeat": r, "m": m, "draw": d, "groups": how, "threshold": thr,
                             "ari": np.mean(aris), "balanced_accuracy": balanced_accuracy_score(y[va], p)})
        rows.append({"fold": fold, "repeat": r, "m": m, "draw": -1, "groups": "raw", "threshold": thr,
                     "ari": np.nan, "balanced_accuracy": raw_ba})
    return rows, {"fold": fold, "repeat": r, "threshold": thr, **recovery(groups[va], cluster_prompts(Z[va], thr))}


def recovery(prompt_ids, clusters):
    """How well clustering the whole validation fold (all texts of every prompt) recovers its prompts."""
    t = pd.DataFrame({"prompt": prompt_ids, "cluster": clusters})
    return {"prompts": t["prompt"].nunique(), "clusters": t["cluster"].nunique(),
            "split": int((t.groupby("prompt")["cluster"].nunique() > 1).sum()),  # prompts spread over 2+ clusters
            "mixed": int((t.groupby("cluster")["prompt"].nunique() > 1).sum()),  # clusters holding 2+ prompts
            "ari": adjusted_rand_score(t["prompt"], t["cluster"])}


def recovery_summary(rec):
    """The numbers the blog quotes about prompt recovery, from the per-fold table."""
    n = len(rec)
    return (f"prompt recovery over {n} folds: {rec['prompts'].mean():.0f} prompts per fold, "
            f"{rec['clusters'].mean():.1f} clusters on average ({rec['clusters'].min()}-{rec['clusters'].max()}); "
            f"{rec['split'].sum()} of {rec['prompts'].sum()} prompts split ({rec['split'].sum() / rec['prompts'].sum():.0%}), "
            f"{rec['mixed'].sum()} clusters mixing prompts; ARI {rec['ari'].mean():.3f} "
            f"({rec['ari'].min():.3f}-{rec['ari'].max():.3f}); perfect in {((rec['split'] == 0) & (rec['mixed'] == 0)).sum()} folds")


def run(repeats, notebook_cache=None):
    from joblib import Parallel, delayed

    D = load_data()
    y, groups = np.asarray(D.y), D.train["prompt_id"].to_numpy()
    if notebook_cache:
        X, Z = notebook_embeddings(D, notebook_cache)
    else:
        X, Z = style_embedding(D), topic_embedding(D)
    folds = H.load_folds(D.train["id"].tolist(), repeats=repeats)
    out = Parallel(n_jobs=-1, verbose=10)(delayed(one_fold)(X, Z, y, groups, r, k, tr, va) for r, k, tr, va in folds)
    res = pd.DataFrame([row for rows, _ in out for row in rows])
    rec = pd.DataFrame([rec for _, rec in out])
    res.to_csv(out_path(repeats, ".csv", bool(notebook_cache)), index=False)
    rec.to_csv(out_path(repeats, "_recovery.csv", bool(notebook_cache)), index=False)
    return res, rec


def check_against_notebook(s, repeats):
    """With all 18 texts, blue is exactly the notebook's prompt-centred CV, and raw its uncentred CV: compare on
    the same repeats."""
    for how, name in (("true prompt ids", "qwen3-base-L14-mean-promptcentred__logreg"),
                      ("raw", "qwen3-base-L14-mean__logreg")):
        path = H.RESULTS_DIR / f"{name}.json"
        if path.exists():
            r = json.loads(path.read_text())
            nb = H.fold_scores(H.subset_repeats(r, repeats)).mean()
            print(f"check, {how} with 18 texts: {s.loc[how].loc[18, 'mean']:.4f} here, {nb:.4f} in {path.name}")


def summarise(res):
    """Mean over draws per fold, then mean over the folds. Band: fold range (min-max) for up to 5 folds; with more
    folds the extremes dominate the range, so the 10th-90th percentile instead."""
    per_fold = res.groupby(["groups", "m", "fold"])[["balanced_accuracy", "ari"]].mean()
    q = (0, 1) if res["fold"].nunique() <= H.N_SPLITS else (0.1, 0.9)
    acc = per_fold["balanced_accuracy"].groupby(["groups", "m"])
    return pd.DataFrame({"mean": acc.mean(), "lo": acc.quantile(q[0]), "hi": acc.quantile(q[1]),
                         "ari": per_fold["ari"].groupby(["groups", "m"]).mean()})


def out_path(repeats, suffix, notebook=False):
    """centring_group_size.png for repeat 0 only (the original figure), centring_group_size_50folds.png for 10;
    _notebook-emb when the embeddings come from the notebook's cache."""
    tag = ("" if repeats == 1 else f"_{repeats * H.N_SPLITS}folds") + ("_notebook-emb" if notebook else "")
    return OUT.with_name(OUT.name + tag + suffix)


def plot(s, repeats, notebook=False):
    fig, ax = plt.subplots(figsize=(10, 5.6), dpi=200)
    fig.subplots_adjust(left=0.08, right=0.97, top=0.84, bottom=0.25)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#bbbbbb")
    ax.tick_params(colors=INK2, labelsize=11)

    ax.axvspan(0.6, 2.4, color="#efe9d8", zorder=0)
    ax.text(0.68, 0.59, "Hidden Kaggle test?\nForum reports 1–2 texts\nper prompt (unconfirmed)", fontsize=10.5,
            color=INK2, va="top", linespacing=1.4)

    raw = s.loc["raw"]
    ax.axhspan(raw["lo"].iloc[0], raw["hi"].iloc[0], color="#e6e6e6", alpha=0.8, zorder=0.5)
    ax.axhline(raw["mean"].iloc[0], color=GREY, ls=(0, (5, 3)), lw=2, zorder=1)
    ax.text(18.3, raw["mean"].iloc[0] - 0.006, f"raw embedding, no centring: {raw['mean'].iloc[0]:.1%}",
            ha="right", va="top", fontsize=11, color=INK2)
    ax.axhline(1 / 18, color="#aaaaaa", ls=":", lw=1, zorder=1)
    ax.text(18.3, 1 / 18 + 0.006, "chance", ha="right", va="bottom", fontsize=10, color=INK2)

    lines = (("true prompt ids", BLUE), ("clustered prompts", ORANGE))
    blue = s.loc["true prompt ids"]
    # one band only: the two fold ranges almost coincide, and overlapping bands mix into a muddy colour
    ax.fill_between(blue.index, blue["lo"], blue["hi"], color=BLUE, alpha=0.15, lw=0, zorder=2)
    for how, color in lines:
        ax.plot(s.loc[how].index, s.loc[how]["mean"], "-o", color=color, lw=2.5, ms=8, zorder=3)
    # value labels at the key points, blue stacked above orange: (m, x offset, y offset of the blue label, align)
    for m, dx, dy, ha in ((1, 8, 6, "left"), (2, 10, -14, "left"), (3, -6, 22, "right"), (18, -6, -16, "right")):
        for i, (how, color) in enumerate(lines):
            ax.annotate(f"{s.loc[how].loc[m, 'mean']:.1%}", (m, blue.loc[m, "mean"]), xytext=(dx, dy - 14 * i),
                        textcoords="offset points", ha=ha, va="center", fontsize=11, color=color, fontweight="bold")
    ax.text(10.5, blue.loc[9:12, "mean"].max() + 0.035, "true prompt ids", color=BLUE, fontsize=12.5,
            fontweight="bold", ha="center")
    ax.text(10.5, s.loc["clustered prompts"].loc[9:12, "mean"].min() - 0.035, "clustered prompts", color=ORANGE,
            fontsize=12.5, fontweight="bold", ha="center", va="top")
    gap = (blue["mean"] - s.loc["clustered prompts"]["mean"]).loc[2:].max()
    fig.text(0.02, 0.885, f"Clustering the prompts instead of reading their ids costs at most {gap * 100:.1f} "
             "points of balanced accuracy", fontsize=12, color=INK2)

    ax.set_xlim(0.6, 18.5)
    ax.set_ylim(0, 0.6)
    ax.set_xticks(M_VALUES)
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set_xlabel("Texts per prompt available at test time (the text itself + its same-prompt mates)", fontsize=12,
                  color=INK2)
    ax.set_ylabel("Balanced accuracy", fontsize=12, color=INK2)
    fig.suptitle(TITLE, x=0.02, ha="left", fontsize=17, fontweight="bold", color=INK)
    fig.text(0.02, 0.02, caption(repeats), fontsize=9.5, color=INK2, va="bottom", linespacing=1.45)
    fig.savefig(out_path(repeats, ".png", notebook))
    print("wrote", out_path(repeats, ".png", notebook).relative_to(ROOT))


TITLE = "Centring only pays off with at least 3 texts per prompt"


def caption(repeats):
    import textwrap

    if repeats == 1:
        folds = "mean over the 5 prompt-grouped folds of CV repeat 0; the band shows blue's fold range"
    else:
        folds = (f"mean over {repeats * H.N_SPLITS} prompt-grouped folds ({repeats} CV repeats); the band shows the "
                 "middle 80% of blue's folds")
    text = (
        "Qwen3-0.6B-Base layer 14, logistic regression trained on fully centred folds. Each test prompt keeps m "
        "texts; each text is centred with the mean of its prompt's m texts (blue) or of its cluster (orange: "
        "average-linkage clustering of Qwen3-Embedding vectors, threshold tuned on the training fold). 3 draws; "
        f"{folds} (orange's is about the same). With 1 text, centring leaves a zero vector."
    )
    return textwrap.fill(text, 140)


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--repeats", type=int, default=1, help="CV repeats (5 folds each); 10 = all 50 folds")
    ap.add_argument("--plot-only", action="store_true", help="redraw the figure from the saved .csv")
    ap.add_argument("--notebook-cache", nargs="?", const=str(ROOT / "cache"), metavar="DIR",
                    help="use the embeddings part1/neural_project.ipynb cached (default dir: cache/) instead of "
                         "part 3's; the outputs get a _notebook-emb suffix")
    a = ap.parse_args()
    nb = bool(a.notebook_cache)
    if a.plot_only:
        res, rec = (pd.read_csv(out_path(a.repeats, suffix, nb)) for suffix in (".csv", "_recovery.csv"))
    else:
        res, rec = run(a.repeats, a.notebook_cache)
    S = summarise(res)
    print(S.round(3).to_string())
    check_against_notebook(S, a.repeats)
    print(recovery_summary(rec))
    plot(S, a.repeats, nb)
