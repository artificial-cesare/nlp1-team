"""Blog figure: how many texts per prompt does prompt-centring need?

Accuracy of the best part-1 system (Qwen3-0.6B-Base layer 14, mean-pooled, logistic regression) when each test
prompt has only m texts, for two ways of finding the texts to centre with:

- purple, true prompt ids: each text is centred with the mean of its prompt's m texts;
- light blue, clustered prompts: the prompt ids are hidden. The test pool (m texts for each of the fold's prompts) is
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
    python blog_code/fig6_texts_per_prompt.py [--repeats 10] [--notebook-cache [DIR]] [--plot-only]
Embeddings: by default part 3's (part3/data/emb/train.npy, computed on CPU) plus Qwen3-Embedding vectors computed
here on the first run (about 15-20 min, cached in cache/blog_plots/). These differ slightly from the notebook's
(other hardware and batching; bfloat16), so the 18-text points land about 0.1-0.2 pp off its CV scores.
--notebook-cache reads the notebook's own cached arrays instead (step 5 of part1/neural_project.ipynb), which
makes the 18-text points the notebook's CV scores to within 0.1 pp (a C tie in one fold; blog_code/README.md);
the script prints that check.
Then about 25 s per fold, folds in parallel. Writes fig6_texts_per_prompt[_50folds][_notebook-emb].png and .csv,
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
    """With all 18 texts, the true-id line is exactly the notebook's prompt-centred CV, and raw its uncentred CV: compare on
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
    """fig6_texts_per_prompt.png for repeat 0 only, fig6_texts_per_prompt_50folds.png for 10 (the blog run, with
    --notebook-cache, goes to blog/figures/ instead: see plot); _notebook-emb when the embeddings come from the
    notebook's cache."""
    tag = ("" if repeats == 1 else f"_{repeats * H.N_SPLITS}folds") + ("_notebook-emb" if notebook else "")
    return OUT.with_name(OUT.name + tag + suffix)


def plot(s, repeats, notebook=False):
    """In the shared blog style (blog_code/style.py): the accent purple for the true prompt ids, a light blue for the
    clustered prompts."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from style import ACCENT, DASH, FIG_DIR, INK_MUTED, RAW, RULE, finish

    # the lightest sky blue 15+ ΔE from both the accent and the raw grey (dataviz palette validator); its labels use
    # a darker blue, since the line colour is below 4.5:1 contrast for text
    cluster, cluster_text = "#2f95dc", "#2070b4"
    lines = (("true prompt ids", ACCENT, ACCENT), ("clustered prompts", cluster, cluster_text))
    ids, clu = s.loc["true prompt ids"], s.loc["clustered prompts"]
    raw = s.loc["raw"].iloc[0]

    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.fill_between([0.6, 18.4], raw["lo"], raw["hi"], color=RAW, alpha=0.2, lw=0)
    ax.axhline(raw["mean"], color=RAW, lw=1.6, ls=DASH)
    ax.text(18.3, raw["mean"] - 0.022, f"raw embedding, no centring: {raw['mean']:.1%}", ha="right", fontsize=9,
            color=INK_MUTED)
    ax.axhline(1 / 18, color=RULE, lw=0.8, ls=DASH, zorder=0)
    ax.text(18.3, 1 / 18 + 0.008, "chance", ha="right", fontsize=8, color=INK_MUTED)

    # one band only: the two fold ranges almost coincide, and overlapping bands mix into a muddy colour
    ax.fill_between(ids.index, ids["lo"], ids["hi"], color=ACCENT, alpha=0.15, lw=0)
    # both lines use filled dots with a white outline; clustered first, so the accent sits on top
    dots = dict(ms=6.5, markeredgecolor="white", markeredgewidth=1.2)
    ax.plot(clu.index, clu["mean"], "-o", color=cluster, lw=1.6, **dots)
    ax.plot(ids.index, ids["mean"], "-o", color=ACCENT, lw=2, **dots)

    # value labels at the key points, true ids stacked above clustered: (m, x offset, y offset of the top label, align)
    for m, dx, dy, ha in ((1, 8, 5, "left"), (2, 9, -12, "left"), (3, -7, 20, "right"), (18, -6, -15, "right")):
        for i, (how, _, text_color) in enumerate(lines):
            ax.annotate(f"{s.loc[how].loc[m, 'mean']:.1%}", (m, ids.loc[m, "mean"]), xytext=(dx, dy - 11 * i),
                        textcoords="offset points", ha=ha, va="center", fontsize=8.5, color=text_color,
                        weight="bold")
    ax.text(10.5, ids.loc[9:12, "mean"].max() + 0.03, "true prompt ids", color=ACCENT, fontsize=9.5, weight="bold",
            ha="center")
    ax.text(10.5, clu.loc[9:12, "mean"].min() - 0.03, "clustered prompts", color=cluster_text, fontsize=9.5,
            weight="bold", ha="center", va="top")

    ax.set_xticks(M_VALUES)
    ax.set_xlim(0.6, 18.4)
    ax.set_ylim(0, 0.56)
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.set_xlabel("Texts per prompt available at test time (the text itself + its same-prompt mates)")
    ax.set_ylabel("Balanced accuracy")

    gap = (ids["mean"] - clu["mean"]).loc[2:].max()
    # the post shows the 50-fold run on the notebook embeddings; other runs stay next to the code
    blog_run = (repeats, notebook) == (10, True)
    path = FIG_DIR / "fig6_texts_per_prompt.png" if blog_run else out_path(repeats, ".png", notebook)
    finish(fig, ax, path, base=12, title=TITLE, caption=caption(repeats),
           subtitle=f"Clustering the prompts instead of reading their ids costs at most {gap * 100:.1f} points "
                    "of balanced accuracy")
    print("wrote", path.relative_to(ROOT))


TITLE = "Centring only pays off with at least 3 texts per prompt"


def caption(repeats):
    """Same length and shape as the other blog captions (fig5_centring_gains.py's in particular)."""
    if repeats == 1:
        folds = "Mean over the 5 prompt-grouped folds of CV repeat 0; the band shows the fold range."
    else:
        folds = f"Mean over {repeats * H.N_SPLITS} prompt-grouped folds; the band shows the middle 80% of folds."
    return (
        "Figure 6. Texts per prompt: Qwen3-0.6B-Base layer 14, logistic regression trained on fully centred folds; "
        "the m texts per test prompt are drawn at random 3 times. Clustered prompts: average-linkage clusters of "
        f"Qwen3-Embedding vectors. {folds}"
    )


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
