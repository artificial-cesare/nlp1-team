"""Score Snellius outputs on our 5 folds (first CV repeat of Kazik's train split; the held-out split is not touched).

Vectors (frozen or fine-tuned): nested-CV logistic regression, raw and prompt-centred, against the centred Qwen3-0.6B
layer-14 baseline (Bayesian correlated t-test, ROPE 1 pp). Centring needs prompt groups, which Kaggle's test lacks
(kaggle-strategy.md): the raw score is the one that matters there.

    python -m kaggle_snellius.score outputs/kaggle/frozen/Qwen--Qwen3-8B-Base/labelled.npz --layers 12 18 24
    python -m kaggle_snellius.score outputs/kaggle/frozen/Qwen--Qwen3-8B-Base/labelled.npz --lm   # likelihoods only

Readers (--head): the fine-tuned model's own predictions. Give one stage-1 run (it never saw our passages, so all
of them are out of sample) or the 5 stage-2 runs in fold order (fold k's run predicts fold k's test part).

    python -m kaggle_snellius.score --head outputs/kaggle/finetune/q3-8b/labelled.npz
    python -m kaggle_snellius.score --head outputs/kaggle/finetune/q3-8b-fold{0,1,2,3,4}/labelled.npz --save reader-q3-8b

--save NAME writes shared/results/NAME*.json in the run_cv format (one feature set only), for compare() and stacking.
--vs NAME compares a reader with a saved one (Bayesian correlated t-test on the 5 folds, ROPE 1 pp):
    python -m kaggle_snellius.score --head outputs/kaggle/finetune/p2-supcon/labelled.npz --save p2-supcon --vs p1-base
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from scipy.special import softmax
from sklearn.metrics import recall_score

from shared import eval_harness as H
from shared.data import load_data
from shared.prompt_groups import prompt_centre

BASELINE = "qwen3-base-L14-mean-promptcentred"
WATCH = ["kimi-k3", "glm-5.3", "glm-5.3-flash", "claude-fable-5"]  # the weak classes kaggle-strategy.md tracks


def feature_sets(npz, layers, lm: bool) -> dict:
    if lm:
        return {"lm": npz["lm"]}
    if "pooled" in npz:
        return {"pooled": npz["pooled"]}
    chosen = npz["layers"] if layers == ["all"] else [int(x) for x in layers]
    pos = {int(l): i for i, l in enumerate(npz["layers"])}
    return {f"L{l}": npz["hidden"][:, pos[int(l)]] for l in chosen}


def rows_of(npz, ids) -> np.ndarray:
    pos = {pid: i for i, pid in enumerate(npz["ids"])}
    return np.array([pos[i] for i in ids])


def score_head(paths, D, folds, name: str) -> dict:
    """run_cv-format result from reader predictions: fold k is scored with paths[k] (or paths[0] for every fold)."""
    files = [np.load(p) for p in paths]
    proba, rows = np.zeros((len(D.train), len(D.classes))), []
    for r, k, tr, te in folds:
        f = files[k if len(files) > 1 else 0]
        Z = f["pooled"][rows_of(f, D.train["id"].iloc[te])]
        proba[te] = softmax(Z @ f["head_W"].T + f["head_b"], axis=1)
        rows.append({"repeat": r, "fold": k, **H.scores(D.y[te], proba[te].argmax(1)), "n_test": len(te),
                     "n_total": len(tr) + len(te)})
    return {"name": name, "model": "reader", "folds": rows, "oof_pred": proba.argmax(1), "oof_proba": proba,
            "seconds": 0, "runs": 1}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("npz", type=Path, nargs="+")
    ap.add_argument("--head", action="store_true", help="score the reader's own predictions (fine-tuned runs)")
    ap.add_argument("--layers", nargs="+", default=["all"], help="layer numbers, or all (frozen outputs)")
    ap.add_argument("--lm", action="store_true", help="score the 7 likelihood features instead")
    ap.add_argument("--save", help="save the results under this name")
    ap.add_argument("--vs", help="with --head: compare with this saved reader result")
    a = ap.parse_args()

    D = load_data()
    folds = H.load_folds(D.train["id"].tolist(), repeats=1)
    if a.head:
        if len(a.npz) not in (1, 5):
            ap.error("--head takes 1 stage-1 run or 5 stage-2 runs (fold 0 to 4)")
        res = score_head(a.npz, D, folds, a.save or a.npz[0].parent.name)
        ba = H.fold_scores(res)
        print(f"{res['name']}: reader balanced accuracy {ba.mean():.4f} ± {ba.std():.4f} over 5 folds "
              f"(per fold {np.round(ba, 3).tolist()})")
        rec = recall_score(D.y, res["oof_pred"], labels=[D.class_id[c] for c in WATCH], average=None)
        print("  recall " + ", ".join(f"{c} {r:.2f}" for c, r in zip(WATCH, rec)))
        if a.vs:
            other = H.load_results(f"{a.vs.replace('/', '__')}.json")[a.vs]
            c = H.compare(res, other)
            print(f"  vs {a.vs} ({H.fold_scores(other).mean():.4f}): difference {-c['mean_diff']:+.4f}, "
                  f"P(better) {c['p_a_better']:.2f}, P(rope) {c['p_rope']:.2f}, P(worse) {c['p_b_better']:.2f}")
        if a.save:
            print(f"wrote {H.save_result(res)}")
        return

    if len(a.npz) > 1:
        ap.error("give one npz (several only with --head)")
    npz = np.load(a.npz[0])
    idx = rows_of(npz, D.train["id"])
    base = H.load_results(f"{BASELINE}__logreg.json")[f"{BASELINE}/logreg"]
    sets = feature_sets(npz, a.layers, a.lm)
    if a.save and len(sets) > 1:
        ap.error("--save needs one feature set: give one layer")
    print(f"baseline {BASELINE}: {H.fold_scores(H.subset_repeats(base, 1)).mean():.4f} on the same 5 folds "
          f"(48.8% when re-run today; see README)")
    for key, X in sets.items():
        X = np.asarray(X, dtype=np.float32)[idx]
        for centred in (False, True):
            name = f"{a.save or key}{'-promptcentred' if centred else ''}/logreg"
            res = H.run_cv(prompt_centre(X, D.groups) if centred else X, D.y, D.groups, folds, "logreg", name=name,
                           verbose=False)
            c = H.compare(res, base)
            print(f"{key:7s} {'centred' if centred else 'raw':8s} bal.acc {H.fold_scores(res).mean():.4f}  "
                  f"vs baseline: P(better) {c['p_a_better']:.2f}  P(rope) {c['p_rope']:.2f}", flush=True)
            if a.save:
                H.save_result(res)


if __name__ == "__main__":
    main()
