"""Stack saved members, the part 1 hand features and frozen likelihood features with one logistic regression (laptop).

Each member is a saved result (shared/results/<name>.json) with out-of-fold probabilities for the 2,159 training
passages: a reader saved with `score.py --head ... --save NAME`, or any part 1 model. The stacker's inputs are each
member's 18 log-probabilities plus, with --hand, the 29 hand features of part1/handcrafted_features.py (raw, not
prompt-centred: Kaggle's test has no prompt groups) and, with --lm, the 7 likelihood features of each given frozen run
(embed_frozen.py), side by side so the regression can use their ratios: GPT text should be less surprising under
gpt-oss than under Gemma. It is scored with the shared nested CV on the first CV repeat, the folds the readers'
scores use, and compared with each member (Bayesian correlated t-test, ROPE 1 pp). With --lm it also fits the same
stack without the likelihood features and reports what they add, overall and between sibling models.

    python -m kaggle_snellius.stack --members p1-base p2-supcon --hand
    python -m kaggle_snellius.stack --members m1-27b m2-14b p7-8b-all --hand --save stack-readers-hand
    python -m kaggle_snellius.stack --hand --lm outputs/kaggle/frozen/{openai--gpt-oss-20b,google--gemma-4-12B}/labelled.npz

Stage-1 readers never saw our passages, so their probabilities are out of sample. Stage-2 readers give out-of-fold
probabilities (fold k's run predicts fold k). Either way the stacker's own nested CV keeps its score honest.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import recall_score

from kaggle_snellius.score import WATCH, rows_of
from part1.handcrafted_features import hand_features, sibling_accuracy
from shared import eval_harness as H
from shared.data import load_data


def member_logp(members: list[dict]) -> list[np.ndarray]:
    """Each member's out-of-fold log-probabilities. Saved probabilities are rounded to 4 decimals, so they are
    clipped at 1e-4 before the log."""
    return [np.log(np.clip(np.asarray(m["oof_proba"], dtype=float), 1e-4, 1.0)) for m in members]


def lm_block(path: Path, ids) -> np.ndarray:
    """The 7 likelihood features of a frozen run (embed_frozen.py), rows in the order of ids."""
    npz = np.load(path)
    return np.asarray(npz["lm"], dtype=float)[rows_of(npz, ids)]


def report(res: dict, D) -> None:
    rec = recall_score(D.y, res["oof_pred"], labels=[D.class_id[c] for c in WATCH], average=None)
    print("  recall " + ", ".join(f"{c} {r:.2f}" for c, r in zip(WATCH, rec)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--members", nargs="*", default=[], help="names of saved results (shared/results)")
    ap.add_argument("--hand", action="store_true", help="add the 29 hand features (23 EDA + 6 style)")
    ap.add_argument("--lm", nargs="*", type=Path, default=[], help="labelled.npz of frozen runs: add their likelihoods")
    ap.add_argument("--save", help="save the stacker's result under this name")
    a = ap.parse_args()
    if not (a.members or a.hand or a.lm):
        ap.error("give at least one of --members, --hand, --lm")

    D = load_data()
    folds = H.load_folds(D.train["id"].tolist(), repeats=1)
    R = H.load_results()
    missing = [m for m in a.members if m not in R]
    if missing:
        ap.error(f"no saved result for {missing}; save readers with score.py --save first")
    members = [R[m] for m in a.members]
    base = member_logp(members) + ([hand_features(D.train["text"]).to_numpy()] if a.hand else [])
    lms = [lm_block(p, D.train["id"]) for p in a.lm]

    name = a.save or "stack:" + "+".join(a.members + (["hand"] if a.hand else []) + [p.parent.name for p in a.lm])
    res = H.run_cv(np.hstack(base + lms), D.y, D.groups, folds, "logreg", name=name)
    report(res, D)
    if a.lm and base:
        ref = H.run_cv(np.hstack(base), D.y, D.groups, folds, "logreg", name="  same stack without --lm")
        report(ref, D)
        c = H.compare(ref, res)
        print(f"  likelihood features add {c['mean_diff']:+.4f}, P(better) {c['p_b_better']:.2f}, "
              f"P(rope) {c['p_rope']:.2f}, P(worse) {c['p_a_better']:.2f}")
        print("  sibling accuracy (right model, given the right family):")
        print(pd.DataFrame({"without --lm": sibling_accuracy(D.y, ref["oof_pred"], D.classes),
                            "with --lm": sibling_accuracy(D.y, res["oof_pred"], D.classes)}).round(3).to_string())
    for m in members:
        c = H.compare(m, res)  # mean_diff = stacker - member, on the shared first repeat
        print(f"  vs {m['name']} ({H.fold_scores(H.subset_repeats(m, 1)).mean():.4f}): {c['mean_diff']:+.4f}, "
              f"P(better) {c['p_b_better']:.2f}, P(rope) {c['p_rope']:.2f}, P(worse) {c['p_a_better']:.2f}")
    if a.save:
        print(f"wrote {H.save_result(res)}")


if __name__ == "__main__":
    main()
