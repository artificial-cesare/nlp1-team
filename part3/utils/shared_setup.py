"""Build the part-3 data pickles from the shared folds (run once, locally, where data/ exists).

    uv run python part3/utils/shared_setup.py

Writes, in the layout the course scripts (generate.py, fine_tuning.py) expect:
- part3/data/cross_validation_sets.pkl: repeat 0 of shared/folds.json (5 folds grouped by prompt),
  the same folds the part-1 and part-2 results were scored on.
- part3/data/heldout_set.pkl: one "fold" with the whole train split as training and the held-out
  split as validation, for the single final evaluation.

Each fold: {"training": [(text, label)], "validation": [(text, label)], "training_ids": [...],
"validation_ids": [...]}. label = position in task.LABELS (= shared D.classes); *_ids are passage ids.

Notes:
- part3/data/ is gitignored: copy the pickles to Snellius with scp.
- Run held-out generations with their own --output_path (e.g. part3/predictions/heldout), otherwise
  {model}_{instr}_0.json overwrites CV fold 0's predictions.
- Dev set: fold 0 (431 texts, 24 prompts). Try prompts and settings with generate.py --fold 0,
  then run only the chosen configurations on all 5 folds. Two caveats:
  * choosing on fold 0 makes fold 0's score in the 5-fold result slightly optimistic;
  * one fold gives one score, so dev runs are compared by eye; the Bayesian t-test (H.compare)
    needs the 5-fold runs.
"""

import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from task import LABELS  # noqa: E402

from shared.data import load_data  # noqa: E402
from shared.eval_harness import load_folds  # noqa: E402

OUT_DIR = ROOT / "part3" / "data"


def make_fold(train_df, train_y, val_df, val_y):
    """One fold in the course layout.

    Texts are passed through unchanged.
    """
    assert set(train_df["prompt_id"]).isdisjoint(
        val_df["prompt_id"]
    ), "prompt in training and validation"
    return {
        "training": list(zip(train_df["text"], train_y.tolist())),
        "validation": list(zip(val_df["text"], val_y.tolist())),
        "training_ids": train_df["id"].tolist(),
        "validation_ids": val_df["id"].tolist(),
    }


def build_cv_pickle(D):
    folds = load_folds(D.train["id"].tolist(), repeats=1)  # repeat 0: 5 folds grouped by prompt
    sets = {}
    for _, k, tr, va in folds:
        sets[k] = make_fold(D.train.iloc[tr], D.y[tr], D.train.iloc[va], D.y[va])
        assert len(sets[k]["training"]) == len(tr) and len(sets[k]["validation"]) == len(va)
        print(
            f"fold {k}: training {len(tr)} ({D.train['prompt_id'].iloc[tr].nunique()} prompts), "
            f"validation {len(va)} ({D.train['prompt_id'].iloc[va].nunique()} prompts)"
        )

    # Every training row is validated exactly once
    val_ids = [i for fold in sets.values() for i in fold["validation_ids"]]
    assert sorted(val_ids) == sorted(D.train["id"])

    with open(OUT_DIR / "cross_validation_sets.pkl", "wb") as f:
        pickle.dump([sets], f)


def build_heldout_pickle(D):
    sets = {0: make_fold(D.train, D.y, D.test, D.y_test)}
    print(f"held-out: training {len(D.train)}, validation {len(D.test)}")
    with open(OUT_DIR / "heldout_set.pkl", "wb") as f:
        pickle.dump([sets], f)


if __name__ == "__main__":
    D = load_data()
    assert LABELS == D.classes, "task.LABELS must be in shared label order"
    OUT_DIR.mkdir(exist_ok=True)
    build_cv_pickle(D)
    build_heldout_pickle(D)
    print(f"written to {OUT_DIR}")
