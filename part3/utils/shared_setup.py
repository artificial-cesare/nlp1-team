"""Build the part-3 data pickles from the shared folds (run once, locally, where data/ exists).

    uv run python part3/utils/shared_setup.py              # every set
    uv run python part3/utils/shared_setup.py inner        # only the named ones (see BUILDERS)

Writes, in the layout the course scripts (generate.py, fine_tuning.py) expect:
- part3/data/cross_validation_sets.pkl: repeat 0 of shared/folds.json (5 folds grouped by prompt),
  the same folds the part-1 and part-2 results were scored on.
- part3/data/heldout_set.pkl: one "fold" with the whole train split as training and the held-out
  split as validation, for the single final evaluation.
- part3/data/inner_set.pkl: one "fold" for tuning fine-tuning settings (question 2): CV fold 0's
  training part split by prompt, 80% training and 20% validation (eval_harness.inner_split, as in
  the nested CV of parts 1 and 2). No CV validation text is used to choose settings.
- part3/data/ood_set.pkl: one "fold" with the whole train split as training (few-shot examples come
  from there) and an out-of-distribution set as validation: OOD_PROMPTS complete prompt blocks
  (18 passages each) from the `new` split of prvsiyan's extended Name That LLM dataset (Kaggle,
  CC BY 4.0), sampled stratified by domain. Same 18 labels, length (~100 words) and domain/task mix
  as ours, but new topics, a different prompt template and a later generation run (different
  typography for several models). Needs the dataset unzipped in data/extended-name-that-llm/.
  Also writes part3/data/ood_set.csv (for the part-1/2 baselines) and shared/ood_ids.json (the
  chosen passage ids, tracked in git, so everyone has the same set).
- part3/data/heldout_swap_quotes_set.pkl, heldout_remove_em_dashes_set.pkl: the held-out set
  under two adversarial attacks (question 4). The DIPPER attack set is made on Snellius
  (utils/dipper.py).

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

import json
import pickle
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from task import LABELS  # noqa: E402

from shared.data import load_data  # noqa: E402
from shared.eval_harness import inner_split, load_folds  # noqa: E402

OUT_DIR = ROOT / "part3" / "data"
OOD_SOURCE = ROOT / "data" / "extended-name-that-llm" / "passages_clean.csv"
OOD_PROMPTS = 50  # complete blocks of 18 -> 900 texts
OOD_SEED = 0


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


def build_inner_pickle(D):
    _, _, tr, _ = next(iter(load_folds(D.train["id"].tolist(), repeats=1)))  # fold 0's training part
    tr_in, va_in = inner_split(np.asarray(tr), D.groups)
    sets = {0: make_fold(D.train.iloc[tr_in], D.y[tr_in], D.train.iloc[va_in], D.y[va_in])}
    print(
        f"inner: training {len(tr_in)} ({D.train['prompt_id'].iloc[tr_in].nunique()} prompts), "
        f"validation {len(va_in)} ({D.train['prompt_id'].iloc[va_in].nunique()} prompts)"
    )
    with open(OUT_DIR / "inner_set.pkl", "wb") as f:
        pickle.dump([sets], f)


def build_heldout_pickle(D):
    sets = {0: make_fold(D.train, D.y, D.test, D.y_test)}
    print(f"held-out: training {len(D.train)}, validation {len(D.test)}")
    with open(OUT_DIR / "heldout_set.pkl", "wb") as f:
        pickle.dump([sets], f)


def swap_quotes(text):
    """Adversarial attack: curly quotes become straight and straight ones curly."""
    text = text.translate({0x2018: 0, 0x2019: 0, ord("'"): "’"}).replace("\0", "'")
    if "“" in text or "”" in text:
        return text.replace("“", '"').replace("”", '"')
    parts = text.split('"')  # straight double quotes alternate opening/closing
    return "".join(p + "“”"[i % 2] for i, p in enumerate(parts[:-1])) + parts[-1]


def remove_em_dashes(text):
    """Adversarial attack: every em dash, spaced or not, becomes a comma."""
    return re.sub(r"\s*—\s*", ", ", text)


def build_attack_pickle(attack):
    """heldout_{name}_set.pkl: the held-out set with the attack applied to the validation texts
    (training texts unchanged, so few-shot examples are the same as in the clean run)."""
    with open(OUT_DIR / "heldout_set.pkl", "rb") as f:
        fold = dict(pickle.load(f)[0][0])
    clean = fold["validation"]
    fold["validation"] = [(attack(t), y) for t, y in clean]
    with open(OUT_DIR / f"heldout_{attack.__name__}_set.pkl", "wb") as f:
        pickle.dump([{0: fold}], f)
    changed = np.mean([a[0] != b[0] for a, b in zip(fold["validation"], clean)])
    print(f"heldout_{attack.__name__}: {changed:.0%} of {len(clean)} texts changed")


def build_ood_pickle(D):
    """OOD_PROMPTS complete blocks from the extended dataset's `new` split, stratified by domain."""
    df = pd.read_csv(OOD_SOURCE)
    df = df[df["split"] == "new"]
    assert set(df["model"]) == set(LABELS), "extended dataset labels differ from ours"
    assert not df.duplicated(["prompt_id", "model"]).any()
    complete = df.groupby("prompt_id")["model"].nunique().loc[lambda s: s == len(LABELS)].index
    df = df[df["prompt_id"].isin(complete)]

    prompts = df.drop_duplicates("prompt_id")[["prompt_id", "domain"]]
    chosen, _ = train_test_split(
        prompts, train_size=OOD_PROMPTS, stratify=prompts["domain"], random_state=OOD_SEED
    )
    ood = (
        df[df["prompt_id"].isin(chosen["prompt_id"])]
        .sort_values(["prompt_id", "model"])
        .reset_index(drop=True)
    )
    ood["label"] = ood["model"].map(LABELS.index)

    # No text may also be in our data (the dataset's own 8-gram filter says so; check anyway)
    assert not ood["text"].isin(set(D.train["text"]) | set(D.test["text"])).any()

    sets = {
        0: {
            "training": list(zip(D.train["text"], D.y.tolist())),
            "validation": list(zip(ood["text"], ood["label"].tolist())),
            "training_ids": D.train["id"].tolist(),
            "validation_ids": ood["id"].tolist(),
        }
    }
    with open(OUT_DIR / "ood_set.pkl", "wb") as f:
        pickle.dump([sets], f)
    ood[["id", "prompt_id", "model", "label", "domain", "task_type", "n_words", "text"]].to_csv(
        OUT_DIR / "ood_set.csv", index=False
    )
    with open(ROOT / "shared" / "ood_ids.json", "w") as f:
        json.dump(ood["id"].tolist(), f, indent=1)
    print(
        f"ood: training {len(D.train)}, validation {len(ood)} ({ood['prompt_id'].nunique()} "
        f"prompts; {chosen['domain'].value_counts().to_dict()})"
    )


if __name__ == "__main__":
    D = load_data()
    assert LABELS == D.classes, "task.LABELS must be in shared label order"
    OUT_DIR.mkdir(exist_ok=True)
    BUILDERS = {
        "cv": build_cv_pickle,
        "heldout": build_heldout_pickle,
        "inner": build_inner_pickle,
        "ood": build_ood_pickle,
        "attacks": lambda D: [build_attack_pickle(a) for a in (swap_quotes, remove_em_dashes)],
    }
    for name in sys.argv[1:] or BUILDERS:
        BUILDERS[name](D)
    print(f"written to {OUT_DIR}")
