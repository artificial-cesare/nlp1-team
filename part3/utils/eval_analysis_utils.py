import json
import os
import sys
from pathlib import Path

import numpy as np
from datasets import load_dataset
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from shared import eval_harness as H  # noqa: E402
from shared.data import load_data  # noqa: E402


def evaluate_predictions(output_path, model_name, instruction_type, print_results=True):
    """A function that processes the predictions given the path you have used to save the
    predictions and the model name and instruction type you have used, and returns the
    classification scores for each assessed fold."""
    predictions = os.listdir(output_path)
    predictions = [
        p
        for p in predictions
        if (model_name + "_") in p and instruction_type in p and not p.endswith("_demos.json")
    ]

    # Load predictions
    predictions_list = [
        (p.split("_")[-1].replace(".json", ""), json.load(open(f"{output_path}/{p}")))
        for p in predictions
    ]

    dict_performance = {}
    p = []
    for i in range(len(predictions_list)):
        fold, predictions = predictions_list[i]
        p.append(predictions)

        preds = []
        gold = []
        for v in predictions.values():
            preds.append(v["predicted_label"])
            gold.append(v["label"])

        dict_performance[fold] = {
            "accuracy": accuracy_score(gold, preds),
            "precision": precision_score(gold, preds, average="macro"),
            "recall": recall_score(gold, preds, average="macro"),
            "f1": f1_score(gold, preds, average="macro"),
        }

    if print_results:
        for fold, result in dict_performance.items():
            print(f"Fold {fold}:")
            print(f"Accuracy: {result['accuracy']}")
            print(f"Precision: {result['precision']}")
            print(f"Recall: {result['recall']}")
            print(f"F1: {result['f1']}")
            print("--------------------------------")

    return dict_performance


def llm_scores(y_true, y_pred, n_classes=18):
    """Shared metrics for LLM predictions, where -1 means the output could not be parsed.

    -1 counts as wrong. macro-F1 is taken over the 18 real labels only: H.scores would treat -1
    as a 19th class with F1 = 0 and lower macro-F1 by a factor 18/19.
    """
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    labels = list(range(n_classes))
    return {
        # balanced accuracy = mean recall over the 18 classes (no sklearn warning about the -1 "class")
        "balanced_accuracy": recall_score(
            y_true, y_pred, labels=labels, average="macro", zero_division=0
        ),
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0),
        "parse_failure_rate": float(np.mean(y_pred == -1)),
    }


def predictions_to_result(pred_dir, model_name, instruction_type, name=None, strict=True):
    """Turn generate.py's per-fold prediction files into a shared/results result dict.

    Reads {pred_dir}/{model_name}_{instruction_type}_{k}.json for every CV fold k that exists (exact
    file names) and maps each prediction back to its row of the train split, using the shared folds
    (repeat 0), as in shared_setup.py. Then H.compare, A.results_table etc. work unchanged.
    Does not save: call H.save_result(res) for runs worth keeping.

    strict=True (the main score) uses each text's greedy answer, so an answer that was unreadable
    before any retry counts as wrong and parse_failure_rate is the greedy failure rate.
    strict=False uses the answer after generate.py's sampled retries. Files without
    "greedy_label" (scoring runs, older runs) give the same result either way.

    Caveats:
    - oof_pred = -1 means "unparsable" or "fold not run". A.family_errors and A.misclassified read
      -1 as D.classes[-1] (qwen3.8-max): filter oof_pred >= 0 for them and report the failure rate.
    - Give each configuration (k, seed, instruction) its own --output_path or name, otherwise
      files and results overwrite each other.
    - Scoring runs (generate.py --framing score) are read with instruction_type "0-shot-score" or
      "few-shot-score". Their oof_proba is the softmax of the 18 mean log-probabilities: a
      normalised score (per-token geometric-mean probability), not a calibrated probability.
      Vote runs (generate.py --num_samples N) get the vote shares as oof_proba. Plain generation
      runs have neither, so their oof_proba stays zeros.
    """
    D = load_data()
    folds = H.load_folds(D.train["id"].tolist(), repeats=1)
    texts = D.train["text"].to_numpy()

    oof_pred = np.full(len(D.train), -1)
    oof_proba = np.zeros((len(D.train), len(D.classes)))
    rows = []
    for r, k, tr, te in folds:
        path = Path(pred_dir) / f"{model_name}_{instruction_type}_{k}.json"
        if not path.exists():
            continue
        preds = json.loads(path.read_text())
        assert len(preds) == len(te), f"fold {k}: {len(preds)} predictions for {len(te)} texts"
        for i, row in enumerate(te):
            p = preds[str(i)]
            assert (
                p["sentence"] == texts[row] and p["label"] == D.y[row]
            ), f"fold {k}, item {i}: wrong order"
            oof_pred[row] = (
                p.get("greedy_label", p["predicted_label"]) if strict else p["predicted_label"]
            )
            if "label_scores" in p:  # scoring run: softmax over the 18 label scores
                scores = np.asarray(p["label_scores"])
                oof_proba[row] = np.exp(scores - scores.max()) / np.exp(scores - scores.max()).sum()
            elif "vote_counts" in p:  # vote run: share of readable samples per class
                counts = np.asarray(p["vote_counts"], dtype=float)
                if counts.sum() > 0:
                    oof_proba[row] = counts / counts.sum()
        rows.append(
            {
                "repeat": r,
                "fold": k,
                **llm_scores(D.y[te], oof_pred[te]),
                "n_test": len(te),
                "n_total": len(tr) + len(te),
            }
        )

    assert rows, f"no prediction files for {model_name}_{instruction_type} in {pred_dir}"
    if len(rows) < len(folds):
        print(
            f"note: {len(rows)} of {len(folds)} folds found; fine for a table, "
            "but H.compare needs every fold of the baseline"
        )
    return {
        # the after-retries score gets its own name, so saving it doesn't overwrite the strict one
        "name": name or f"{model_name}/{instruction_type}" + ("" if strict else "-retries"),
        "model": "llm",
        "folds": rows,
        "oof_pred": oof_pred,
        "oof_proba": oof_proba,
        "seconds": float("nan"),  # generate.py does not time runs
        "runs": 1,
        "config": {
            "llm": model_name,
            "instruction_type": instruction_type,
            "pred_dir": str(pred_dir),
            "strict": strict,
        },
    }
