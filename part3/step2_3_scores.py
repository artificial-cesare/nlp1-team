"""Questions 2-3: score the fine-tuning runs on the inner split and compare them with every other
system on the same texts.

Run from the repo root after copying the Snellius outputs (part3/README.md):
    uv run python part3/step2_3_scores.py

Reads part3/predictions/ft/inner/*.json and part3/adapters/inner/<run>/*/{meta_data,
trainer_log_history}.json (question 2), step 1's prompting predictions in part3/predictions/ and
the part 1-2 results in shared/results/ (question 3). The other systems are scored on the inner
split's 360 validation texts through their out-of-fold predictions (CV repeat 0), so every number
is on the same texts. Intervals: 95% bootstrap over the 20 validation prompts (2,000 draws).
"""

import glob
import json
import pickle
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import recall_score

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "part3")]
from shared.data import load_data  # noqa: E402
from shared.eval_harness import inner_split, load_folds  # noqa: E402
from utils.eval_analysis_utils import llm_scores  # noqa: E402

PRED = ROOT / "part3" / "predictions"
ADAPTERS = ROOT / "part3" / "adapters" / "inner"
PART12 = {  # label -> shared/results file
    "Qwen3-0.6B L14 probe, prompt-centred (P1 best)": "qwen3-base-L14-mean-promptcentred__logreg",
    "Qwen3-0.6B L14 probe, raw (P1)": "qwen3-base-L14-mean__logreg",
    "fastText mean+func MLP, prompt-centred (P2 best)": "ft-crawl-mean+func-promptcentred__mlp-256",
    "LSTM fastText, prompt-centred (P2)": "ft-crawl-lstm-h256-l1-d0.2-trainemb-centred__linear",
    "char 2-4-grams (P1 baseline)": "char-2-4grams__logreg",
}
PROMPTING = ["qwen-0.5b-instruct_0-shot-minimal", "qwen-0.5b-instruct_0-shot-minimal-score",
             "llama-1b-instruct_0-shot-minimal"]


def main():
    D = load_data()
    inner = pickle.load(open(ROOT / "part3" / "data" / "inner_set.pkl", "rb"))[0][0]
    _, _, tr, _ = next(iter(load_folds(D.train["id"].tolist(), repeats=1)))
    _, idx = inner_split(np.asarray(tr), D.groups)
    idx = np.asarray(idx)
    texts = [t for t, _ in inner["validation"]]
    assert list(D.train["text"].iloc[idx]) == texts, "inner split changed"
    y = D.y[idx]
    groups = D.train["prompt_id"].iloc[idx].to_numpy()
    rng = np.random.default_rng(0)
    ug = np.unique(groups)
    boot = [np.concatenate([np.flatnonzero(groups == g) for g in rng.choice(ug, len(ug))])
            for _ in range(2000)]

    def bacc(p, s=slice(None)):
        return recall_score(y[s], p[s], labels=range(18), average="macro", zero_division=0)

    def ci(p):
        b = [bacc(p, s) for s in boot]
        return np.percentile(b, 2.5), np.percentile(b, 97.5)

    # ---- question 2: the tuning runs ----
    rows, preds = [], {}
    for f in sorted((PRED / "ft" / "inner").glob("*.json")):
        run = re.search(r"ft-(.*)_0-shot", f.name).group(1)
        d = json.load(open(f)).values()
        t2p = {v["sentence"]: v["predicted_label"] for v in d}
        p = np.array([t2p[t] for t in texts])
        preds[run] = p
        fold_dir = next((ADAPTERS / run).glob("*-fold-0"))
        m = json.load(open(fold_dir / "meta_data.json"))
        h = json.load(open(fold_dir / "trainer_log_history.json"))
        names = Counter(p.tolist())
        lo, hi = ci(p)
        rows.append({
            "run": run, "bal_acc": 100 * bacc(p), "ci_lo": 100 * lo, "ci_hi": 100 * hi,
            "unreadable": 100 * llm_scores(y, p)["parse_failure_rate"],
            "n_names": len(names), "top_share": 100 * names.most_common(1)[0][1] / len(p),
            "params": m["trainable_params"], "params_pct": 100 * m["trainable_params"] / m["total_params"],
            "train_s": m["train_seconds"], "peak_gb": m["peak_gpu_mem_gb"], "adapter_mb": m["adapter_mb"],
            "val_loss": " → ".join(f"{x['eval_loss']:.3f}" for x in h if "eval_loss" in x),
        })
    q2 = pd.DataFrame(rows).sort_values("bal_acc", ascending=False)
    print("Question 2: tuning runs (inner split, 360 validation texts, seed 0)")
    print(q2.round(2).to_string(index=False))

    base = preds["lora-r8-e3-s0"]
    print("\nPaired bootstrap differences (pp, 95% interval)")
    for a, b in [("lora-all-r8-e3-s0", None), ("lora-r8-e5-s0", None), ("lora-r64-e3-s0", None),
                 ("lora-all-r8-e3-s0", "lora-r8-e5-s0")]:
        pb = preds[b] if b else base
        d = np.array([bacc(preds[a], s) - bacc(pb, s) for s in boot]) * 100
        print(f"  {a} - {b or 'lora-r8-e3-s0'}: {d.mean():+.1f} [{np.percentile(d, 2.5):+.1f}, "
              f"{np.percentile(d, 97.5):+.1f}]")

    # ---- question 3: everything on the same texts ----
    print("\nQuestion 3: all systems on the same 360 texts")
    out = []
    for label, f in PART12.items():
        r = json.load(open(ROOT / "shared" / "results" / f"{f}.json"))
        p = np.array(r["oof_pred"])[idx]
        cv = 100 * np.mean([x["balanced_accuracy"] for x in r["folds"]])
        out.append((label, 100 * bacc(p), *(100 * v for v in ci(p)), cv))
    for run in PROMPTING:
        t2p = {}
        for f in glob.glob(str(PRED / f"{run}_[0-4].json")):
            for v in json.load(open(f)).values():
                t2p[v["sentence"]] = v.get("greedy_label", v["predicted_label"])
        p = np.array([t2p[t] for t in texts])
        out.append((run, 100 * bacc(p), *(100 * v for v in ci(p)), np.nan))
    for run in ["lora-all-r8-e3-s0", "ia3-e3-lr3e-3-s0"]:
        out.append((f"ft {run}", 100 * bacc(preds[run]), *(100 * v for v in ci(preds[run])), np.nan))
    q3 = pd.DataFrame(out, columns=["system", "bal_acc_same_texts", "ci_lo", "ci_hi", "cv_mean"])
    print(q3.sort_values("bal_acc_same_texts", ascending=False).round(1).to_string(index=False))


if __name__ == "__main__":
    main()
