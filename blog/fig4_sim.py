"""Fig 6 data: how prompt-centring degrades when a test passage has fewer same-prompt mates.
Train: Qwen3-0.6B-Base L14 mean embeddings, prompt-centred with full groups (as in our best system),
logistic regression with the C the nested tuning picked in that fold (shared/results). Test: each held-out
passage is centred with the mean of itself plus m-1 random passages answering the same prompt.
m = 18 reproduces the full-group setting; m = 1 turns every vector into zero. Repeat 0 of the shared folds.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = str(Path(__file__).resolve().parents[1]) + "/"
full = pd.read_csv(ROOT + "data/name-that-llm/train.csv")
X = np.load(ROOT + "cache/Qwen--Qwen3-0.6B-Base_L14_mean_d5deeba2cd.npy").astype(np.float64)
assert len(X) == len(full)
classes = sorted(full["model"].unique())
y = full["model"].map({c: i for i, c in enumerate(classes)}).to_numpy()
pid = full["prompt_id"].to_numpy()
pos = {i: k for k, i in enumerate(full["id"])}
folds = json.load(open(ROOT + "shared/folds.json"))["repeats"][0]
C_cen = [
    f["params"]["C"]
    for f in json.load(
        open(ROOT + "shared/results/qwen3-base-L14-mean-promptcentred__logreg.json")
    )["folds"]
    if f["repeat"] == 0
]
C_raw = [
    f["params"]["C"]
    for f in json.load(open(ROOT + "shared/results/qwen3-base-L14-mean__logreg.json"))["folds"]
    if f["repeat"] == 0
]


def centre_full(idx):
    Z = X[idx]
    g = pd.Series(pid[idx])
    return Z - pd.DataFrame(Z).groupby(g.values).transform("mean").to_numpy()


def centre_m(idx, m, rng):
    """Each passage minus the mean of itself and m-1 random same-prompt mates (from the test
    fold)."""
    out = np.empty((len(idx), X.shape[1]))
    by_p = pd.Series(np.arange(len(idx))).groupby(pid[idx]).apply(list).to_dict()
    for j, i in enumerate(idx):
        others = [k for k in by_p[pid[i]] if k != j]
        mates = rng.choice(others, size=min(m - 1, len(others)), replace=False) if m > 1 else []
        grp = np.r_[[j], np.asarray(mates, int)]
        out[j] = X[i] - X[idx[grp]].mean(0)
    return out


def logreg(C):
    return Pipeline([("s", StandardScaler()), ("c", LogisticRegression(C=C, max_iter=3000))])


M = [1, 2, 3, 4, 6, 9, 12, 18]
rows = []
for k, f in enumerate(folds):
    tr = np.array([pos[i] for i in f["train"]])
    te = np.array([pos[i] for i in f["test"]])
    raw = logreg(C_raw[k]).fit(X[tr], y[tr])
    r = balanced_accuracy_score(y[te], raw.predict(X[te]))
    cen = logreg(C_cen[k]).fit(centre_full(tr), y[tr])
    full_score = balanced_accuracy_score(y[te], cen.predict(centre_full(te)))
    for m in M:
        for s in range(3):
            acc = balanced_accuracy_score(
                y[te], cen.predict(centre_m(te, m, np.random.default_rng(100 * m + s)))
            )
            rows.append(
                {"fold": k, "m": m, "seed": s, "centred": acc, "raw": r, "centred_full": full_score}
            )
    print(
        k,
        f"raw {r:.3f} full {full_score:.3f}",
        {
            m: round(np.mean([x["centred"] for x in rows if x["fold"] == k and x["m"] == m]), 3)
            for m in M
        },
        flush=True,
    )
pd.DataFrame(rows).to_csv(ROOT + "blog/fig4_texts_per_prompt.csv", index=False)
