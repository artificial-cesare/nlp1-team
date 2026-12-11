"""Eta-squared (between-group share of total variance, summed over dimensions) of each text embedding,
grouped by prompt and by model, before and after prompt-centring. Train split (120 prompts), as in part 2."""
import numpy as np, pandas as pd, json
from pathlib import Path
from sklearn.model_selection import GroupShuffleSplit
import sys
ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1]
full = pd.read_csv(ROOT / "data/name-that-llm/train.csv")
tr, _ = next(GroupShuffleSplit(n_splits=1, train_size=0.8, random_state=42).split(full, full["model"], full["prompt_id"]))
EMB = {"Qwen3-0.6B-Base, layer 14": "Qwen--Qwen3-0.6B-Base_L14_mean_d5deeba2cd.npy",
       "Qwen3-0.6B-Base, layer 28": "Qwen--Qwen3-0.6B-Base_L28_mean_d5deeba2cd.npy",
       "LUSR": "LUSR_mean_d5deeba2cd.npy",
       "Qwen3-Embedding": "Qwen3-Embedding-0.6B_native_d5deeba2cd.npy"}
def eta2(X, g):
    mu = X.mean(0); m = pd.DataFrame(X).groupby(np.asarray(g)).transform("mean").to_numpy()
    return float(((m - mu) ** 2).sum() / ((X - mu) ** 2).sum())
def centre(X, g):
    return X - pd.DataFrame(X).groupby(np.asarray(g)).transform("mean").to_numpy()
D = full.iloc[tr]; P, M = D["prompt_id"].to_numpy(), D["model"].to_numpy(); N = len(D)
rows = []
for name, f in EMB.items():
    X = np.load(ROOT / "cache" / f).astype(np.float64)[tr]
    for scale in ("raw", "standardised"):
        Z = X if scale == "raw" else (X - X.mean(0)) / X.std(0)
        rows.append({"embedding": name, "scale": scale, "prompt": eta2(Z, P), "model": eta2(Z, M),
                     "model_after_centring": eta2(centre(Z, P), M)})
out = pd.DataFrame(rows)
print(f"N={N}, prompts={len(set(P))}, chance prompt={(len(set(P))-1)/(N-1):.3f}, model={17/(N-1):.3f}")
print(out.round(3).to_string())
out.to_csv(Path(__file__).resolve().parent / "fig2_eta2.csv", index=False)
