"""Best part-1 system, for question 4: Qwen3-0.6B-Base layer 14, mean-pooled, prompt-centred, logistic regression.

Same embedding as part1/neural_project.ipynb (step 5/7b): NFC text, windows of 512 tokens, mean over tokens and
windows. Embeddings are cached in part3/data/emb/<name>.npy (CPU: about 10 minutes per 1,000 texts).
Centring uses the true prompt ids (as in the part-1 CV score, 48.7%).
"""

from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

from shared import eval_harness as H
from shared.prompt_groups import prompt_centre
from shared.tokenization import preprocess

MODEL, LAYER = "Qwen/Qwen3-0.6B-Base", 14
CACHE = Path(__file__).resolve().parents[1] / "data" / "emb"
_m = {}


@torch.no_grad()
def _embed(texts, max_len=512, batch_size=8):
    if not _m:
        _m["tok"] = AutoTokenizer.from_pretrained(MODEL)
        model = AutoModel.from_pretrained(MODEL)
        model.layers = model.layers[:LAYER + 1]  # hidden_states[LAYER] is all we need
        _m["model"] = model.eval()
    tok, model = _m["tok"], _m["model"]
    ids = tok([preprocess(t) for t in texts], add_special_tokens=False)["input_ids"]
    chunks = [(d, x[i:i + max_len]) for d, x in enumerate(ids) for i in range(0, max(len(x), 1), max_len)]
    vecs = []
    for i in range(0, len(chunks), batch_size):
        batch = tok.pad({"input_ids": [c for _, c in chunks[i:i + batch_size]]}, return_tensors="pt")
        h = model(**batch, output_hidden_states=True).hidden_states[LAYER].float()
        m = batch["attention_mask"].unsqueeze(-1).float()
        vecs.append(((h * m).sum(1) / m.sum(1)).numpy())
    vecs, owner = np.concatenate(vecs), np.array([d for d, _ in chunks])
    return np.stack([vecs[owner == d].mean(0) for d in range(len(ids))])


def embed(name, texts):
    path = CACHE / f"{name}.npy"
    if not path.exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        np.save(path, _embed(texts))
    return np.load(path)


def fit(D):
    """Logistic regression (nested C) on the centred train split."""
    X = prompt_centre(embed("train", D.train["text"]), D.train["prompt_id"])
    groups = D.train["prompt_id"].to_numpy()
    return H.fit_tuned(H.MODELS["logreg"], X, np.asarray(D.y), groups, np.arange(len(D.y)))[0]


def predict(est, name, texts, prompt_ids):
    return est.predict(prompt_centre(embed(name, texts), prompt_ids))
