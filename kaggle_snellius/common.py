"""Helpers shared by the Snellius scripts: texts, devices, length-sorted batches, mean pooling."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch

from shared.data import ROOT, load_data
from shared.tokenization import preprocess

OUT = ROOT / "outputs" / "kaggle"


def device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def dtype(dev: str) -> torch.dtype:
    """bf16 weights and autocast on the GPU nodes; fp32 elsewhere (laptop tests)."""
    return torch.bfloat16 if dev == "cuda" else torch.float32


def slug(model_id: str) -> str:
    return model_id.replace("/", "--")


def labelled():
    """All 2,699 labelled passages (train.csv: our train AND held-out split), NFC-normalised, in file order."""
    full = load_data().full
    return full["id"].to_numpy(), [preprocess(t) for t in full["text"]]


def tokenize(tok, texts, max_len: int):
    """Token ids per text (the tokeniser's own special tokens), truncated at max_len."""
    return tok(list(texts), truncation=True, max_length=max_len)["input_ids"]


def pad(ids: list[list[int]], pad_id: int, dev: str):
    """Right-padded (input_ids, attention_mask) on dev."""
    n = max(len(x) for x in ids)
    inp = torch.full((len(ids), n), pad_id, dtype=torch.long)
    mask = torch.zeros((len(ids), n), dtype=torch.long)
    for i, x in enumerate(ids):
        inp[i, : len(x)] = torch.as_tensor(x)
        mask[i, : len(x)] = 1
    return inp.to(dev), mask.to(dev)


def by_length(ids: list[list[int]], batch_size: int):
    """Batches of positions, longest first (an out-of-memory error shows up at once), each of similar length."""
    order = np.argsort([-len(x) for x in ids], kind="stable")
    for i in range(0, len(order), batch_size):
        yield order[i : i + batch_size]


def mean_pool(h: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    m = mask.unsqueeze(-1).to(h.dtype)
    return (h * m).sum(1) / m.sum(1)


class Progress:
    def __init__(self, total: int, label: str):
        self.total, self.label, self.t0, self.next = total, label, time.time(), 0.1

    def update(self, done: int) -> None:
        if done / self.total >= self.next or done == self.total:
            s = time.time() - self.t0
            print(f"  {self.label}: {done:,}/{self.total:,} in {s:.0f}s (eta {s / done * (self.total - done):.0f}s)",
                  flush=True)
            self.next += 0.1


def save_npz(path: Path, **arrays) -> None:
    """np.savez with text arrays stored as fixed-width unicode, so np.load needs no pickle."""
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {k: np.asarray(v).astype(str) if np.asarray(v).dtype == object else v for k, v in arrays.items()}
    np.savez(path, **arrays)
    print(f"wrote {path} ({path.stat().st_size / 1e6:.0f} MB)", flush=True)
