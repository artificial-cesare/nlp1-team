"""Frozen hidden states and likelihood features from a causal LM (next-steps.md C2 and C3).

Per passage, from one forward pass:
  - hidden: the mean-pooled hidden state of every layer (index 0 = token embeddings, as in the notebook's step 5,
    where Qwen3-0.6B-Base layer 14 gave our best 48.7%);
  - lm: 7 likelihood features of the LM's next-token predictions (LM_NAMES). A model tends to find text from its
    own family less surprising.

From the repo root:
    python -m kaggle_snellius.embed_frozen --model_id Qwen/Qwen3-1.7B-Base [--external]

Writes outputs/kaggle/frozen/<model>/labelled.npz: ids, hidden (n, layers+1, d) float16, lm (n, 7), lm_names, for
all 2,699 labelled passages (train.csv; the held-out split is in it, so select rows by id). --external adds
external_train.npz and external_val.npz with 3 layers only (`layers` gives which), to fit classifiers on more data.
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from kaggle_snellius.common import OUT, Progress, by_length, device, dtype, labelled, mean_pool, pad, save_npz, slug, tokenize
from shared.external import load_external
from shared.tokenization import preprocess

LM_NAMES = ["surprisal_mean", "surprisal_std", "entropy_mean", "surprisal_minus_entropy", "log_rank_mean",
            "top1_rate", "top10_rate"]


def lm_features(logits: torch.Tensor, ids: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """(batch, 7) features of the predictions of tokens 2..n from their prefixes (nats; padding ignored)."""
    logp = torch.log_softmax(logits[:, :-1].float(), -1)
    target = ids[:, 1:]
    valid = (mask[:, 1:] * mask[:, :-1]).float()
    lp_true = logp.gather(-1, target.unsqueeze(-1)).squeeze(-1)
    surprisal = -lp_true
    entropy = -(logp.exp() * logp).sum(-1)
    rank = (logp > lp_true.unsqueeze(-1)).sum(-1).float()
    n = valid.sum(1).clamp(min=1)
    mean = lambda x: (x * valid).sum(1) / n
    s_mean = mean(surprisal)
    s_std = (mean((surprisal - s_mean[:, None]) ** 2)).sqrt()
    return torch.stack([s_mean, s_std, mean(entropy), mean(surprisal - entropy), mean(torch.log1p(rank)),
                        mean((rank == 0).float()), mean((rank < 10).float())], 1)


@torch.no_grad()
def embed(model, tok, texts, layers, batch_size: int, max_len: int, dev: str, label: str):
    """(hidden (n, len(layers), d) float16, lm (n, 7) float32) for texts, in input order."""
    ids = tokenize(tok, texts, max_len)
    print(f"{label}: {len(ids):,} texts, {sum(len(x) >= max_len for x in ids)} truncated at {max_len} tokens", flush=True)
    hidden = np.zeros((len(ids), len(layers), model.config.get_text_config().hidden_size), dtype=np.float16)
    lm = np.zeros((len(ids), len(LM_NAMES)), dtype=np.float32)
    prog, done = Progress(len(ids), label), 0
    for pos in by_length(ids, batch_size):
        inp, mask = pad([ids[i] for i in pos], tok.pad_token_id, dev)
        out = model(input_ids=inp, attention_mask=mask, output_hidden_states=True)
        hidden[pos] = torch.stack([mean_pool(out.hidden_states[l].float(), mask) for l in layers], 1).cpu().numpy()
        lm[pos] = lm_features(out.logits, inp, mask).cpu().numpy()
        done += len(pos)
        prog.update(done)
    return hidden, lm


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model_id", required=True)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--max_len", type=int, default=512)
    ap.add_argument("--external", action="store_true", help="also embed the external train and val sets (3 layers)")
    ap.add_argument("--limit", type=int, help="first N passages only (quick tests)")
    a = ap.parse_args()

    dev = device()
    out_dir = OUT / "frozen" / slug(a.model_id)
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(a.model_id)
    tok.padding_side = "right"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(a.model_id, dtype=dtype(dev)).to(dev).eval()
    text_cfg = model.config.get_text_config()  # multimodal models (Gemma 4) keep the LM's sizes in text_config
    n_layers = text_cfg.num_hidden_layers
    print(f"{a.model_id} on {dev}: {n_layers} layers, d = {text_cfg.hidden_size}, "
          f"loaded in {time.time() - t0:.0f}s", flush=True)

    ids, texts = labelled()
    ids, texts = ids[: a.limit], texts[: a.limit]
    all_layers = list(range(n_layers + 1))
    hidden, lm = embed(model, tok, texts, all_layers, a.batch_size, a.max_len, dev, "labelled")
    save_npz(out_dir / "labelled.npz", ids=ids, hidden=hidden, lm=lm, lm_names=LM_NAMES, layers=all_layers)

    if a.external:
        ext_layers = [n_layers // 4, n_layers // 2, 3 * n_layers // 4]
        for name, df in zip(("external_train", "external_val"), load_external()):
            df = df.iloc[: a.limit]
            hidden, lm = embed(model, tok, [preprocess(t) for t in df["text"]], ext_layers, a.batch_size, a.max_len,
                               dev, name)
            save_npz(out_dir / f"{name}.npz", ids=df["id"].to_numpy(), hidden=hidden, lm=lm, lm_names=LM_NAMES,
                     layers=ext_layers)

    info = {"model_id": a.model_id, "device": dev, "dtype": str(dtype(dev)), "max_len": a.max_len,
            "seconds": round(time.time() - t0), "peak_gpu_gb": torch.cuda.max_memory_allocated() / 1e9 if dev == "cuda" else None}
    (out_dir / "info.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info), flush=True)


if __name__ == "__main__":
    main()
