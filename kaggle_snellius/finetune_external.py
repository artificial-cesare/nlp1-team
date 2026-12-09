"""Train a "reader" (LLM + classification head) in two stages (kaggle-strategy.md step 2, kaggle-roadmap.md step 1).

Stage 1 trains on the external passages only and early-stops on the external validation set, so it never sees our
2,699 passages: its head's predictions on all of them are honest, and its pooled vectors can feed a per-fold
classifier. Stage 2 (--init_from) continues on our passages, once per CV fold (--train_on fold0..fold4, giving
out-of-fold predictions) and once on all 2,699 (--train_on all, the model for the Kaggle notebook).
Score either with `python -m kaggle_snellius.score --head ...`.

Model: a pretrained encoder (LUSR: full fine-tuning) or decoder LM (Qwen: LoRA on all linear layers), cut after
`--layer` layers (the forum and our probes find middle layers best; cutting also saves time and memory), mean
pooling, linear 18-way head. Options:
  --batching prompt   each batch holds whole prompts (chunks of at most --prompt_cap answers; 5-10 prompts per
                      batch), so sibling models answer the same prompt inside a batch (next-steps B5). Every row is
                      used once per epoch, as with random batches; chunks are packed to give rows SupCon positives
  --supcon_weight w   adds w x supervised contrastive loss on the pooled vectors, positive = same model; in prompt
                      batches the siblings on the same prompt are the hard negatives (strategy step 2)
  --proj_dim k        SupCon on a 2-layer MLP projection (d -> d -> k) of the pooled vector instead of on it
  --supcon_family w   same-family other models are SupCon positives with weight w (DeTeCtive-style weak positives)
  --family_weight w   adds w x cross-entropy of a 6-way family head (next-steps B4)
  --centre            subtract each prompt's in-batch mean before the head (step 7b inside the network). The head
                      then needs prompt groups at test time, which Kaggle's test does not have: course CV only
  --kimi_high_only    external Kimi rows generated with reasoning on only (forum: +0.09 to +0.17 Kimi recall)
Loss: class-weighted cross-entropy (external classes are unequal; Kaggle scores balanced accuracy).

From the repo root:
    python -m kaggle_snellius.finetune_external --tag q3-8b --model_id Qwen/Qwen3-8B-Base --layer 24 --lora_r 16 --lr 2e-4
    python -m kaggle_snellius.finetune_external --tag q3-8b-fold0 --init_from q3-8b --train_on fold0 --lr 5e-5
    python -m kaggle_snellius.finetune_external --tag q3-8b --embed_only      # redo the embeddings from a saved run

Writes outputs/kaggle/finetune/<tag>/:
  settings.json, trained.pt    the trained weights (LoRA + heads, or encoder + heads): `load_trained(run_dir)`
  history.json                 loss and external-val scores per evaluation, time, peak GPU memory
  labelled.npz                 ids, pooled (n, d) uncentred, head_W, head_b: all 2,699 labelled passages
  external_val.npz             the same for the external validation set, plus its prompt ids and labels
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import balanced_accuracy_score
from transformers import AutoConfig, AutoModel, AutoModelForCausalLM, AutoTokenizer, get_linear_schedule_with_warmup

from kaggle_snellius.common import OUT, by_length, device, dtype, labelled, mean_pool, pad, save_npz, tokenize
from shared import eval_harness as H
from shared.data import FAMILIES, family, load_data
from shared.external import load_external
from shared.tokenization import preprocess

CLASSES = load_data().classes
GEMINI_PAIRS = "c0nn1e/ntl-gemini-37-38-flash-matched-pairs"  # open-pool rows from this dataset (`--sources`)
FAMILY_OF = torch.tensor([FAMILIES.index(family(c)) for c in CLASSES])


# --------------------------------------------------------------------------- model
class Net(nn.Module):
    """Encoder cut after `layer` layers + mean pooling + linear heads. readout "last" pools the last kept layer;
    "mix" pools every kept layer, standardises each pooled vector (layer norm without weights) and mixes them with
    learned softmax weights (multi-layer readout, as in the public readers). attn: transformers' attention
    implementation; "sdpa" (the default) is PyTorch's fused scaled_dot_product_attention (FlashAttention kernels)."""

    def __init__(self, model_id: str, layer: int | None, lora_r: int, head_dropout: float, dev: str,
                 readout: str = "last", attn: str = "sdpa", proj_dim: int = 0):
        super().__init__()
        dt = dtype(dev) if lora_r else torch.float32
        archs = AutoConfig.from_pretrained(model_id).architectures or []
        if any(x.endswith(("ForCausalLM", "ForConditionalGeneration")) for x in archs):  # decoder body, text only
            enc = AutoModelForCausalLM.from_pretrained(model_id, dtype=dt, attn_implementation=attn).model
        else:  # (no LM head and, for Qwen3.5+, no vision tower)
            enc = AutoModel.from_pretrained(model_id, dtype=dt, attn_implementation=attn)
        if layer:
            if hasattr(enc, "layers"):  # decoder LM: also drop the final norm, so we pool layer `layer`'s output,
                enc.layers = enc.layers[:layer]  # the vector the frozen embeddings used
                enc.norm = nn.Identity()
            else:
                enc.encoder.layer = enc.encoder.layer[:layer]
            enc.config.num_hidden_layers = layer
        n_layers = enc.config.num_hidden_layers
        if lora_r:
            from peft import LoraConfig, get_peft_model

            enc = get_peft_model(enc, LoraConfig(r=lora_r, lora_alpha=2 * lora_r, lora_dropout=0.05,
                                                 target_modules="all-linear"))
        self.enc, self.readout = enc, readout
        d = enc.config.hidden_size
        if readout == "mix":
            self.mix = nn.Parameter(torch.zeros(n_layers))  # layers 1..n_layers, equal weights at the start
        self.drop = nn.Dropout(head_dropout)
        self.head = nn.Linear(d, len(CLASSES))
        self.family_head = nn.Linear(d, len(FAMILIES))
        # SupCon projection head (Khosla et al.: an MLP, the loss acts on its output); 0 = SupCon on the pooled vector
        self.proj = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Linear(d, proj_dim)) if proj_dim else None

    def pooled(self, ids, mask):
        out = self.enc(input_ids=ids, attention_mask=mask, output_hidden_states=self.readout == "mix")
        if self.readout == "last":
            return mean_pool(out.last_hidden_state, mask).float()
        P = torch.stack([F.layer_norm(mean_pool(h, mask).float(), h.shape[-1:]) for h in out.hidden_states[1:]])
        return (torch.softmax(self.mix, 0)[:, None, None] * P).sum(0)

    def trainable_state(self) -> dict:
        names = {n for n, p in self.named_parameters() if p.requires_grad}
        return {k: v.detach().to("cpu", copy=True) for k, v in self.state_dict().items() if k in names}


def load_trained(run_dir: Path, dev: str | None = None) -> tuple[Net, AutoTokenizer, dict]:
    """Rebuild a trained Net from run_dir (settings.json + trained.pt) and the base model on the Hugging Face hub."""
    dev = dev or device()
    s = json.loads((run_dir / "settings.json").read_text())
    net = Net(s["model_id"], s["layer"], s["lora_r"], s["head_dropout"], dev, s.get("readout", "last"),
              s.get("attn", "sdpa"), s.get("proj_dim", 0))
    load_weights(net, run_dir / "trained.pt")
    return net.to(dev).eval(), AutoTokenizer.from_pretrained(s["model_id"]), s


def load_weights(net: Net, path: Path) -> None:
    """Load a trained.pt into net; fail unless it holds exactly net's trainable parameters."""
    state = torch.load(path, map_location="cpu")
    missing = set(net.trainable_state()) - set(state)
    unexpected = net.load_state_dict(state, strict=False).unexpected_keys
    assert not missing and not unexpected, f"{path} does not match the model: {sorted(missing | set(unexpected))[:3]}"


# --------------------------------------------------------------------------- losses
def centre(z: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
    """z minus the mean of the rows with the same group id g."""
    _, inv = torch.unique(g, return_inverse=True)
    sums = torch.zeros(int(inv.max()) + 1, z.shape[1], device=z.device, dtype=z.dtype).index_add_(0, inv, z)
    return z - (sums / torch.bincount(inv).unsqueeze(1))[inv]


def supcon(z: torch.Tensor, y: torch.Tensor, tau: float, fam: torch.Tensor | None = None,
           fam_weight: float = 0.0) -> torch.Tensor:
    """Supervised contrastive loss (Khosla et al. 2020, L_out): positives = other rows with the same label, weight 1.
    With fam_weight > 0, other models of the same family (fam: family id per row) are weak positives with that
    weight (as in DeTeCtive's multi-level loss); they stay in the denominator too, so same-model rows still rank first."""
    z = F.normalize(z, dim=1)
    eye = torch.eye(len(y), dtype=torch.bool, device=z.device)
    logprob = torch.log_softmax((z @ z.T / tau).masked_fill(eye, -torch.inf), 1).masked_fill(eye, 0)
    w = ((y[:, None] == y[None, :]) & ~eye).float()
    if fam_weight and fam is not None:
        w = w + fam_weight * ((fam[:, None] == fam[None, :]) & (y[:, None] != y[None, :])).float()
    has = w.sum(1) > 0
    if not has.any():
        return z.sum() * 0
    return -((w * logprob).sum(1)[has] / w.sum(1)[has]).mean()


# --------------------------------------------------------------------------- batches
def random_batches(lengths: np.ndarray, batch_size: int, rng, chunk: int = 50):
    """Shuffled batches of similar length (less padding): shuffle, sort each run of `chunk` batches by length,
    cut it into batches, then shuffle the batches."""
    perm, out = rng.permutation(len(lengths)), []
    for i in range(0, len(perm), batch_size * chunk):
        part = perm[i : i + batch_size * chunk]
        part = part[np.argsort(lengths[part], kind="stable")]
        out += [part[j : j + batch_size] for j in range(0, len(part), batch_size)]
    return [out[k] for k in rng.permutation(len(out))]


def prompt_batches(prompt_ids: np.ndarray, y: np.ndarray, batch_size: int, cap: int, rng, window: int = 256):
    """Batches of whole prompt chunks, every row exactly once per epoch (as random batches).

    A prompt's rows, in random order, are cut into chunks of at most `cap` (rows without a prompt id are chunks of
    one), so siblings answering the same prompt meet inside a batch. A batch starts from the oldest unused chunk and
    is filled greedily from the next `window` chunks, preferring the chunk that gives the most rows a same-label
    partner (a SupCon positive, which must come from another prompt since a prompt rarely has two answers by one
    model). Each row counts once, so rare classes are not crowded out."""
    groups = {}
    for i in rng.permutation(len(prompt_ids)):
        groups.setdefault(prompt_ids[i] or f"_row{i}", []).append(i)
    chunks = [g[j : j + cap] for g in groups.values() for j in range(0, len(g), cap)]
    chunks = [chunks[k] for k in rng.permutation(len(chunks))]
    n_cls = int(y.max()) + 1
    with_pos = lambda n: np.where(n >= 2, n, 0)  # rows of one label that have a positive, from that label's count
    counts = [np.bincount(y[c], minlength=n_cls) for c in chunks]
    out, pool, nxt = [], [], 0
    while pool or nxt < len(chunks):
        while len(pool) < window and nxt < len(chunks):
            pool.append(nxt)
            nxt += 1
        k = pool.pop(0)
        batch, cnt = list(chunks[k]), counts[k].copy()
        while pool:
            room, best, best_gain = batch_size - len(batch), None, -1
            base = with_pos(cnt)
            for j, k in enumerate(pool):
                if len(chunks[k]) <= room:
                    gain = int((with_pos(cnt + counts[k]) - base).sum())
                    if gain > best_gain:
                        best, best_gain = j, gain
            if best is None:
                break
            k = pool.pop(best)
            batch += chunks[k]
            cnt += counts[k]
            if nxt < len(chunks):
                pool.append(nxt)
                nxt += 1
        out.append(np.array(batch))
    return [out[i] for i in rng.permutation(len(out))]


def batch_stats(batches, y: np.ndarray, prompt_ids: np.ndarray) -> dict:
    """What SupCon sees: share of rows with a same-label positive, mean positives, share of rows with a same-family
    sibling (another model) on the same prompt, prompts per batch."""
    fam = FAMILY_OF.numpy()[y]
    has, npos, sib, nprom = [], [], [], []
    for b in batches:
        yb, pb, fb = y[b], prompt_ids[b], fam[b]
        same = yb[:, None] == yb[None, :]
        np.fill_diagonal(same, False)
        has.append(same.any(1))
        npos.append(same.sum(1))
        sib.append(((pb[:, None] == pb[None, :]) & (pb[:, None] != "") & (fb[:, None] == fb[None, :])
                    & (yb[:, None] != yb[None, :])).any(1))
        nprom.append(len(set(pb)))
    return {"rows_with_positive": float(np.concatenate(has).mean()), "mean_positives": float(np.concatenate(npos).mean()),
            "rows_with_sibling_on_prompt": float(np.concatenate(sib).mean()), "prompts_per_batch": float(np.median(nprom)),
            "rows_per_epoch": int(sum(len(b) for b in batches))}


# --------------------------------------------------------------------------- embedding and evaluation
@torch.no_grad()
def embed(net: Net, tok, texts, max_len: int, dev: str, batch_size: int = 64) -> np.ndarray:
    net.eval()
    ids = tokenize(tok, texts, max_len)
    out = np.zeros((len(ids), net.head.in_features), dtype=np.float32)
    for pos in by_length(ids, batch_size):
        inp, mask = pad([ids[i] for i in pos], tok.pad_token_id, dev)
        with torch.autocast(dev, dtype=dtype(dev), enabled=dev == "cuda"):
            out[pos] = net.pooled(inp, mask).cpu().numpy()
    return out


def head_logits(net: Net, Z: np.ndarray, groups=None) -> np.ndarray:
    """Head logits for pooled vectors Z, centred within `groups` first if given."""
    z = torch.as_tensor(Z)
    if groups is not None:
        z = centre(z, torch.as_tensor(np.unique(groups, return_inverse=True)[1]))
    W, b = net.head.weight.detach().float().cpu(), net.head.bias.detach().float().cpu()
    return (z @ W.T + b).numpy()


# --------------------------------------------------------------------------- training
def training_rows(a) -> pd.DataFrame:
    """Stage 1: the external training set. Stage 2: our passages, either the training part of one CV fold (first
    repeat; predictions on that fold's test part are then out of fold) or all 2,699 (the final Kaggle model)."""
    if a.train_on == "external":
        df = load_external()[0]
        if a.sources:  # "gemini-pairs" = the matched Gemini 3.7/3.8 pairs inside the open pool (new on 28 Nov)
            key = df["source"].where(df["source_dataset"] != GEMINI_PAIRS, "gemini-pairs")
            df = df[key.isin(a.sources)]
        if a.kimi_high_only:  # forum: Kimi matches the competition's passages only with reasoning on
            df = df[(df["model"] != "kimi-k3") | (df["gen_reasoning"] == "high")]
        if a.n_per_class:
            df = pd.concat([g.sample(min(a.n_per_class, len(g)), random_state=a.seed) for _, g in df.groupby("model")])
        return df
    D = load_data()
    if a.train_on == "all":
        return D.full
    k = int(a.train_on.removeprefix("fold"))
    return D.train.iloc[next(tr for _, f, tr, _ in H.load_folds(D.train["id"].tolist(), repeats=1) if f == k)]


def train(a, run_dir: Path, dev: str):
    rows, ext_val = training_rows(a), load_external()[1]
    y_tr = rows["model"].map({c: i for i, c in enumerate(CLASSES)}).to_numpy()
    y_va = ext_val["model"].map({c: i for i, c in enumerate(CLASSES)}).to_numpy()
    prompts_tr, prompts_va = rows["prompt_id"].to_numpy(), ext_val["prompt_id"].to_numpy()

    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    tok = AutoTokenizer.from_pretrained(a.model_id)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    t0 = time.time()
    ids_tr = tokenize(tok, [preprocess(t) for t in rows["text"]], a.max_len)
    texts_va = [preprocess(t) for t in ext_val["text"]]
    print(f"tokenised {len(ids_tr):,} training passages ({a.train_on}) in {time.time() - t0:.0f}s", flush=True)

    net = Net(a.model_id, a.layer, a.lora_r, a.head_dropout, dev, a.readout, a.attn, a.proj_dim).to(dev)
    from transformers.utils.import_utils import is_flash_linear_attention_available
    print(f"attention {a.attn}, readout {a.readout}, flash-linear-attention kernels "
          f"{'available' if is_flash_linear_attention_available() else 'NOT available'}", flush=True)
    if a.init_from:
        load_weights(net, OUT / "finetune" / a.init_from / "trained.pt")
        print(f"started from {a.init_from}", flush=True)
    if a.grad_ckpt:  # recompute activations in the backward pass: less memory, about a third slower
        net.enc.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    n_trainable = sum(p.numel() for p in net.parameters() if p.requires_grad)
    print(f"{a.model_id}: {n_trainable / 1e6:.1f}M trainable parameters", flush=True)
    enc_params = [p for n, p in net.named_parameters() if p.requires_grad and n.startswith("enc.")]
    head_params = [p for n, p in net.named_parameters() if p.requires_grad and not n.startswith("enc.")]
    opt = torch.optim.AdamW([{"params": enc_params, "lr": a.lr}, {"params": head_params, "lr": a.head_lr}],
                            weight_decay=a.weight_decay)

    make = (lambda: prompt_batches(prompts_tr, y_tr, a.batch_size, a.prompt_cap, rng)) if a.batching == "prompt" \
        else (lambda: random_batches(np.array([len(x) for x in ids_tr]), a.batch_size, rng))
    first = make()
    steps_per_epoch, stats = len(first), batch_stats(first, y_tr, prompts_tr)
    print(f"batches: {stats}", flush=True)
    total = min(a.max_steps or math.inf, a.epochs * steps_per_epoch)
    sched = get_linear_schedule_with_warmup(opt, int(a.warmup * total), total)
    counts = np.bincount(y_tr, minlength=len(CLASSES))
    ce = nn.CrossEntropyLoss(weight=torch.tensor(len(y_tr) / (len(CLASSES) * counts), dtype=torch.float32).to(dev))
    fam_y = FAMILY_OF.to(dev)
    print(f"{steps_per_epoch:,} steps per epoch, {total:,} in all ({a.batching} batches of about {a.batch_size})",
          flush=True)

    history, best, bad, step, t0, stop = [], -1.0, 0, 0, time.time(), False
    for epoch in range(1, a.epochs + 1):
        net.train()
        losses, batches = [], first if epoch == 1 else make()
        for j, b in enumerate(batches):
            inp, mask = pad([ids_tr[i] for i in b], tok.pad_token_id, dev)
            yb = torch.as_tensor(y_tr[b], device=dev)
            with torch.autocast(dev, dtype=dtype(dev), enabled=dev == "cuda"):
                z = net.pooled(inp, mask)
            if a.centre:
                z = centre(z, torch.as_tensor(np.unique(prompts_tr[b], return_inverse=True)[1], device=dev))
            loss = ce(net.head(net.drop(z)), yb)
            if a.family_weight:
                loss = loss + a.family_weight * F.cross_entropy(net.family_head(net.drop(z)), fam_y[yb])
            if a.supcon_weight:
                zc = net.proj(z) if net.proj is not None else z
                loss = loss + a.supcon_weight * supcon(zc, yb, a.tau, fam_y[yb], a.supcon_family)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sched.step()
            losses.append(loss.item())
            step += 1
            if step % 100 == 0:
                s = time.time() - t0
                print(f"  step {step:,}/{total:,} loss {np.mean(losses[-100:]):.4f} "
                      f"({s / step:.2f}s/step, eta {s / step * (total - step) / 60:.0f} min)", flush=True)
            last = step >= total or (epoch == a.epochs and j == len(batches) - 1)
            if step % a.eval_every == 0 or last:
                Z = embed(net, tok, texts_va, a.max_len, dev)
                logits = head_logits(net, Z, prompts_va if a.centre else None)
                row = {"step": step, "epoch": epoch, "train_loss": float(np.mean(losses[-a.eval_every:])),
                       "val_loss": F.cross_entropy(torch.as_tensor(logits), torch.tensor(y_va)).item(),
                       "val_bal_acc": balanced_accuracy_score(y_va, logits.argmax(1)),
                       "minutes": round((time.time() - t0) / 60, 1)}
                history.append(row)
                if row["val_bal_acc"] > best:
                    best, bad = row["val_bal_acc"], 0
                    torch.save(net.trainable_state(), run_dir / "trained.pt")  # survives a job killed at its time limit
                else:
                    bad += 1
                print(f"  eval {row} {'(best, saved)' if bad == 0 else f'(no gain {bad}/{a.patience})'}", flush=True)
                net.train()
                stop = last or bad >= a.patience
            if stop:
                break
        if stop:
            break
    info = {"best_val_bal_acc": best, "best_step": max(history, key=lambda r: r["val_bal_acc"])["step"],
            "steps": step, "steps_per_epoch": steps_per_epoch, "batch_stats": stats, "n_train": len(ids_tr),
            "n_trainable": n_trainable,
            "minutes": round((time.time() - t0) / 60, 1),
            "peak_gpu_gb": torch.cuda.max_memory_allocated() / 1e9 if dev == "cuda" else None, "history": history}
    (run_dir / "history.json").write_text(json.dumps(info, indent=2))
    print(f"best external-val balanced accuracy {best:.4f} at step {info['best_step']}", flush=True)


def embed_all(run_dir: Path, dev: str) -> None:
    """Reload the saved model (this also checks that it loads) and embed our passages and the external val set."""
    net, tok, s = load_trained(run_dir, dev)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    head = {"head_W": net.head.weight.detach().float().cpu().numpy(), "head_b": net.head.bias.detach().float().cpu().numpy()}
    ids, texts = labelled()
    save_npz(run_dir / "labelled.npz", ids=ids, pooled=embed(net, tok, texts, s["max_len"], dev), **head)
    _, ext_val = load_external()
    Z = embed(net, tok, [preprocess(t) for t in ext_val["text"]], s["max_len"], dev)
    save_npz(run_dir / "external_val.npz", ids=ext_val["id"].to_numpy(), pooled=Z, prompt_id=ext_val["prompt_id"].to_numpy(),
             model=ext_val["model"].to_numpy(), **head)
    y = ext_val["model"].map({c: i for i, c in enumerate(CLASSES)}).to_numpy()
    logits = head_logits(net, Z, ext_val["prompt_id"].to_numpy() if s["centre"] else None)
    print(f"reloaded model, external val balanced accuracy {balanced_accuracy_score(y, logits.argmax(1)):.4f}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", required=True, help="run name: outputs/kaggle/finetune/<tag>/")
    ap.add_argument("--model_id", default="rrivera1849/LUSR")
    ap.add_argument("--layer", type=int, help="keep the first N transformer layers and pool the last (default: all)")
    ap.add_argument("--lora_r", type=int, default=0, help="LoRA rank on all linear layers (alpha = 2r); 0 = full fine-tuning")
    ap.add_argument("--batching", choices=["random", "prompt"], default="random")
    ap.add_argument("--prompt_cap", type=int, default=18, help="most rows of one prompt in a batch")
    ap.add_argument("--centre", action="store_true")
    ap.add_argument("--family_weight", type=float, default=0.0)
    ap.add_argument("--supcon_weight", type=float, default=0.0)
    ap.add_argument("--tau", type=float, default=0.1, help="supcon temperature")
    ap.add_argument("--proj_dim", type=int, default=0, help="SupCon on an MLP projection of this size (0: on the "
                    "pooled vector)")
    ap.add_argument("--supcon_family", type=float, default=0.0, help="SupCon weight of same-family other models "
                    "as weak positives (0: they are plain negatives)")
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--head_lr", type=float, default=1e-3)
    ap.add_argument("--weight_decay", type=float, default=0.01)
    ap.add_argument("--head_dropout", type=float, default=0.1)
    ap.add_argument("--warmup", type=float, default=0.05)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--max_steps", type=int, help="stop after N steps (tests)")
    ap.add_argument("--eval_every", type=int, default=1000)
    ap.add_argument("--patience", type=int, default=4, help="evaluations without a gain before stopping")
    ap.add_argument("--n_per_class", type=int, help="at most N external training passages per class (pilots)")
    ap.add_argument("--max_len", type=int, default=512)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--embed_only", action="store_true", help="skip training: embed with the saved model")
    ap.add_argument("--train_on", default="external", choices=["external", *[f"fold{k}" for k in range(5)], "all"],
                    help="stage 1: external; stage 2 (with --init_from): one CV fold's training part, or all 2,699")
    ap.add_argument("--init_from", help="tag of a finished run to start from (stage 2); its model settings are used")
    ap.add_argument("--kimi_high_only", action="store_true", help="external Kimi rows with gen_reasoning == high only")
    ap.add_argument("--grad_ckpt", action="store_true", help="gradient checkpointing (big models)")
    ap.add_argument("--readout", choices=["last", "mix"], default="last", help="pool the last kept layer, or mix all")
    ap.add_argument("--attn", default="sdpa", help="attention implementation (sdpa, or flash_attention_2 if the "
                    "flash_attn package is installed)")
    ap.add_argument("--sources", nargs="+", choices=["open-pool", "prvsiyan", "claude-api", "ali13k", "gemini-pairs"],
                    help="external sources to train on (default: all)")
    a = ap.parse_args()
    if a.centre and a.batching != "prompt":
        ap.error("--centre needs --batching prompt")
    if a.init_from:
        s0 = json.loads((OUT / "finetune" / a.init_from / "settings.json").read_text())
        for k in ("model_id", "layer", "lora_r", "head_dropout", "centre", "max_len", "readout", "attn"):
            setattr(a, k, s0[k])
        a.proj_dim = s0.get("proj_dim", 0)  # part of the saved weights, so stage 2 must build it too

    dev = device()
    run_dir = OUT / "finetune" / a.tag
    run_dir.mkdir(parents=True, exist_ok=True)
    if not a.embed_only:
        settings = {k: v for k, v in vars(a).items() if k not in ("tag", "embed_only")}
        (run_dir / "settings.json").write_text(json.dumps(settings, indent=2))
        print(json.dumps(settings), flush=True)
        train(a, run_dir, dev)
    embed_all(run_dir, dev)


if __name__ == "__main__":
    main()
