# kaggle_snellius: the GPU part of kaggle-strategy.md (E3 and E4), by 31 Dec

Snellius access ends on 31 Dec, so the runs go in order: the Qwen3-8B pilots (E3) in week 1, the large readers (E4) with the pilots' winning recipe in week 2, a second large run in week 3, and everything copied off by 31 Dec. The last training job must end by 28 Dec. E2 (data) is done. E0 (fork and time the public stack) and E1 (validation harness) are laptop and Kaggle work that needs no GPU.

| Run | What | Partition, time |
|---|---|---|
| `p1-base` | Qwen3-8B-Base cut at layer 24, LoRA r16, multi-layer readout, all 4 external sources, Kimi rows with reasoning on only. 5,000 passages per class, 1 epoch | H100, about 1 h |
| `p2-supcon` | p8 + contrastive loss (SupCon on the pooled vector, positive = same model) with siblings on the same prompt as hard negatives (our idea) | H100, about 1 h |
| `p3-olddata` | p1 without the three new datasets (24k Claude API, 13k all-model API, 6.7k matched Gemini pairs) | H100, about 1 h |
| `p4-allkimi` | p1 without the Kimi filter | H100, about 1 h |
| `m1-q3.8-27b` | **Main bet.** Qwen3.8-27B cut at layer 40 of 64, the pilots' winning recipe, all 267k passages | H100, 6-13 h |
| `m2-q3-14b` | Qwen3-14B-Base cut at layer 24, all passages, the winning recipe | H100, 3-5 h |
| `p5-layer18` | p1 cut at layer 18 instead of 24 | H100, about 1 h |
| `p6-2ep` | p1 for 2 epochs | H100, about 2 h |
| `p7-8b-all` | p1 on all passages: how much the full data adds, and a cheap ensemble member (fast on 2×T4) | H100, about 3.5 h |
| `p8-prompt` | p1 with whole-prompt batches, no contrastive loss: separates the batching from the loss | H100, about 1 h |
| `p9-supcon-proj` | p2 with SupCon on a 128-d MLP projection of the pooled vector (as in Khosla et al.) | H100, about 1 h |
| `p10-supcon-fam` | p2 with other models of the same family as weak positives (weight 0.3, as in DeTeCtive) | H100, about 1 h |
| `m3`, `m4` (week 3) | Chosen at the end of week 2, one per job slot: a rerun of m1 if it failed, and second large readers for the blend (another seed or base model) | H100, 6-13 h each |
| stage 2 of every kept reader | Each trained further on our passages: once per CV fold (honest out-of-fold scores) and once on all 2,699 (the Kaggle model) | H100, 1-3 h each |

Budget: about 48,000 SBU, roughly 250 H100 hours (192 SBU/h). The plan uses about 80 H100 hours (about 15,000 SBU); the rest is reserve for reruns. The limits that bind are time (2 jobs at once, last job ends 28 Dec) and the Kaggle notebook's 9 h on 2×T4, which caps how many large readers the final blend can run. So spare compute goes into better readers, not more of them.

Each pilot arm changes one thing from p1, so each pair answers one question: do whole-prompt batches help (p8 vs p1), does SupCon help on top of them (p2 vs p8), does it need a projection head (p9 vs p2) or family-level positives (p10 vs p2), does the new data help (p1 vs p3), does the Kimi filter help, overall and for Kimi recall (p1 vs p4)? A pilot is judged on its stage-1 head: it never saw our passages, so its predictions on all 2,159 CV passages are out of sample, and `score.py --vs` runs the Bayesian test (ROPE 1 pp) on the 5 folds.

## What changed in the code for strategy v2

- `shared/external.py` adds `kaanefekeles/ntl-claude-api-generations` v1 (CC0) and `alisheryusufov/name-that-llm-13k-api-responses-with-provenance` v1 (CC BY 4.0, credit the publisher), pinned and checksummed. The Claude set's 3,857 answers to the competition's own prompts are dropped (they include our held-out prompts), and so are its 599 pilot rows (other settings). A new style filter drops texts with line breaks or markdown (514 of the 13k set; 1 old row). Result: 275,649 training rows, up from 243,349. The external validation set and every other old row are unchanged (fingerprints checked).
- The matched Gemini 3.7/3.8 pairs (`c0nn1e/ntl-gemini-37-38-flash-matched-pairs`, CC BY-SA 4.0) are **already in the open pool v20**: all 6,836 clean pairs, verbatim, tagged in its `source_dataset` column; 6,748 are in our training set (88 answer external-val prompts and are left out). So they need no download. `--sources gemini-pairs` selects them by that tag, so `p3-olddata` leaves out all three new datasets.
- Readers: multi-layer readout (`--readout mix`: every kept layer mean-pooled, standardised and mixed with learned weights), `--sources`, and length-bucketed batches (padding falls from about 45% to 2.5% of tokens, so an epoch costs about half as much).
- **Attention kernels.** Transformers already uses PyTorch's `scaled_dot_product_attention` (`sdpa`), the same call your DL project used for `--use_flash_attn`. On A100/H100 it runs the FlashAttention kernel, or the memory-efficient one when there is padding. Qwen3.8-27B is different: 3 of every 4 layers are linear attention, which needs the `flash-linear-attention` Triton kernels. Without them, transformers falls back to a slow reference implementation. `setup.sh` installs them and fails if the fallback is still used. `--attn flash_attention_2` also works if the separate `flash_attn` package is installed, but nothing needs it.

## Week 1 (8-14 Dec), day 1: setup

**Laptop**, in the repo:

```bash
git add kaggle_snellius shared/external.py shared/external_manifest.json && git status --short   # no data files
git commit -m "Kaggle readers for Snellius: pilots, 27B, stage 2; two new external datasets" && git push
rsync -avh data/name-that-llm data/extended <user>@snellius.surf.nl:<repo>/data/
```

**Snellius login node**, in the repo:

```bash
command -v uv || curl -LsSf https://astral.sh/uv/install.sh | sh      # uv into ~/.local/bin, once
git fetch && git checkout cecce-pizza && git pull
mkdir -p kaggle_snellius/logs
export HF_HOME=/scratch-shared/$USER/hf            # add this line to ~/.bashrc: the jobs read models from here
for m in Qwen/Qwen3.5-0.8B-Base Qwen/Qwen3-8B-Base Qwen/Qwen3.8-27B Qwen/Qwen3-14B-Base; do
  uv run --no-project --with huggingface_hub hf download $m || break   # about 90 GB; rerun if killed: it resumes
done
sbatch kaggle_snellius/setup.sh                    # 10-20 min: builds .venv, checks CUDA and both kernel types
```

When `kaggle_snellius/logs/setup_<job>.out` ends with `SETUP OK`, run the two smoke tests (about 30 min each):

```bash
sbatch --array=1 --time=00:40:00 kaggle_snellius/finetune.sh --max_steps 60 --eval_every 30
sbatch --array=5 --time=00:50:00 kaggle_snellius/finetune.sh --max_steps 30 --eval_every 15 --n_per_class 100
```

Check the 27B log (`logs/finetune_<job>_5.out`):
- it ends with `reloaded model, external val balanced accuracy ...`;
- it says `flash-linear-attention kernels available`;
- `peak_gpu_gb` in `outputs/kaggle/finetune/m1-q3.8-27b/history.json` is under about 85;
- the step lines give `s/step`. The full run is about 16,700 steps, so hours ≈ s/step × 4.6. If that is over 12, add `--n_per_class 8000` to the m1 line (about 130k passages; the forum found halving the pool costs about 1 point).

## Week 1: the pilots

```bash
sbatch --array=1-4,7-8,10-12%2 --time=03:00:00 kaggle_snellius/finetune.sh   # p1-p6 and p8-p10, 2 at a time
sbatch --array=9 --time=05:00:00 kaggle_snellius/finetune.sh            # p7 on all passages
squeue -u $USER
```

Students run at most 2 jobs at once, so the pilots queue in pairs: about 8 h in all, plus queueing. Each log's `batches:` line (also `batch_stats` in `history.json`) shows what SupCon sees: share of rows with a same-model positive in their batch (about 94% for prompt batches on the pilot data), mean positives, share of rows with a sibling on the same prompt, and rows per epoch (the same for every arm with the same data).

## Week 1: score the pilots (laptop)

```bash
rsync -avh --include='*/' --include='labelled.npz' --include='*.json' --exclude='*' \
  <user>@snellius.surf.nl:<repo>/outputs/kaggle/ outputs/kaggle/          # small files only
uv run python -m kaggle_snellius.score --head outputs/kaggle/finetune/p1-base/labelled.npz --save p1-base
uv run python -m kaggle_snellius.score --head outputs/kaggle/finetune/p2-supcon/labelled.npz --save p2-supcon --vs p1-base
uv run python -m kaggle_snellius.score --head outputs/kaggle/finetune/p3-olddata/labelled.npz --save p3-olddata --vs p1-base
uv run python -m kaggle_snellius.score --head outputs/kaggle/finetune/p4-allkimi/labelled.npz --save p4-allkimi --vs p1-base
uv run python -m kaggle_snellius.score --head outputs/kaggle/finetune/p5-layer18/labelled.npz --save p5-layer18 --vs p1-base
uv run python -m kaggle_snellius.score --head outputs/kaggle/finetune/p6-2ep/labelled.npz --save p6-2ep --vs p1-base
uv run python -m kaggle_snellius.score --head outputs/kaggle/finetune/p7-8b-all/labelled.npz --save p7-8b-all --vs p1-base
uv run python -m kaggle_snellius.score --head outputs/kaggle/finetune/p8-prompt/labelled.npz --save p8-prompt --vs p1-base
uv run python -m kaggle_snellius.score --head outputs/kaggle/finetune/p2-supcon/labelled.npz --vs p8-prompt          # SupCon alone
uv run python -m kaggle_snellius.score --head outputs/kaggle/finetune/p9-supcon-proj/labelled.npz --save p9-supcon-proj --vs p2-supcon
uv run python -m kaggle_snellius.score --head outputs/kaggle/finetune/p10-supcon-fam/labelled.npz --save p10-supcon-fam --vs p2-supcon
```

Each line prints balanced accuracy over the 5 folds, recall for Kimi, GLM-5.3, GLM-5.3-flash and Fable, and P(better) / P(ROPE) / P(worse) against p1. Decision rule: an arm beats p1 if P(better) > 0.9.

- **If p3 or p4 beats p1:** before week 2, edit the m1 and m2 lines (array tasks 5 and 6) in `finetune-configs.txt` on Snellius: add `--sources open-pool prvsiyan` (p3) or remove `--kimi_high_only` (p4). Both large readers take the winning recipe.
- **Contrastive arms:** if p2 beats both p1 and p8, add `--batching prompt --supcon_weight 0.5` to m1 and m2, plus `--proj_dim 128` if p9 beats p2, or `--supcon_family 0.3` if p10 beats p2 (not both: that pair was not tested). If only p8 beats p1, add just `--batching prompt`. Check Kimi, GLM and Gemini 3.7/3.8 recall too: the loss targets sibling errors, which balanced accuracy can hide.
- **If p5 beats p1:** cut the large readers earlier by the same fraction (18 of 36 layers is half: layer 20 for the 14B's 40, layer 32 for the 27B's 64).
- **If p6 beats p1:** `--epochs 2` for the large readers, and double their time requests.
- **p7 vs p1** says how much the full data adds. p7 also gets a stage 2 (`stage2.sh p7-8b-all --lr 2e-5 --grad_ckpt`) as a cheap ensemble member.
- **If nothing beats p1**, leave everything as it is.

## Week 2 (15-21 Dec): the large readers

```bash
M1=$(sbatch --parsable --array=5 --time=14:00:00 kaggle_snellius/finetune.sh)          # 27B
M2=$(sbatch --parsable --array=6 --time=06:00:00 kaggle_snellius/finetune.sh)          # 14B
sbatch --dependency=afterok:${M1}_5 --time=05:00:00 kaggle_snellius/stage2.sh m1-q3.8-27b --lr 2e-5 --grad_ckpt
sbatch --dependency=afterok:${M2}_6 --time=02:00:00 kaggle_snellius/stage2.sh m2-q3-14b --lr 2e-5 --grad_ckpt
squeue -u $USER
```

The 27B and the 14B hold one slot each; stage-2 jobs wait for their reader. If the 27B smoke test gave more than 12 h for the full run, raise its `--time` (Snellius allows up to 120 h) instead of cutting passages; it must still end with room for stage 2 before week 3.

**End of week 2, on the laptop:** score both.

```bash
rsync -avh --include='*/' --include='labelled.npz' --include='*.json' --exclude='*' \
  <user>@snellius.surf.nl:<repo>/outputs/kaggle/ outputs/kaggle/          # small files only
uv run python -m kaggle_snellius.score --head outputs/kaggle/finetune/m1-q3.8-27b/labelled.npz --save m1-stage1
uv run python -m kaggle_snellius.score --head outputs/kaggle/finetune/m1-q3.8-27b-fold{0,1,2,3,4}/labelled.npz --save m1-27b --vs m1-stage1
uv run python -m kaggle_snellius.score --head outputs/kaggle/finetune/m2-q3-14b-fold{0,1,2,3,4}/labelled.npz --save m2-14b --vs m1-27b
```

E4 keep rule (strategy): the stage-2 out-of-fold score beats the public Qwen3-14B reader's 0.635. Expect our CV to read about 0.03-0.04 above the leaderboard, as the forum reports for every pool-trained model.

## Week 3 (22-28 Dec): two more large runs

Pick `m3` and `m4` from the week 2 scores and add them as new lines at the end of `finetune-configs.txt` (array tasks 10 and 11):
- **m1 failed or missed the keep rule:** m3 reruns it with the fix (another learning rate, cut layer or fewer passages).
- **m1 passed:** second large readers for the blend: another seed of the 27B, or another base model. Independent runs make more different errors than extra members on the same data.
- Before adding a reader, check with Liam that the Kaggle notebook has time to run it (E0 measures the free time).

Submit them as in week 2 with `--array=10` and `--array=11`, one per slot, each with its stage 2. They must finish by 28 Dec. `/scratch-shared` keeps files 14 days, so rerun the model download loop on the login node first (it fetches only what is missing).

## 29-31 Dec: collect everything before access ends

```bash
rsync -avh <user>@snellius.surf.nl:<repo>/outputs/kaggle/ outputs/kaggle/     # all of it, trained.pt included
```

Check that every `<tag>-all/trained.pt` arrived before 31 Dec.

If a reader hit its time limit, its best checkpoint is saved: `sbatch --array=N --time=01:00:00 kaggle_snellius/finetune.sh --embed_only` finishes it. A failed stage 2: resubmit `stage2.sh` with the same arguments.

What goes to Kaggle afterwards (no GPU needed): `outputs/kaggle/finetune/<tag>-all/settings.json` + `trained.pt`, plus the base model. `finetune_external.load_trained(run_dir)` rebuilds the reader. It needs only the first `layer` layers, which saves time on 2×T4.

## Files

| File | Use |
|---|---|
| `setup.sh` | One-time environment build and kernel check (GPU job) |
| `finetune.sh` + `finetune-configs.txt` | Stage-1 readers, one config line per array task |
| `stage2.sh` | Stage 2 of a finished reader: 5 folds + all |
| `finetune_external.py` | The reader (both stages); `--help` lists every option |
| `score.py` | Scores readers (`--head`, `--vs`) and frozen vectors on our 5 folds |
| `frozen.sh`, `frozen-configs.txt`, `embed_frozen.py` | Optional, not part of this week's plan: frozen hidden states and likelihood features (next-steps C2, C3) |

Outputs go to `outputs/kaggle/` (not in git): per run `settings.json`, `trained.pt` (LoRA + head), `history.json` (external-val curve, step time, peak memory), `labelled.npz` (pooled vectors and head for all 2,699 labelled passages; select rows by id) and `external_val.npz`.

## Checked on the laptop (7 Dec)

- Stage 1 (multi-layer readout, source and Kimi filters, gradient checkpointing, prompt batches with contrastive loss), stage 2 from its checkpoint, `score.py --head --save --vs`: end to end on Qwen3-0.6B.
- 9 Dec: the reworked prompt batches use every external row exactly once per epoch, in as many steps as random batches (2,739 on the pilot data). SupCon with `--supcon_family 0` gives the old loss exactly. Stage 1 with `--proj_dim` and `--supcon_family`, then stage 2 from it: end to end on Qwen3-0.6B.
- The readout mixes exactly the kept layers, for Qwen3 and the Qwen3.5 architecture of Qwen3.8-27B. A model cut at layer N gives the frozen layer-N vector. Qwen3.5 vectors do not change with padding.
- Length buckets cover every passage once per epoch.
- A reloaded checkpoint reproduces its external-val score; a checkpoint from another model is rejected.
- Not checkable here (no CUDA): speed, memory and the kernels. `setup.sh` and the smoke tests check them.
