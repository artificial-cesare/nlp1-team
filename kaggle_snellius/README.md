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

## The pipeline, start to finish

Every command in order. **Where** says where it runs: the laptop, the Snellius login node, or a GPU job submitted from the login node. All Snellius commands run from the repo root. Set these once per laptop shell (your Snellius login and the repo's path there):

```bash
SN=<user>@snellius.surf.nl      # laptop
R=<repo>                        # path of the repo on Snellius, relative to your home
```

| Step | When | Where | What |
|---|---|---|---|
| 1 | 8 Dec, once | laptop | code to GitHub, data to Snellius |
| 2 | 8 Dec, once | login node + job | environment, models, setup check |
| 3 | 8-9 Dec | jobs | smoke tests |
| 4 | week 1 | jobs | E3 pilots (9 arms + p7) |
| 5 | end of week 1 | laptop | score the pilots, choose the recipe for m1 and m2 |
| 6 | week 1-2, when a slot is free | jobs | likelihood under open relatives (frozen runs) |
| 7 | week 2 | jobs | E4 large readers m1 and m2, each with stage 2; stage 2 of p7 |
| 8 | end of week 2 | laptop | score the large readers, stack them |
| 9 | week 3, ends by 28 Dec | jobs | m3 and m4, each with stage 2 |
| 10 | 29-31 Dec | laptop | copy everything off Snellius |
| 11 | after 31 Dec | laptop, Kaggle | hand the readers to the stack lane (E5) |

### 1. Code and data to Snellius (laptop, once)

```bash
git push                                                   # the branch cecce-pizza
rsync -avh data/name-that-llm data/extended $SN:$R/data/   # data is not in git
```

### 2. Environment, models, setup check (login node, once)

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

Done when `kaggle_snellius/logs/setup_<job>.out` ends with `SETUP OK`. Rerun `setup.sh` only when the Python dependencies change (`pyproject.toml`, `uv.lock`, or the `flash-linear-attention` line in `setup.sh`). After a code change, `git pull` on the login node is enough: each job reads the code and its config line when it starts, so a pending job can still be edited.

### 3. Smoke tests (jobs, about 30 min each)

```bash
sbatch --array=1,11-12%2 --time=00:40:00 kaggle_snellius/finetune.sh --max_steps 60 --eval_every 30   # p1, p9, p10
sbatch --array=5 --time=00:45:00 kaggle_snellius/finetune.sh --max_steps 200 --eval_every 1000000 --n_per_class 300  # 27B
```

Every log (`kaggle_snellius/logs/finetune_<job>_<task>.out`) must end with `reloaded model, external val balanced accuracy ...`. Tasks 11 and 12 cover every contrastive option (prompt batches, SupCon, projection head, family positives); their `batches:` line should show `rows_with_positive` about 0.94. The smoke runs write to the real tags' folders; the full runs overwrite them.

In the 27B log, also check:
- it says `flash-linear-attention kernels available`;
- `peak_gpu_gb` in `outputs/kaggle/finetune/m1-q3.8-27b/history.json` is under about 85;
- the step lines (printed every 100 steps; the run makes 200 with a single evaluation at the end, so the time is training only) give `s/step`: read the one at step 200. The full run is about 16,700 steps, so hours ≈ s/step × 4.6. If that is over 12, raise m1's `--time` in step 7 (Snellius allows up to 120 h), or add `--n_per_class 8000` to the m1 line (about 130k passages; the forum found halving the pool costs about 1 point).

### 4. E3 pilots (jobs, week 1)

```bash
sbatch --array=1-4,7-8,10-12%2 --time=03:00:00 kaggle_snellius/finetune.sh   # p1-p6 and p8-p10, 2 at a time
sbatch --array=9 --time=05:00:00 kaggle_snellius/finetune.sh                 # p7 on all passages
squeue -u $USER
```

Students run at most 2 jobs at once, so the pilots queue in pairs: about 8 h in all, plus queueing. Each log's `batches:` line (also `batch_stats` in `history.json`) shows what SupCon sees: share of rows with a same-model positive in their batch (about 94% for prompt batches on the pilot data), mean positives, share of rows with a sibling on the same prompt, and rows per epoch (the same for every arm with the same data).

### 5. Score the pilots, choose the recipe (laptop, end of week 1)

```bash
rsync -avh --include='*/' --include='labelled.npz' --include='*.json' --exclude='*' \
  $SN:$R/outputs/kaggle/ outputs/kaggle/          # small files only
H=outputs/kaggle/finetune
uv run python -m kaggle_snellius.score --head $H/p1-base/labelled.npz --save p1-base
uv run python -m kaggle_snellius.score --head $H/p3-olddata/labelled.npz --save p3-olddata --vs p1-base
uv run python -m kaggle_snellius.score --head $H/p4-allkimi/labelled.npz --save p4-allkimi --vs p1-base
uv run python -m kaggle_snellius.score --head $H/p5-layer18/labelled.npz --save p5-layer18 --vs p1-base
uv run python -m kaggle_snellius.score --head $H/p6-2ep/labelled.npz --save p6-2ep --vs p1-base
uv run python -m kaggle_snellius.score --head $H/p7-8b-all/labelled.npz --save p7-8b-all --vs p1-base
# contrastive chain: batching alone, then SupCon alone, then its two variants
uv run python -m kaggle_snellius.score --head $H/p8-prompt/labelled.npz --save p8-prompt --vs p1-base
uv run python -m kaggle_snellius.score --head $H/p2-supcon/labelled.npz --save p2-supcon --vs p1-base
uv run python -m kaggle_snellius.score --head $H/p2-supcon/labelled.npz --vs p8-prompt
uv run python -m kaggle_snellius.score --head $H/p9-supcon-proj/labelled.npz --save p9-supcon-proj --vs p2-supcon
uv run python -m kaggle_snellius.score --head $H/p10-supcon-fam/labelled.npz --save p10-supcon-fam --vs p2-supcon
```

Each line prints balanced accuracy over the 5 folds, recall for Kimi, GLM-5.3, GLM-5.3-flash and Fable, and P(better) / P(ROPE) / P(worse) against the `--vs` run. Decision rule: an arm beats another if P(better) > 0.9. Then, on Snellius, edit the m1 and m2 lines (array tasks 5 and 6) of `finetune-configs.txt` before step 7; both large readers take the winning recipe:

- **p3 beats p1:** add `--sources open-pool prvsiyan`. **p4 beats p1:** remove `--kimi_high_only`.
- **Contrastive arms:** if p2 beats both p1 and p8, add `--batching prompt --supcon_weight 0.5`, plus `--proj_dim 128` if p9 beats p2, or `--supcon_family 0.3` if p10 beats p2 (not both: that pair was not tested). If only p8 beats p1, add just `--batching prompt`. Check Kimi, GLM and Gemini 3.7/3.8 recall too: the loss targets sibling errors, which balanced accuracy can hide.
- **p5 beats p1:** cut the large readers earlier by the same fraction (18 of 36 layers is half: layer 20 for the 14B's 40, layer 32 for the 27B's 64).
- **p6 beats p1:** `--epochs 2`, and double the time requests in step 7.
- **p7 vs p1** says how much the full data adds. p7 also gets a stage 2 in step 7, as a cheap ensemble member.
- **Nothing beats p1:** leave the lines as they are.

### 6. Likelihood under open relatives (jobs, when a slot is free)

The pilots have priority for the 2 job slots. Why these runs: `kaggle-strategy.md` section 11.4. Frozen runs need no training: each scores our passages under one open model (7 likelihood features plus hidden states). Lines 2, 8 and 9 of `frozen-configs.txt` cover Qwen and GLM; lines 10 and 11 add gpt-oss-20b (GPT) and Gemma 4 12B (Gemini).

```bash
for m in openai/gpt-oss-20b google/gemma-4-12B zai-org/GLM-4-9B-0414; do   # login node; rerun if killed: it resumes
  uv run --no-project --with huggingface_hub hf download $m || break
done
sbatch --array=10 --partition=gpu_h100 --cpus-per-task=16 --time=00:20:00 kaggle_snellius/frozen.sh --limit 64  # smoke test
sbatch --array=2,8 --time=01:00:00 kaggle_snellius/frozen.sh                                                  # A100
sbatch --array=9-11%2 --partition=gpu_h100 --cpus-per-task=16 --time=01:00:00 kaggle_snellius/frozen.sh       # H100
```

Score them on the laptop (step 8 also uses them):

```bash
rsync -avh --include='*/' --include='labelled.npz' --include='info.json' --exclude='*' \
  $SN:$R/outputs/kaggle/frozen/ outputs/kaggle/frozen/
F=outputs/kaggle/frozen
uv run python -m kaggle_snellius.stack --hand --lm $F/{Qwen--Qwen3-8B-Base,zai-org--GLM-4-9B-0414,Qwen--Qwen3.8-27B,openai--gpt-oss-20b,google--gemma-4-12B}/labelled.npz
uv run python -m kaggle_snellius.stack --members p1-base --hand --lm $F/openai--gpt-oss-20b/labelled.npz   # on top of a reader
```

A relative is worth packaging for Kaggle if its features, added to the best reader stack, gain more than the E1 draw spread or raise sibling accuracy in its own family. Liam then checks that it fits the 9 h notebook.

### 7. E4 large readers, each with stage 2 (jobs, week 2)

```bash
git pull                                                                             # if the configs changed in git
M1=$(sbatch --parsable --array=5 --time=14:00:00 kaggle_snellius/finetune.sh)          # 27B
M2=$(sbatch --parsable --array=6 --time=06:00:00 kaggle_snellius/finetune.sh)          # 14B
sbatch --dependency=afterok:${M1}_5 --time=05:00:00 kaggle_snellius/stage2.sh m1-q3.8-27b --lr 2e-5 --grad_ckpt
sbatch --dependency=afterok:${M2}_6 --time=02:00:00 kaggle_snellius/stage2.sh m2-q3-14b --lr 2e-5 --grad_ckpt
sbatch --time=02:00:00 kaggle_snellius/stage2.sh p7-8b-all --lr 2e-5 --grad_ckpt     # cheap ensemble member
squeue -u $USER
```

The 27B and the 14B hold one slot each; the stage-2 jobs wait for their reader. Stage 2 runs 6 trainings in a row: `<tag>-fold0` to `<tag>-fold4` (out-of-fold predictions) and `<tag>-all` (the Kaggle model). The 27B must end with room for its stage 2 before week 3.

### 8. Score and stack the large readers (laptop, end of week 2)

```bash
rsync -avh --include='*/' --include='labelled.npz' --include='*.json' --exclude='*' \
  $SN:$R/outputs/kaggle/ outputs/kaggle/          # small files only
H=outputs/kaggle/finetune
uv run python -m kaggle_snellius.score --head $H/m1-q3.8-27b/labelled.npz --save m1-stage1
uv run python -m kaggle_snellius.score --head $H/m1-q3.8-27b-fold{0,1,2,3,4}/labelled.npz --save m1-27b --vs m1-stage1
uv run python -m kaggle_snellius.score --head $H/m2-q3-14b-fold{0,1,2,3,4}/labelled.npz --save m2-14b --vs m1-27b
uv run python -m kaggle_snellius.score --head $H/p7-8b-all-fold{0,1,2,3,4}/labelled.npz --save p7-stage2 --vs p7-8b-all
uv run python -m kaggle_snellius.stack --members m1-27b m2-14b p7-stage2 --hand --save stack-readers-hand
```

E4 keep rule (strategy): the stage-2 out-of-fold score beats the public Qwen3-14B reader's 0.635. Expect our CV to read about 0.03-0.04 above the leaderboard, as the forum reports for every pool-trained model. Add `--lm` with the relatives kept in step 6 to the stack line to see what they add on top of the readers.

### 9. m3 and m4 (jobs, week 3, end by 28 Dec)

Pick them from the step 8 scores and add them as new lines at the end of `finetune-configs.txt` (array tasks 13 and 14; tasks 10-12 are the contrastive pilots):
- **m1 failed or missed the keep rule:** m3 reruns it with the fix (another learning rate, cut layer or fewer passages).
- **m1 passed:** second large readers for the blend: another seed of the 27B, or another base model. Independent runs make more different errors than extra members on the same data.
- Before adding a reader, check with Liam that the Kaggle notebook has time to run it (E0 measures the free time).

`/scratch-shared` keeps files 14 days, so first rerun the model download loop of step 2 on the login node (it fetches only what is missing). Then, one per slot:

```bash
M3=$(sbatch --parsable --array=13 --time=14:00:00 kaggle_snellius/finetune.sh)
M4=$(sbatch --parsable --array=14 --time=14:00:00 kaggle_snellius/finetune.sh)
sbatch --dependency=afterok:${M3}_13 --time=05:00:00 kaggle_snellius/stage2.sh <m3 tag> --lr 2e-5 --grad_ckpt
sbatch --dependency=afterok:${M4}_14 --time=05:00:00 kaggle_snellius/stage2.sh <m4 tag> --lr 2e-5 --grad_ckpt
```

Score them as in step 8, with `--vs m1-27b`, and add them to the stack's `--members`.

### 10. Copy everything off Snellius (laptop, 29-31 Dec)

```bash
rsync -avh $SN:$R/outputs/kaggle/ outputs/kaggle/     # all of it, trained.pt included
ls outputs/kaggle/finetune/*-all/trained.pt            # one per kept reader
```

Check that every `<tag>-all/trained.pt` arrived before 31 Dec: access ends then.

### 11. Hand over to the stack lane (after 31 Dec, no GPU)

For each kept reader, Liam needs `outputs/kaggle/finetune/<tag>-all/settings.json` + `trained.pt` and the base model. `finetune_external.load_trained(run_dir)` rebuilds the reader; it needs only the first `layer` layers, which saves time on 2×T4. The out-of-fold results saved in steps 5 and 8 (`shared/results/<name>.json`) are what the E5 blend weight is fitted on.

### Watching and fixing jobs (login node)

```bash
squeue -u $USER                                                  # pending and running jobs
tail -f kaggle_snellius/logs/finetune_<job>_<task>.out           # a run's progress: step lines with s/step and eta
sacct -j <job> --format=JobID,JobName,State,Elapsed              # how finished jobs ended
scancel <job>                                                    # stop a job
accinfo                                                          # SBU budget left
```

- **A reader hit its time limit:** its best checkpoint is saved. `sbatch --array=N --time=01:00:00 kaggle_snellius/finetune.sh --embed_only` writes its outputs.
- **A stage 2 failed:** resubmit `stage2.sh` with the same arguments.
- **A job failed at once:** the log names the error. A config line with a typo fails in seconds; fix it in `finetune-configs.txt` and resubmit the same task.

## What changed in the code for strategy v2

- `shared/external.py` adds `kaanefekeles/ntl-claude-api-generations` v1 (CC0) and `alisheryusufov/name-that-llm-13k-api-responses-with-provenance` v1 (CC BY 4.0, credit the publisher), pinned and checksummed. The Claude set's 3,857 answers to the competition's own prompts are dropped (they include our held-out prompts), and so are its 599 pilot rows (other settings). A new style filter drops texts with line breaks or markdown (514 of the 13k set; 1 old row). Result: 275,649 training rows, up from 243,349. The external validation set and every other old row are unchanged (fingerprints checked).
- The matched Gemini 3.7/3.8 pairs (`c0nn1e/ntl-gemini-37-38-flash-matched-pairs`, CC BY-SA 4.0) are **already in the open pool v20**: all 6,836 clean pairs, verbatim, tagged in its `source_dataset` column; 6,748 are in our training set (88 answer external-val prompts and are left out). So they need no download. `--sources gemini-pairs` selects them by that tag, so `p3-olddata` leaves out all three new datasets.
- Readers: multi-layer readout (`--readout mix`: every kept layer mean-pooled, standardised and mixed with learned weights), `--sources`, and length-bucketed batches (padding falls from about 45% to 2.5% of tokens, so an epoch costs about half as much).
- **Attention kernels.** Transformers already uses PyTorch's `scaled_dot_product_attention` (`sdpa`), the same call your DL project used for `--use_flash_attn`. On A100/H100 it runs the FlashAttention kernel, or the memory-efficient one when there is padding. Qwen3.8-27B is different: 3 of every 4 layers are linear attention, which needs the `flash-linear-attention` Triton kernels. Without them, transformers falls back to a slow reference implementation. `setup.sh` installs them and fails if the fallback is still used. `--attn flash_attention_2` also works if the separate `flash_attn` package is installed, but nothing needs it.

## Files

| File | Use |
|---|---|
| `setup.sh` | One-time environment build and kernel check (GPU job) |
| `finetune.sh` + `finetune-configs.txt` | Stage-1 readers, one config line per array task |
| `stage2.sh` | Stage 2 of a finished reader: 5 folds + all |
| `finetune_external.py` | The reader (both stages); `--help` lists every option |
| `score.py` | Scores readers (`--head`, `--vs`) and frozen vectors on our 5 folds |
| `frozen.sh`, `frozen-configs.txt`, `embed_frozen.py` | Frozen hidden states and likelihood features under an open model (step 6; next-steps C2, C3) |
| `stack.py` | Stacks saved readers, hand features and likelihood features with one logistic regression (laptop, steps 6 and 8) |

Outputs go to `outputs/kaggle/` (not in git): per run `settings.json`, `trained.pt` (LoRA + head), `history.json` (external-val curve, step time, peak memory), `labelled.npz` (pooled vectors and head for all 2,699 labelled passages; select rows by id) and `external_val.npz`.

## Checked on the laptop (7 and 9 Dec)

- Stage 1 (multi-layer readout, source and Kimi filters, gradient checkpointing, prompt batches with contrastive loss), stage 2 from its checkpoint, `score.py --head --save --vs`: end to end on Qwen3-0.6B.
- 9 Dec: the reworked prompt batches use every external row exactly once per epoch, in as many steps as random batches (2,739 on the pilot data). SupCon with `--supcon_family 0` gives the old loss exactly. Stage 1 with `--proj_dim` and `--supcon_family`, then stage 2 from it: end to end on Qwen3-0.6B.
- The readout mixes exactly the kept layers, for Qwen3 and the Qwen3.5 architecture of Qwen3.8-27B. A model cut at layer N gives the frozen layer-N vector. Qwen3.5 vectors do not change with padding.
- Length buckets cover every passage once per epoch.
- A reloaded checkpoint reproduces its external-val score; a checkpoint from another model is rejected.
- Not checkable here (no CUDA): speed, memory and the kernels. `setup.sh` and the smoke tests check them.
