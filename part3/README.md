# Part 3: shared setup

Everything we need to run the course's part-3 scripts on our task instead of AG News, with the
same folds and metric as parts 1 and 2. Steps 1–4 build on this.

## What's here

- **`utils/task.py`**: the 18 labels (same order as `shared.data` classes, so label ids match
  parts 1 and 2), the instruction variants (`INSTRUCTIONS`: minimal, expert, cues; see step 1 below),
  and `parse_label`, which maps the
  LLM's answer back to a class (-1 if it names none). It takes the longest name it finds, so
  "glm-5.3-flash" isn't read as "glm-5.3".
- **`utils/generate.py`** (course script, adapted): uses `task.py` instead of the news prompt and
  the A–D parser. Few-shot uses `--num_examples_per_class` (k) examples per class: `--seed`
  decides which examples, `--order_seed` (default: same as `--seed`) only their order, and each
  fold's examples are saved to `…_{fold}_demos.json` (ids and labels in prompt order).
  `--max_new_tokens` defaults to 32 instead of 300 (the longest name is 8 tokens).
  `--instruction_variant` picks the instruction (default `minimal`). `--framing score` doesn't
  generate: it ranks the 18 names by their mean log-probability as the answer, with probabilities
  in `oof_proba`. Unreadable greedy answers get up to 3 sampled retries (T = 1.0); each item keeps
  its first answer (`greedy_string`, `greedy_label`) and a `retried` flag next to the final
  `predicted_label`. `--num_samples N` (with `--temperature`, default 0.7) instead draws N answers
  per text and takes the majority vote, with no retries. Output files carry every setting:
  `{model}_0-shot-{variant}[-score|-vote{N}-t{T}]_{fold}.json` or
  `{model}_few-shot-{variant}-k{k}-s{seed}-o{order_seed}[-score|-vote{N}-t{T}]_{fold}.json`, e.g.
  `qwen-0.5b-instruct_few-shot-minimal-k2-s1-o1_0.json`.
- **`utils/shared_setup.py`**: builds `data/cross_validation_sets.pkl` from `shared/folds.json`
  (repeat 0, 5 folds grouped by prompt) and `data/heldout_set.pkl` (all of train vs. the held-out
  split). The tutorial's random split would put answers to the same prompt in train and validation.
- **`utils/eval_analysis_utils.py`**: `predictions_to_result(...)` turns `generate.py`'s prediction
  files into the `shared/results` format, so `H.compare` and `shared/analysis.py` work as before.
  `llm_scores(...)` gives balanced accuracy, accuracy, macro-F1 and the share of unparsable answers.

## How to use it

1. Locally, once: `uv run python part3/utils/shared_setup.py`. The pickles aren't in git, so
   `scp part3/data/*.pkl` to Snellius.
2. On Snellius (setup below). The course's `.sh` scripts still use the TA's venv paths. **For
   step 1, use the sweep:** `part3/step1-configs.txt` has one run per line (items 3–4, 19 runs on
   all 5 folds, then lines 20–22 for the final vote and Llama runs), and
   `part3/generate-step1.sh` is a SLURM job array that runs line N as task N. It runs from the
   folder you submit from and uses the repo's `.venv`, so there's nothing to edit. From the repo
   root:

   ```bash
   mkdir -p part3/logs
   sbatch --array=1-2 part3/generate-step1.sh --fold 0      # quick test on the dev fold
   squeue -u $USER                                          # the test's job id: 1234567_[1-2]
   bash part3/submit-step1.sh 1234567                       # all 19 runs, once the test succeeded
   ```

   `submit-step1.sh` submits every line of the config list on all 5 folds. With a job id, the
   sweep waits (`(Dependency)` in `squeue`) until that job finished without errors, and is
   cancelled if it failed; without one it starts right away. Check a test log with
   `tail part3/logs/step1_*`: it should end with a date, no traceback.

   Each task gets 2 h; raise `#SBATCH --time` if the k = 4 runs (about 11k-token prompts) don't
   finish. Logs go to `part3/logs/step1_{job}_{task}.out`.
3. Back locally, after copying the predictions back
   (`scp -r <user>@snellius.surf.nl:<repo>/part3/predictions part3/`). **Items 3–4 are scored in
   `part3/step1_scoring.ipynb`**: tables, Bayesian comparisons, seeds, orders and recency, with
   missing runs skipped, so it also works while the sweep is running. By hand, from a notebook in
   `part3/`:

   ```python
   from utils.eval_analysis_utils import predictions_to_result
   from shared import eval_harness as H, analysis as A
   res = predictions_to_result("predictions", "qwen-0.5b-instruct", "0-shot-minimal")
   # other runs: "0-shot-minimal-score", "few-shot-cues-k1-s0-o0"
   # strict=True (default): greedy answers only; strict=False: after the sampled retries
   # (saved as ".../0-shot-minimal-retries", so it doesn't overwrite the strict result)
   H.save_result(res)   # only for runs worth keeping

   # several seeds of one setting -> one result per fold for H.compare (item 4)
   from utils.eval_analysis_utils import average_seeds
   k2 = average_seeds([predictions_to_result("predictions", "qwen-0.5b-instruct",
                                             f"few-shot-minimal-k2-s{s}-o{s}") for s in range(3)],
                    "qwen-0.5b-instruct/few-shot-minimal-k2-seeds")
   k2["seed_summary"]["balanced_accuracy"]   # {"mean": ..., "sd": ...} across the 3 seeds

   # recency bias: how often the answer is the last example's label, per fold (item 4)
   import pandas as pd
   from utils.eval_analysis_utils import recency_rate
   pd.DataFrame(recency_rate("predictions", "qwen-0.5b-instruct", "few-shot-minimal-k1-s0-o1"))
   ```

### Snellius setup (once, from a fresh clone)

On Snellius, in the repo folder:

```bash
git checkout kazik-pizza && git pull                  # a fresh clone is on main
curl -LsSf https://astral.sh/uv/install.sh | sh       # once; then log out and in again
uv sync                                               # gets Python 3.12 and makes .venv here
mkdir -p part3/data part3/logs
.venv/bin/hf download Qwen/Qwen2.5-0.5B-Instruct      # model into ~/.cache, on the login node
```

The pickles aren't in git. From the Mac, in the repo folder:
`scp part3/data/*.pkl <user>@snellius.surf.nl:<repo>/part3/data/`. Llama-1B (final runs only) also
needs Meta's licence accepted on Hugging Face and `.venv/bin/hf auth login`.

### Watching the jobs

On Snellius, from the repo folder (`<job>` is the number before `_` in `squeue`):

```bash
squeue -u $USER                  # your jobs; --start adds Slurm's start-time guess
watch -n 30 squeue -u $USER      # refreshes every 30 s, Ctrl+C to stop
tail -f part3/logs/step1_<job>_<task>.out   # live log: "Config N: ..." and a progress bar per fold
ls -lt part3/predictions | head  # newest prediction files, one per finished fold
sacct -j <job> --format=JobID,State,ExitCode,Elapsed   # how finished tasks ended
scancel <job>                    # stop the whole array (or <job>_<task> for one task)
accinfo                          # compute budget left; myquota for disk
```

- `squeue` ST: `PD` pending, with the reason in brackets (`Priority`/`Resources`: waiting for a
  GPU; `Dependency`: waiting for another job), `R` running, `CG` finishing.
- `sacct` State: `COMPLETED` fine; `FAILED` Python error, see the end of the log; `TIMEOUT` hit the
  2 h limit, raise `#SBATCH --time` in `generate-step1.sh`; `CANCELLED` stopped by hand or because
  the job it waited for failed.

### Running the step-5 (sampling) experiments

Run these on the final setting from items 3–4. Shown here for 0-shot `minimal`; for few-shot, add
the same `--instruction_type few-shot --num_examples_per_class k --seed s` as the greedy run, so
the prompts are identical. Add the `--input_path`/`--output_path` from the `.sh` scripts. Leaving
out `--fold` runs all 5 folds. Use `--fold 0` for a quick try.

1. **Greedy (strict and after retries).** This is the normal run; nothing extra to run:
   `python3 part3/utils/generate.py --instruction_variant minimal`
2. **Framing C**, if it isn't there yet: the same command plus `--framing score`.
3. **Vote:** the same command plus `--num_samples 10 --temperature 0.7`. Each text is sampled 10
   times, so it costs about 10× a greedy run (more with few-shot's long prompts). Raise
   `#SBATCH --time` in the `.sh` script and, for few-shot, lower `--batch_size` (e.g. 4) if it
   runs out of GPU memory.
4. Back locally, the four numbers to compare (per fold, then mean over the 5 folds):

   ```python
   import json, numpy as np
   from utils.eval_analysis_utils import predictions_to_result, llm_scores
   m = "qwen-0.5b-instruct"
   greedy  = predictions_to_result("predictions", m, "0-shot-minimal")               # strict
   retries = predictions_to_result("predictions", m, "0-shot-minimal", strict=False)
   score   = predictions_to_result("predictions", m, "0-shot-minimal-score")         # framing C
   vote    = predictions_to_result("predictions", m, "0-shot-minimal-vote10-t0.7")

   # average single sample: score each of the 10 draws as its own run, then average
   def single_sample(fold, run="0-shot-minimal-vote10-t0.7"):
       p = json.load(open(f"predictions/{m}_{run}_{fold}.json")).values()
       y = [v["label"] for v in p]
       n = len(next(iter(p))["sample_labels"])
       return np.mean([llm_scores(y, [v["sample_labels"][j] for v in p])["balanced_accuracy"]
                       for j in range(n)])
   ```

   `H.compare` works on the results as for any other run. `vote["oof_proba"]` holds the vote
   shares, which can be compared with `score["oof_proba"]`.

### The held-out run (final settings only)

Once per final setting, after the CV runs have chosen it. The held-out pickle has one "fold" (0):
all of train as training, the held-out split as validation. `generate-step1.sh` puts the extra
arguments last, so they replace its input and output paths. N is the config line of the final
setting:

```bash
sbatch --array=N part3/generate-step1.sh \
  --input_path part3/data/heldout_set.pkl --output_path part3/predictions/heldout
```

Back locally:

```python
from utils.eval_analysis_utils import heldout_scores
heldout_scores("predictions/heldout", "qwen-0.5b-instruct", "0-shot-minimal")
# llm_scores + per-text predictions, like H.final_test in parts 1 and 2
```

### The final runs (step 1)

The final setting is 0-shot `minimal` (log item 6). Config line 1 is its greedy run (framing A),
line 4 the same with framing C, and lines 20–22 the vote and Llama-1B (framing A and C). The CV
runs of lines 1 and 4 are in, and so is line 1's held-out run (`predictions/heldout/`). On
Snellius, from the repo root, after `git pull`:

```bash
sbatch --array=20-22 part3/generate-step1.sh                 # CV, all 5 folds
sbatch --array=4,20-22 part3/generate-step1.sh \
  --input_path part3/data/heldout_set.pkl --output_path part3/predictions/heldout
```

Both can go at once: the setting is fixed, so the held-out runs don't wait for the CV results.
Each takes minutes (the vote about 10× a greedy run), well within the 2 h limit. Don't use
`submit-step1.sh` for these: it reruns lines 1–19.

## Things to know

- **Dev set is fold 0** (431 texts). Try settings there, then run only the chosen ones on all
  5 folds. Fold 0 only gives one score, so dev runs are compared by eye; the Bayesian test needs
  all 5 folds.
- **Unparsable answers (-1) count as wrong.** `family_errors` and `misclassified` would read -1 as
  qwen3.8-max, so filter `oof_pred >= 0` for those and report the failure rate next to them.
- **Output file names include every setting** (instruction type and variant, k, both seeds,
  framing), so runs in the same folder don't overwrite each other. The held-out run still needs
  its own `--output_path`: its single fold is also called 0.
- **OOD set** (`part3/data/ood_set.pkl`, built by `shared_setup.py`): 900 texts, 50 complete
  prompt blocks (18 models each) sampled by domain from the `new` split of
  [prvsiyan's extended Name That LLM dataset](https://www.kaggle.com/datasets/prvsiyan/prvsiyans-extended-name-that-llm-dataset)
  (CC BY 4.0; unzip it into `data/extended-name-that-llm/`). Same labels, length (~100 words) and
  domain/task mix as ours, but new topics, a different prompt template (style modifiers, dictated
  openings, second person) and a later generation run, which shifts several models' typography
  (e.g. Gemini now uses em dashes, GLM spaced ones, Kimi straight apostrophes). Training side = all of train, as in the held-out pickle. `ood_set.csv` has the same
  texts for the part-1/2 baselines; the ids are in `shared/ood_ids.json`. Labels rest on the
  uploader's provenance checks. Test only: never train or tune on it.
- **Question 4** (`question4_ood.ipynb`): OOD, paraphrased instructions (`minimal-p1..4`, from
  `instruction_paraphrases.json`), attacks on the held-out texts (`heldout_swap_quotes`,
  `heldout_remove_em_dashes`, and `heldout_dipper` from `sbatch part3/dipper.sh --mode content`)
  and a shuffled name order (`minimal-shuffled`). The notebook has the Snellius commands.
- Not done yet: `fine_tuning.py` still has the news prompt (import from `task.py`), and few-shot
  on paraphrases has a fold-key bug (string vs. int). Both belong to steps 2 and 4.

## Step 1 (0-shot / few-shot prompting): status

- [x] Decisions 1–5 (log below) implemented in `generate.py`, `task.py` and
  `eval_analysis_utils.py`
- [x] Analysis code: `predictions_to_result` (strict / after retries), `average_seeds`,
  `recency_rate`, `heldout_scores`
- [x] Snellius setup and sweep scripts (`generate-step1.sh`, `submit-step1.sh`,
  `step1-configs.txt`)
- [x] Runs, items 3–4: fold-0 test (job 30151934), then the 19-run sweep (job 30151935); all
  tasks completed
- [x] Scoring notebook for items 3–4 (`step1_scoring.ipynb`)
- [x] Score items 3–4, pick the final instruction and k, and add the results to the log (item 6:
  everything at chance; final setting 0-shot `minimal`)
- [x] Snellius venv rebuilt in `~/nlp1-team` (it broke when the repo folder was moved); Llama
  licence accepted, `hf auth login` done, fixed date in Llama's prompt
- [x] Llama-1B downloaded on Snellius (`--exclude "original/*"`, the Meta-format copy isn't needed)
- [x] Llama-1B fold-0 test: 0-shot minimal, framing A and C (job 30154868, config lines 1 and 4
  with `--model_name llama-1b-instruct`); at chance too (23 and 25 of 431 correct)
- [x] Final-run lines 20–22 in `step1-configs.txt` (0-shot `minimal`: vote, Llama A and C)
- [x] Final runs on CV: lines 20–22 (job 30212059; see "The final runs")
- [x] Held-out runs: line 1, then lines 4 and 20–22 (job 30212060), in `predictions/heldout/`
- [x] Score item 5 (vote, with the average single sample) and Llama vs Qwen in
  `step1_scoring.ipynb`; results in the log (items 7 and 8)
- [x] Score the held-out runs (`step1_scoring.ipynb`); results in the log (item 9)
- [x] Write-up (draft below, "Step 1: write-up")

## Step 1: write-up

### The question

Can a small chat model tell which of our 18 LLMs wrote a text, just by being asked? No training:
we show it the text and the list of names, and it answers with a name. Guessing at random gets
1 in 18 right, **5.56%**. Part 1 gives the yardstick from the other side: a simple linear
classifier on the hidden states of a similar small model (Qwen3-0.6B) reached **48.7%**. So the
style information is inside such a model. The question is whether asking it for the name gets
that information out.

### What we did

- **Models.** Qwen2.5-0.5B-Instruct as the main model (cheap enough to try many prompts, and the
  base model for step 2), and Llama-3.2-1B-Instruct as a second family of similar size.
- **The prompt.** The system message lists the 18 names and says "respond with the exact name of
  the model that wrote the text, and nothing else"; the user message is the text. Two ways to get
  the answer:
  - **A, let it write:** the model writes a name, and we read it off. If it writes something
    else, the answer counts as wrong.
  - **C, let it score:** nothing is written. We ask the model how likely each of the 18 names is
    as the answer and take the most likely one, like a multiple-choice test answered by
    probability. This always gives a valid name, so it shows whether the model "knows" more than
    it manages to write.
- **What we varied**, one thing at a time:
  - **Instruction:** plain (`minimal`); with an expert role and a hint that style, not topic, is
    what matters (`expert`); with the style cues from our part-1 data analysis, such as curly vs.
    straight quotes and spaced em dashes (`cues`).
  - **Examples (few-shot):** 1, 2 or 4 example texts per model in the prompt, each with its
    answer, with 3 random draws of examples; the same examples in 3 orders; and whether the model
    just repeats the label of the last example it saw (recency bias).
  - **Decoding:** always take the most likely word (greedy), take one random draw, or draw 10
    answers and take the majority vote.
  - **Model family:** Llama-1B against Qwen-0.5B, on the final setting.
- **How we judged it.** As in parts 1 and 2: 5-fold cross-validation (texts answering the same
  writing prompt stay in one fold), balanced accuracy, and a Bayesian test that asks whether two
  settings differ by more than 1 percentage point. The chosen setting was then run once on the
  held-out split (540 texts), which nothing was tuned on.

### What came out

**Everything is at chance.** Apart from 4 examples per model (3.68%, explained below), every
setting scores between 4.6% and 6.3%, against 5.56% for random guessing:

| | balanced accuracy (CV) |
|---|---|
| Qwen, plain instruction, greedy (the final setting) | 5.96% |
| … with the expert role / the style cues | 5.67% / 5.60% |
| … scored instead of written (C) | 6.20% |
| … with 1 / 2 / 4 examples per model | 5.64% / 5.53% / 3.68% |
| … majority vote of 10 samples / one sample | 6.24% / 5.70% |
| Llama-1B, written / scored | 5.10% / 5.37% |
| **Held-out**, Qwen final setting | **4.63%** |

All differences are under 1 point except k = 4's drop. That's smaller than the luck of a random
guesser, whose score moves by about ±1 point from one set of ~500 texts to the next.

### Why: the model doesn't read the text

The model gives (nearly) the same answer whatever the text, like a student who doesn't know the
material and circles the same option on every question. Qwen answers `claude-fable-5` 70% of the
time and `claude-opus-4-6` 28%. Those are the first two names in the list. Llama answers
`claude-sonnet-5` 80% of the time (96% when scoring).

A constant answer is right exactly when the text happens to be from that model, 1 time in 18. So
it scores 5.56% on every fold, and nothing we change in the prompt can move it. That is why all
the comparisons tie.

Where the favourite comes from: partly the place in the list, partly the name itself. When the
names are shuffled (a question-4 run), `claude-fable-5` drops to 16th place and disappears from
the answers. But the new first name gets only 3%. Instead `claude-sonnet-5`, now 4th, takes 87%:
both models seem drawn to the most familiar-sounding name near the top.

### What each experiment adds

- **Instruction.** Describing the task or giving the style cues changes nothing. The cues even
  make the format worse (6.3% unreadable answers against 1.1%): a longer instruction is harder
  for a 0.5B model to follow. A hint like "GPT models use curly quotes" only helps a model that
  checks the text for curly quotes, and this one doesn't look.
- **Scoring vs. writing (C vs. A).** They tie, and C prefers the same names. So the model isn't
  failing to *say* an answer it knows: its probabilities don't depend on the text either.
- **Examples.** 1 or 2 per model don't help, and 4 hurt. The 4-example prompt is about 11,000
  tokens long, and the model loses track of what it should answer: 36% of its answers are
  unreadable. On the readable ones it is still at chance. Seeing a handful of texts per model is
  far too little to pick up differences that part 1's classifiers learned from about 2,000 texts.
- **Order and recency bias.** The order of the examples changes nothing measurable. The model
  also doesn't copy the last example's label. When `claude-sonnet-5` comes last it's predicted
  34% of the time, but in another order, where it isn't last, 71%. That's a liking for the name,
  not for the position.
- **Voting.** Ten random answers from the model mostly say its favourite name, so their majority
  vote says it too. The vote only cleans up the format (almost no unreadable answers). The order
  is the textbook one (one sample < greedy < vote), but the gaps are under 1 point.
- **Llama.** A second family, twice the size, does no better, with a different favourite. The
  favourite comes from the model, not from the texts.
- **Held-out.** The final setting gets 4.63%, chance again. Every number moves by at most
  1.4 points from cross-validation, so the CV folds didn't flatter anything.

### Take-away

Prompting gets nothing out of these models, with any instruction, number of examples, decoding
or model family we tried. Yet part 1 showed the style information is in a small model's hidden
states. The model has no way to connect what it notices in a text to these names. Its
pre-training never linked "spaced em dashes" to `claude-opus-4-6` (the names mean nothing to it),
and a few examples in the prompt can't teach that link. That link has to be trained, which is
what step 2 does: LoRA fine-tuning on the same base model.

**Caveats.** Only small models (0.5B and 1B); larger models might follow the instruction and use
the cues. One sampling temperature (0.7). The `cues` CV scores are slightly optimistic, since the
cues came from analysing the whole training split. The last example's label depends only on the
order seed, so the three seeds always tested the same three last labels.

## Step 1 (0-shot / few-shot prompting): decisions so far

Updated after every change, so this is the record for the write-up and the oral.

1. **Models.** Main: **Qwen2.5-0.5B-Instruct**. It's cheap enough to run many prompt settings on
   all 5 folds with several seeds, it's the tutorial's model, step 2 (LoRA) fine-tunes the same
   base, and it ties to part 1's best result (a linear classifier on Qwen3-0.6B hidden states,
   48.7%): the question becomes whether prompting gets out what that probe found. Second family:
   **Llama-3.2-1B-Instruct** (`--model_name llama-1b-instruct`), the Llama closest in size, so a
   family difference isn't mixed up with a 6× size difference (the course's Llama-3B). Final
   settings only. It's gated: accept Meta's licence on Hugging Face and `.venv/bin/hf auth login`.
   - Fixed on the way: Llama 3.2's chat template writes today's date into the system message
     ("Cutting Knowledge Date: December 2023, Today Date: …"), so the prompt changed from day to
     day. `generate.py` now passes a fixed `date_string` (the template's fallback, 26 Jul 2024).
     The knowledge-date line stays: it's part of Llama's own system message. Qwen's template has
     no date, so its prompts are unchanged.
2. **Framing.** **A (main):** the model writes the name and `parse_label` reads it; it's the only
   framing where sampling settings mean anything. **C (comparison, `--framing score`):** nothing is
   generated; each of the 18 names is put after "Answer:" and scored by its mean log-probability
   (the end-of-answer token included, so `glm-5.3` only wins if the model expects the answer to
   stop there, not continue to `glm-5.3-flash`). C is always valid, gives a probability per class,
   and C right where A is wrong means the model "knew" but couldn't say it. **B (letters A–R) not
   used:** small models favour early letters, and undoing that takes several reshuffled prompts
   per text.
   - Fixed on the way: in transformers 5 `apply_chat_template` returns a `BatchEncoding`, which the
     course's `_prompt_ids` didn't unwrap, so prompting would have crashed on the first batch.
   - Scoring recomputes the long prompt for each of the 18 names; fine for 0-shot, slower for
     few-shot (reusing the prompt's cache would fix that if needed).
3. **Instruction.** Three variants, each differing from `minimal` in one way
   (`--instruction_variant`):
   - `minimal`: the name list and "respond with the exact name". The baseline.
   - `expert`: adds a role and what the task is (authorship of AI text; style, not topic). Does
     describing the task help?
   - `cues`: adds the style cues from our part-1 EDA (curly vs straight apostrophes, spaced vs
     unspaced em dashes, Gemini's vocabulary, GPT's hedging, the Fable/GLM look-alikes). Does
     domain knowledge in the prompt help a model that can't know these fictional models?
   - Protocol: all variants on all 5 folds (0-shot on Qwen-0.5B takes minutes), so the Bayesian
     test applies and fold 0 isn't over-used: 0-shot with framings A and C, few-shot (1 example per
     class) with A only, as C is 18× the cost on long prompts.
   - Expectation: 0-shot near chance (5.6%) for every variant, so an effect may only show with
     examples. The share of unparsable answers per variant is a result too: the instruction changes
     format compliance.
   - Caveat: the cues come from EDA on the whole train split, which includes every CV validation
     fold, so `cues` CV scores are slightly optimistic; the held-out split is clean.
4. **Examples (few-shot).** Framing A, instruction `minimal` (so the effects don't mix with item
   3), 5 folds, 3 seeds per setting.
   - Number: k = 1, 2, 4 random examples per class (prompts of about 3k, 5.5k and 11k tokens).
     Does more help, or does a 0.5B model get worse on long prompts?
   - Order: k = 1 with the same examples (`--seed 0`) in 3 orders (`--order_seed 0/1/2`). Before,
     one seed decided both the examples and their order, so the two effects were mixed up.
   - Recency bias: small models tend to answer the label of the last example. The `_demos.json`
     files record the order, so we can count how often the prediction equals the last example's
     label (against 1 in 18) without extra runs: `recency_rate`, which also gives how often the
     true label is that label. A model that just likes that class would score high in every
     order, so the 3 order runs (same examples, a different last label) separate the two.
   - Seeds: report mean ± sd across the 3 seeds; for the Bayesian test, average the seeds within
     each fold and compare across the 5 folds (the folds are the same for every seed, so seeds
     aren't CV repeats). `average_seeds` does both; the same works for the 3 orders.
   - Fixed on the way: the course's `evaluate_predictions` picks files by substring, so it would
     have read the `_demos.json` files as predictions; it skips them now. It still lumps together
     every k and seed of a few-shot run; `predictions_to_result` (exact names) doesn't.
   - Considered, not run: all 18 answers to one training prompt as the examples (topic fixed, only
     style differs), and picking examples similar to the text being classified.
5. **Sampling (framing A).** "Sampling" means how the model picks each token of its answer: always
   the most likely one (greedy, deterministic) or a random draw from its probabilities
   (temperature reshapes them, top_p cuts the unlikely tail). It doesn't touch the data or the
   examples. For classification, one random draw is on average no better than greedy, so a plain
   temperature sweep would tell us little.
   - Greedy is the main decoding. The course script quietly retried unreadable answers up to 3
     times with sampling and kept only the last string, which hid the share of unreadable answers
     and mixed greedy with sampled answers. Each item now keeps its greedy answer and a `retried`
     flag. The main score is strict: the greedy answer, unreadable counts as wrong. The score after
     retries is reported next to it (`predictions_to_result(..., strict=False)`).
   - Self-consistency (`--num_samples 10 --temperature 0.7`), on the final setting only: 10
     sampled answers per text, majority vote over the readable ones (unreadable only if all 10
     are; ties go to the lowest label id). No retries, since the answers already are samples. The
     vote shares go into `oof_proba`. Compare greedy, the average single sample, the vote and
     framing C (see "Running the step-5 experiments"). If the vote beats greedy but not C, the
     model "knows" the answer and the problem is in writing it out.
   - T = 0.7 rather than 1.0: draws close to the model's own probabilities but with less of the
     unlikely tail, the usual setting for self-consistency. Only one temperature is run (no
     sweep, see above).
6. **Results of items 3–4 and the final setting** (details in `step1_scoring.ipynb`).
   - Every Qwen-0.5B run is at chance (1/18 = 5.56%). The best, 0-shot `minimal` with framing C,
     gets 6.20% ± 0.59; all runs lie within 1 pp of each other, less than the fold-to-fold noise
     of a random guesser (about ±1.1 pp on 432 texts). No instruction, framing or number of
     examples beats another (most of each posterior inside the ±1 pp ROPE).
   - Why: the model gives almost the same answer to every text. 0-shot `minimal` answers
     `claude-fable-5` 70% and `claude-opus-4-6` 28% of the time, the first two names in the
     instruction's list. Framing C ranks the same two first (79% and 19%), so the model doesn't
     "know" the answer and fail to say it. With examples, the favourites shift to
     `claude-opus-4-6` and `claude-sonnet-5`, still independent of the text.
   - It isn't simply "the first name": in the question-4 run with the names shuffled (held-out,
     `minimal-shuffled`), `claude-fable-5` moves to 16th place and disappears from the answers,
     but the new first name, `gpt-5.6-luna`, gets only 3%; `claude-sonnet-5` (4th) takes 87%.
     Llama-1B also prefers `claude-sonnet-5` (5th in the normal list). So position at the top of
     the list matters, and `claude-sonnet-5` seems favoured as a name, probably as the most
     familiar one.
   - k = 4 is worse (3.68%), but only because 36% of its answers are unreadable: on ~11k-token
     prompts the 0.5B model stops following the format. `cues` also hurts the format a little
     (6.3% unreadable at 0-shot against 1.1% for `minimal`).
   - Order and recency: no measurable order effect, and no recency bias. The high "recency"
     rates come from a preference for `claude-sonnet-5`, which is also predicted 71% of the time
     when it isn't the last example. Caveat: the last example's class depends only on
     `--order_seed` (same class for k = 1, 2, 4), so the seeds test the same 3 last labels.
   - **Final setting: 0-shot, `minimal`.** Nothing beats it, it's the plain baseline, it has few
     unreadable answers, and it's the cheapest. Examples only add cost (and at k = 4, unreadable
     answers).
   - **Next, and why.** Three runs on the final setting, all 5 folds, then the held-out run:
     - *Vote (item 5).* It tests whether sampling finds answers greedy decoding misses.
       Expected: chance, since samples at T = 0.7 from a model that is 70% sure of
       `claude-fable-5` mostly say `claude-fable-5`. Cheap at 0-shot, and the write-up needs the
       comparison of greedy, single sample, vote and framing C.
     - *Llama-1B, framing A and C (item 1).* It tests whether another model family does better.
       Its fold-0 test is also at chance (23/431; it answers `claude-sonnet-5` 83% of the time),
       but 5 folds are needed for the Bayesian test against Qwen. Minutes per run.
     - *Held-out run.* It gives the final number on the clean split (the CV folds were also used
       to pick the setting), comparable with parts 1 and 2.
   - **For the write-up:** prompting gets nothing out of these models, while part 1's linear
     probe on Qwen3-0.6B hidden states reached 48.7%. The information is in the model's
     representations, but the model can't turn it into a name. That motivates step 2: LoRA
     fine-tuning trains the model to do exactly that.
   - Considered, not run: shuffling the name list in the instruction per text, to show that the
     70% `claude-fable-5` comes from list position. It wouldn't lift accuracy above chance.
7. **Results of item 5 (sampling)** on the final setting, all 5 folds (`step1_scoring.ipynb`).
   - All four decodings are at chance: vote 6.24% ± 1.00, framing C 6.20%, greedy 5.96%, the
     average single sample 5.70%. The order is the expected one (single sample < greedy < vote),
     but every gap is under 1 pp and inside the ROPE (P(ROPE) 0.68–0.83).
   - The vote mostly fixes the format (0.1% unreadable, against 1.1% greedy and 2.7% for a single
     sample) and answers `claude-fable-5` 72% of the time, like greedy.
   - Vote vs C: −0.04 pp. The vote doesn't measurably beat greedy and ties with C, so there is no
     hidden knowledge that sampling or scoring brings out.
8. **Results of item 1 (Llama-3.2-1B vs Qwen2.5-0.5B)**, final setting, all 5 folds.
   - Llama-1B is at chance too: 5.10% ± 0.52 with framing A, 5.37% ± 0.38 with C. Twice the size
     and another family don't help.
   - It collapses onto one name even more than Qwen: `claude-sonnet-5` 80% of the time with A and
     96% with C (Qwen: `claude-fable-5` 70% and 79%). The two models favour different names, so the
     favourite comes from the model, not from the texts.
   - Llama vs Qwen: −0.86 pp (A) and −0.83 pp (C), undecided between "Qwen better" and
     "equivalent" (P(ROPE) 0.54 and 0.68), almost never "Llama better". With A, part of the gap is
     Llama's 3.8% unreadable answers (Qwen 1.1%). C vs A on Llama: a tie (P(ROPE) 0.92).
9. **Held-out results** (540 texts, 30 per class), the final runs.
   - Qwen 0-shot `minimal` greedy, the main result: **4.63%** balanced accuracy (CV 5.96%).
     Framing C 5.19%, vote 6.11%; Llama-1B 5.56% (A) and 5.37% (C). All at chance (5.56%), within
     about 1 sd of a random guesser (±1 pp on 540 texts), and every change from CV is under
     1.4 pp. The same collapse as on CV (Qwen `claude-fable-5` 75–83%, Llama `claude-sonnet-5`
     79–97%).
   - **Step 1's answer:** prompting a small instruct model gets nothing out of these texts, with
     any instruction, number of examples, decoding or model family we tried. The part-1 linear
     probe on Qwen3-0.6B's hidden states reached 48.7%, so the style information is in a small
     model's representations; asking for a name doesn't reach it. Step 2 (LoRA) tries that.
