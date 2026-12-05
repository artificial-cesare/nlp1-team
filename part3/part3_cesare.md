# Part 3, questions 2 and 3 (Cesare)

Questions 2 (fine-tuning) and 3 (comparisons) of project 3. Each sub-question has the approach we take and a
result placeholder, filled in as results come in. Question 1 is Kazik's (`README.md`, "Step 1"), questions 4
and 5 are Liam's (`question4.ipynb`).

## Status

- [x] Step 1 predictions, logs, pickles and job times fetched from Snellius (`scur0112:~/nlp1-team`);
  Kazik's 5.96% (CV) and 4.63% (held-out) recomputed from the files
- [x] `liam-pizza` merged (question 4 data, predictions and helpers)
- [x] Rewrite `utils/fine_tuning.py` (LoRA and IA³; answer-only loss; no truncation);
  `generate.py` loads any adapter (`--model_name qwen-0.5b-instruct-ft-<tag> --adapter_path ...`)
- [x] Toy run on the Mac (32 texts, see "Toy run" below)
- [ ] Smoke test on Snellius (1 fold), measure time per epoch
- [ ] Tuning on the inner split of fold 0
- [ ] Final runs: 2 methods × 5 folds × 3 seeds, then held-out
- [ ] Question 4 sets with the fine-tuned model (hand-off to Liam)
- [ ] Scoring notebook `step2_3.ipynb`, figures, write-up

## Facts we build on

- Task: which of 18 LLMs wrote a ~100-word text. Chance is 1/18 = 5.56% balanced accuracy.
- Data: 2,159 training texts (120 prompts), 5-fold CV grouped by prompt (`shared/folds.json`, repeat 0);
  540 held-out texts (30 prompts).
- Step 1 (prompting Qwen2.5-0.5B-Instruct and Llama-3.2-1B-Instruct): every setting at chance, 4.6–6.3%.
  The model answers the same name for almost every text. Cost: 2.5 A100-hours, about 325 SBU
  (`kazik_sacct.txt`).
- Part 1 best: linear probe on frozen Qwen3-0.6B-Base layer-14 states, prompt-centred, 48.7% (CV).
  So the style signal is inside a small LLM; prompting can't reach it.
- Prompt format (from `generate.py`): system = the `minimal` instruction (18 names, "respond with the exact
  name"), user = `Input: {text}\nAnswer:`, assistant = the name. Training examples are 360 tokens on
  average (max 594); the answer is `{name}<|im_end|>`.

## Question 2: fine-tuning

### 2.1 What approach did you use and why?

**Approach.** Parameter-efficient fine-tuning (PEFT) of Qwen2.5-0.5B-Instruct, the step 1 model, so
"prompting vs fine-tuning" changes one thing only. The model keeps writing the name (step 1's framing A),
so `generate.py` and the step 1 scoring work unchanged. Two PEFT methods, 8× apart in trainable
parameters, that change the model in different ways:

| Method | What is trained | Trainable parameters |
|---|---|---|
| LoRA | a low-rank correction B·A added to selected weight matrices | 1,081,344 (measured; attention, r = 8) |
| IA³ | one learned scaling vector each for queries, values and the feed-forward output | 141,312 (measured) |

LoRA adds new low-rank directions to the weights; IA³ can only rescale activations the model already
computes. If IA³ comes close to LoRA, the style signal is already in the model's features and only needs
to be routed to the name.

Considered, not run: full fine-tuning (part 1's fine-tuned LUSR did worse than a probe, and its memory
cost is given by calculation below); bottleneck adapters (another library, same role as LoRA); QLoRA
(saves memory, which is no problem at 0.5B); a classification head instead of generating the name;
prompt tuning (learned virtual tokens with the model frozen), dropped because step 1 already shows the
problem is not the prompt: the model's answer doesn't depend on the text at all (decision 7).

**Result.** _pending_

### 2.2 How does this make fine-tuning affordable?

**Approach.** Intuition for LoRA: the pretrained weight matrix W stays frozen, and training learns a
correction ΔW = B·A, where B is d×r and A is r×d with a small rank r. For an 896×896 attention matrix and
r = 8 that is 8 × (896 + 896) = 14k numbers instead of 803k. Gradients and optimiser state (Adam keeps two
running averages per trained weight) exist only for these, so memory is little more than the frozen
model. Full fine-tuning needs about 16 bytes per parameter (weights, gradients, Adam's two averages), about
8 GB for 494M parameters before activations; LoRA needs about 1 GB of frozen bf16 weights plus a few MB.
Each fold's adapter is a few MB on disk instead of a 1 GB model copy. We report the measured trainable
parameters, peak GPU memory and adapter size for each method.

**Result.** _pending_ (measured parameters, memory, adapter size per method)

### 2.3 What hyperparameters did you investigate and why?

**Approach.** One factor at a time from a baseline, as in step 1. Baseline: LoRA, r = 8, α = 16, learning
rate 2e-4, attention layers (q, k, v, o), batch 16, seed 0.

- Epochs ∈ {1, 3, 5}: an epoch is about 90 steps at batch 16, so the course default of 1 epoch at batch 64
  (27 steps) is likely too short.
- LoRA rank r ∈ {4, 8, 16, 64}: capacity against parameters and memory.
- LoRA target modules: attention only vs all linear layers (~4.4M parameters at r = 8).
- Learning rate ∈ {5e-5, 2e-4, 5e-4}.
- IA³ at its usual (higher) learning rates, 3e-3 and 1e-2, with the chosen number of epochs.

Tuning uses an inner split of fold 0's training part (20% of its prompts held out, like `inner_split` in
part 1), so no CV validation fold is used to choose settings.

**Result.** _pending_

### 2.4 What impact on resource consumption?

**Approach.** Every run logs trainable parameters, peak GPU memory, training time per epoch, inference time
per 1,000 texts and adapter size; SBUs come from the job's `sacct` line (gpu_a100, 128 SBU per hour).
Figure: each hyperparameter against accuracy and against time and memory.

**Result.** _pending_

### 2.5 What effect on classification performance?

**Approach.** Balanced accuracy on the inner validation set per setting, plus the share of unreadable
answers. Per-family confusion matrix of the final model: does it separate the look-alike pairs from part 1
(Fable/GLM, the Opus versions, the GPT-5.6 trio)?

**Result.** _pending_

### 2.6 What trade-off did you settle for and why?

**Approach.** The cheapest setting within 1 percentage point of the best one on the inner split (1 point
is the equivalence margin of our Bayesian test), and say what the extra cost of the best setting would buy.

**Result.** _pending_

## Question 3: comparisons

### 3.1 How do the LLM-based approaches compare?

**Approach.** One table over all LLM approaches: 0-shot (written, scored, vote of 10), best few-shot,
Llama-1B, and LoRA and IA³ (mean over 3 seeds). Columns: CV balanced accuracy (mean ± sd
over the 5 folds), held-out balanced accuracy with its 95% interval, unreadable answers, training and
inference cost. Bayesian comparison (3.2) for the pairs that matter: each PEFT method vs 0-shot and LoRA
vs IA³.

**Result.** _pending_

### 3.2 How are you keeping an eye on experimental uncertainty?

**Approach.** Four sources of uncertainty, each with its own tool.

1. **Which texts happen to be in a fold.** Each system gets a score on each of the 5 CV folds; we report
   the mean and the standard deviation (sd) across folds. The sd shows how much the score moves from one
   set of ~430 texts to another.

2. **Is system B really better than system A?** A plain comparison of means ignores that both systems saw
   the same folds, and that the folds share most of their training data. We use the Bayesian correlated
   t-test (`H.compare`, Benavoli et al. 2017), the same test as parts 1 and 2:
   - It works on the 5 paired differences d = score_B − score_A, one per fold. Pairing removes the part of
     the noise both systems share (an easy fold is easy for both).
   - The folds are not independent: any two training sets share 75% of their texts. The test widens the
     uncertainty for this (the Nadeau–Bengio correction): the variance of the mean difference becomes
     var(d) × (1/n + ρ/(1−ρ)), with ρ = test size / total size ≈ 0.2. Without it, the test would be far
     too confident.
   - The result is a probability distribution (the posterior, a Student t) for the true mean difference.
     We split it into three regions: "A better" (difference below −1 point), "practically equivalent"
     (between −1 and +1 point, the ROPE, region of practical equivalence) and "B better" (above +1).
     We report the three probabilities. For example, P(B better) = 0.95 reads "given these 5 folds, 95%
     probability that B is more than 1 point better".
   - The 1-point ROPE is the team's choice from part 1: smaller differences don't matter for the task and
     are inside the noise of one fold.
   - Parts 1 and 2 used 10 CV repeats (50 folds) for cheap models; LLM runs use repeat 0 only.
     `H.compare` then pairs both systems on those 5 shared folds.

3. **Training randomness.** Fine-tuning depends on the seed (adapter initialisation, batch order). Each
   final setting is trained with 3 seeds on every fold. We report mean ± sd across seeds. For the
   Bayesian test we average the 3 seeds within each fold first (`average_seeds`), so the test still sees
   5 paired folds. Seeds are not extra folds: they share the same test texts.

4. **The single held-out score.** The held-out set is scored once, so the CV tools don't apply. We give a
   95% bootstrap interval: draw 30 held-out prompts at random with replacement (some twice, some not at
   all), take all 18 texts of each drawn prompt, recompute balanced accuracy, repeat 2,000 times and keep
   the middle 95% of the scores. We resample prompts and not texts because the 18 texts answering one
   prompt share topic and length, so they are not independent; resampling texts would give too narrow an
   interval. Liam used the same method for the OOD set.

A reference for all of these: a random guesser's balanced accuracy has an sd of about 1 point on 540 texts
(each class recall is a binomial proportion over 30 texts with p = 1/18; averaging 18 of them gives
sd ≈ √(p(1−p)/30) / √18 ≈ 0.99 points). Any score within about 2 points of 5.56% is consistent with chance.

**Result.** _pending_

### 3.3 How about comparisons to projects 1 and 2?

**Approach.** Same folds, same metric, same test, so the numbers compare directly. Anchors from
`shared/results/`: best part 1 (Qwen3-0.6B layer-14 probe, 48.7%), LUSR probe (44.1%), fastText + function
words with an MLP (43.6%), the char n-gram baseline, and the best part 2 LSTM. Key question: does
fine-tuning a 0.5B model beat a linear probe on the frozen states of a similar model?

**Result.** _pending_

### 3.4 How are the results displayed?

**Approach.**
1. Dot plot of every system (parts 1–3) with its interval, sorted, with chance marked.
2. Accuracy against compute (log scale), marking the best system at each cost: the resource argument in
   one figure.
3. Posterior plots (`A.plot_posteriors`) for the 4–5 key pairs.
4. Family-ordered confusion matrices: best PEFT model vs the part 1 probe.
5. Question 2's hyperparameter figures.

**Result.** _pending_

### 3.5 What about the resource perspective?

**Approach.** Per system: training time, inference time per 1,000 texts, peak memory and hardware. Parts 1
and 2 store `seconds` in their result files (laptop CPU); LLM costs come from `sacct` and the run logs
(A100 GPU), with the hardware named, since a CPU minute and an A100 minute are different costs. The
discussion weighs any gain over the 8-second probe against GPU hours, and counts inference too: every
prediction from an LLM costs GPU time, a linear model's almost nothing.

**Result.** _pending_

## Toy run (Mac, 2026-12-05)

Checks of the training code before any GPU time, on fold-0 texts:

- Labels: on all 1,728 fold-0 training examples only the answer (6–10 tokens: the name and the
  end-of-turn token) carries a loss; the prompt and the padding don't.
- No truncation: every text decodes back complete from its token ids.
- The training prompt is token for token the prompt `generate.py` uses at inference (both call
  `task.chat`).
- Overfit test, LoRA r = 8 on attention, 32 texts, 8 epochs, lr 1e-3, batch 2: 1,081,344 trainable
  parameters of 495M (0.22%), adapter 4.4 MB. Training loss 0.74 → 0.08, validation loss (same 32
  texts) 0.44 → 0.06. `generate.py` with the adapter: 28/32 correct, 0 unreadable, 13 distinct names
  (the base model gives almost one name for everything). The pipeline works end to end.
- IA³ (141,312 parameters, adapter 0.6 MB) and prompt tuning (17,920 parameters, 0.1 MB), 1 epoch
  each: both train, save, load in `generate.py` and give 32 readable answers. After 1 epoch IA³ still
  answers mostly one name; prompt tuning already varies its answers.

## Decisions log

1. **Full fine-tuning dropped** (2026-12-05). Part 1's fine-tuned LUSR did worse than a probe, and LoRA's
   saving can be shown by calculation. Replaced by parameter-efficient methods (2.1).
2. **No `trl`.** The course's `fine_tuning.py` imports `trl`, which is not in our dependencies. We use
   `transformers.Trainer` with labels masked to the answer tokens: one dependency fewer, and the
   answer-only loss is explicit and testable.
3. **No truncation.** All 1,728 fold-0 training examples are longer than the course's 256-token limit
   (mean 360, max 594), so every label would have been cut off. Examples are padded per batch and never
   truncated.
4. **Hardware: gpu_a100**, as in step 1, so timings compare.
5. **One prompt builder.** `task.chat` builds the messages for both `generate.py` and
   `fine_tuning.py`, so training and inference prompts can't drift apart. `generate.py` now accepts
   any adapter type: a model named `{base}-ft[-tag]` loads `{adapter_path}/{base}-fold-{fold}/adapter`.
6. **Memory is dominated by the output layer, not the trained parameters.** Qwen's vocabulary has
   152k tokens, so the logits of every position of a batch are large (batch 8 × ~400 tokens in fp32
   ran out of 30 GB on the Mac). On the A100 in bf16 at batch 16 that is about 15 GB, which fits, so
   we keep the simple full-sequence loss. Consequence for 2.4: peak memory will differ little
   between LoRA and IA³, because it is mostly activations, not parameters.
7. **Prompt tuning dropped** (2026-12-05). Step 1 shows the model's answer doesn't depend on the text
   (one name for almost every input, the same under scoring and voting), so the failure is not in the
   wording of the prompt. Only LoRA and IA³ are compared. The toy run had shown prompt tuning works in
   the pipeline (17,920 parameters).
