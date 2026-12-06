# Kaggle roadmap: last shot

**Final submission: 13 Jan 2027.** Entry and team-merge deadline: 6 Jan (join before then).
**To beat:** 48.7% CV (Qwen3-0.6B layer 14, prompt-centred, logistic regression), 47.6% on our held-out split with recovered prompts.
For context, public notebooks report about 72–73% on the leaderboard, using fine-tuned LLMs.

## Rules for every step

1. **Compare on the real passages only:** the shared 5 folds (repeat 0), balanced accuracy, ROPE = 1 pp. Keep a step only if it wins clearly.
2. **Fine-tune on external data only.** The encoder then never sees our folds, so one training run serves all 5 (5x cheaper, no fold leakage). Only the small classifier on top is trained per fold.
3. **Early stopping on the external val** (`load_extended`). Never stop on the real folds: they choose between methods.
4. **The held-out split is used once,** for the final system. Public pretrained weights are out: they may have seen it.
5. **Report every result twice,** raw and prompt-centred, so it compares with the table above.

## The steps

### 0. Safety net (do first)
- Submit the current best system as a Kaggle notebook: offline, weights uploaded as a dataset, prompts recovered by clustering (`shared/prompt_groups.py`).
- Why: it proves the pipeline works, and shows how CV relates to the leaderboard.
- **Done when:** we have a public score.

### 1. Better embeddings: fine-tune on the extended data  *(highest expected gain)*
- **1a. LUSR** (small, fast). Pilot with 2,500 external passages per class, then all 243k. `FinetuneClassifier` exists but must be adapted to train on external rows and stop on the external val.
- **1b. Qwen3-0.6B + LoRA** (`uv add peft`). Same data. Go to 1.7B or larger only if 0.6B beats LUSR and we have a GPU (Snellius or Kaggle).
- **Against overfitting:** LoRA or the top 4 layers only, balanced class sampling, 1–2 epochs, early stopping.
- **Then:** throw away the training head, extract embeddings for our passages, prompt-centre, logistic regression on the folds.
- **Keep if:** it beats 48.7% (centred) by more than 1 pp. The best encoder goes to steps 2 and 3.

### 2. Family first, then model inside the family
- **Family classifier:** on the step 1 embeddings. Merge Claude and GLM into one group (GLM writes like Claude). Qwen and Kimi have one model each, so they need no second stage.
- **Inside each family:** fine-tune with supervised contrastive loss. Positive = same model, different prompt. Hard negative = a sibling model answering the same prompt (the external panels give us these).
- **Combine softly:** P(model) = P(family) x P(model | family). Do not hard-route: a wrong family could never be recovered.
- **First check (cheap):** accuracy inside the family when the true family is given. It is 58.7% for centred LUSR. If contrastive training does not raise it by more than 2 pp, stop.
- **Known limit:** Gemini 3.7 vs 3.8 looks close to indistinguishable (another team: AUC 0.68 with 5,600 training pairs).

### 3. Ensemble
- **Inputs:** out-of-fold log-probabilities of our 3–4 best *different* systems (step 1, step 2, TF-IDF + extended data, fastText) plus Kazik's EDA features (the 14 in `KEEP_FEATURES`).
- **Combiner, in this order:** (1) plain average, (2) logistic regression with strong regularisation, (3) random forest or LightGBM.
- **Why not random forest first:** we have only 2,159 rows for 60–90 inputs, so trees overfit, and they handle log-probabilities less smoothly than a linear model. Trees are worth a try for the EDA features, where thresholds matter ("any spaced em dash?").
- **Expect little from the EDA features alone:** 17 typography counts added only +0.6 pp to LUSR.
- **Keep if:** it beats the best single system by more than 1 pp. Train the combiner with prompt-grouped folds.

### 4. Last mile
- **Prompt centring** and **one-to-one assignment** inside each recovered prompt cluster (48.2% in our earlier LUSR test). Kaggle's groups are incomplete, so test on `kaggle_like_subsample` first.
- Score the final system once on the held-out split, retrain the classifier on all 2,699 passages, and submit. Two final submissions: the best CV system and the safest one.

## Timeline

| Week | Step | Decision at the end |
|---|---|---|
| 1–7 Dec | 0; 1a pilot | Does extended fine-tuning beat 48.7%? |
| 8–21 Dec | 1a full, 1b | Which encoder? |
| 22 Dec – 2 Jan | 2 | Keep the second stage or drop it? |
| 3–9 Jan | 3, 4 | Final system |
| 10–13 Jan | Buffer | Submit |

**If time runs short:** 0 → 1a → 3 → 4. Skip 2.

## Owners and compute

| Step | Owner | Where it runs |
|---|---|---|
| 0, 4 | TBD | Kaggle notebook (offline, 9 h limit) |
| 1 | TBD | Mac for pilots. Rough estimate for LUSR, from our earlier runs: 35 min per epoch at 2,500 per class, 3–4 h on everything. Time one epoch first; Qwen will be slower |
| 2 | TBD | Same as 1 |
| 3 | TBD | CPU |

## Open questions
- Does the TA allow external data? If not, it stays Kaggle-only and out of the report's main results.
- Do we have GPU hours on Snellius?
