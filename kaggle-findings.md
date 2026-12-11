# Name That LLM: everything we know so far

One file with every finding from parts 1 to 3 and the Kaggle work, as of 7 Dec 2026. Plans live in `kaggle-roadmap.md` and `next-steps.md`; this file collects what we **learned**. Numbers are balanced accuracy (the Kaggle metric: the mean of the per-class recalls) unless stated. Chance is 1/18 = 5.6%.

**Verdict.** Our best system reaches **48.7%** in cross-validation. Public notebooks score about **72–73%** on the leaderboard with fine-tuned LLMs; on 7 Dec rank 10 was at 80.2% and rank 100 at 73.4%. The biggest lessons: (1) most of the variation between texts is the topic of the prompt, so removing it is worth +8 to +14 pp; (2) the representation limits us, the classifier on top does not; (3) with only ~120 passages per class, fine-tuning overfits, so the external datasets (243k passages) are the main lever left.

**Warning from the competition forum (7 Dec).** Other teams found that prompt-centring and one-per-model assignment, which add +0.10 in grouped CV, give nothing or a loss on the leaderboard. Their explanation, unconfirmed by the hosts, is that the hidden test holds only 1–2 passages per prompt. Sections 4.1–4.3 hold for our CV, but **do not count on them at test time** until an A/B submission shows they help. Details and the plan that follows from them: `kaggle-strategy.md`.

---

## 1. The task and the data

- **Task:** say which of 18 LLMs wrote a short passage. The 18 models fall into 6 families: GPT (5 models), Claude (5), Gemini (4), GLM (2), Qwen (1), Kimi (1).
- **Training data (`train.csv`):** 2,699 passages, columns `id, prompt_id, text, model`. 150 prompts, each answered once by each of the 18 models (one answer missing). Classes are balanced.
- **What a passage looks like:** one paragraph of creative prose, about 110 words, no markdown. Median 130 RoBERTa tokens, maximum 385, so a 512-token limit never truncates anything.
- **Test data:** a code competition. The local `test.csv` has 3 example rows; the hidden test set (about 4,000 passages) has **no `prompt_id`**, and the number of passages per model is **not equal**, so prompt groups in the test set are incomplete.
- **Length carries no signal:** every model writes 35–275 words, apparently controlled by design. Length features alone score 12.3%.

## 2. How we evaluate (so numbers are comparable)

- **Split:** 2,159 passages (120 prompts) for cross-validation; 540 passages (30 prompts) held out and used once per final system.
- **Folds:** 5 folds **grouped by prompt** (no prompt in both train and test), 10 repeats = 50 folds, in `shared/folds.json`. Grouping matters: the Kaggle test prompts are unseen, and a random split would leak the topic.
- **Tuning:** nested. Hyperparameters are picked on an inner split (20% of the training fold's prompts), never on the test fold.
- **Comparing two systems:** Bayesian correlated t-test (Benavoli et al. 2017), which corrects for the overlap between CV training sets. **ROPE** (region of practical equivalence) = 1 pp: differences smaller than 1 pp count as "the same". We keep a change only if it is better with high probability.

## 3. Scoreboard (shared 5-fold or 50-fold CV)

| System | Balanced accuracy |
|---|---|
| **Qwen3-0.6B-Base, layer 14, mean-pooled, prompt-centred, logistic regression** | **48.7%** (held-out 47.6% with recovered prompts) |
| same + one-to-one assignment inside each prompt (LUSR version) | 48.2% (first CV repeat) |
| LUSR style embeddings, prompt-centred, logistic regression | 44.1% (held-out 46.9%) |
| fastText Common Crawl, mean + function-word/punctuation mean, prompt-centred, MLP | 43.6% |
| same with logistic regression | 43.0% |
| fastText Common Crawl mean, prompt-centred | 40.6% |
| GloVe 840B mean, prompt-centred | 38.7% |
| LUSR fine-tuned (top 4 layers, refit on the full fold) | 37.5% |
| LUSR, logistic regression (no centring) | 35.8% |
| Qwen3-0.6B-Base layer 14 (no centring) | 34.2% |
| LUSR fully fine-tuned, 5 or 10 epochs | 33.8% / 33.5% |
| BPE bag-of-words on LUSR's tokeniser, unscaled logistic regression | 32.8% |
| LSTM on fastText, trainable embeddings, prompt-centred | 31.5–32.7% |
| Character 2–4-grams | 26.0–27.0% |
| Hand-made typography counts (17 features) alone | 26% |
| Tiny transformer trained from scratch | 21.6% |
| Qwen3-Embedding (a topic embedder) | 16.1% |
| Length features | 12.3% |
| Prompting Qwen2.5-0.5B or Llama-3.2-1B (0-shot and few-shot) | 4.6–6.3% (chance) |
| Same Qwen2.5-0.5B, LoRA fine-tuned to write the name (inner split) | 15.6% |

Every result file is in `shared/results/` (one JSON per system, with per-fold scores and out-of-fold predictions).

## 4. The main insights

### 4.1 Topic drowns style; remove it with prompt-centring

- In any text embedding, the prompt explains about **65%** of the variance and the author only **3–5%**.
- **Prompt-centring** subtracts the mean embedding of all passages that answer the same prompt. What remains is how each author differs from the others on the same topic. It uses prompt ids only, never labels.
- Gains: LUSR 35.8% → 44.1% (+8.3 pp), Qwen3-Base 34.2% → 48.7% (+14.5 pp), fastText 28.5% → 40.6% (+12 pp). It is the single biggest win we found.
- Code: `shared/prompt_groups.py`, `prompt_centre()`.

### 4.2 The test set has no prompt ids, but we can recover them

- Cluster the test passages by topic: Qwen3-Embedding vectors, average-linkage clustering on cosine distance, with the cut-off threshold tuned on training data. This recovers the prompts almost perfectly (adjusted Rand index 0.988 on our held-out split).
- With recovered clusters, the best system loses only about 1 pp (48.7% CV, 47.6% held-out).
- The hidden test set has unequal classes, so groups are incomplete. Our simulation (`kaggle_like_subsample`: each class keeps 25–100% of its passages) gives 46.9%: centring still works with incomplete groups.
- **But our simulation keeps 5–18 passages per prompt.** Forum reports suggest the hidden test has 1–2, and with fewer than 3 same-prompt passages centring hurts (−0.04 with 1 mate, −0.07 with estimated mates). Re-run the simulation with at most 2 passages per prompt before trusting any of this.

### 4.3 Each prompt has exactly one answer per model: use it

- **One-to-one assignment:** inside a prompt, give the 18 answers to the 18 models so that each model is used once, maximising the total log-probability (Hungarian algorithm, `scipy.optimize.linear_sum_assignment`).
- With centred LUSR it gives 48.2%, and family accuracy rises from 69.5% to 76.5%.
- Caveat for Kaggle: groups are incomplete, so a strict one-to-one rule is wrong there. Two teams submitted it: TF-IDF went from 0.353 to 0.344 on the leaderboard, a ModernBERT model stayed at 0.554. Treat it as a CV artefact.

### 4.4 The representation limits us, not the classifier

- MLP and residual MLP on the same embeddings land within 1 pp of logistic regression, every time.
- Middle layers of a base LLM beat a dedicated style embedder: Qwen3-0.6B-Base layer 14 > LUSR once both are centred.
- Mean pooling beats mean + max pooling (31.9% vs 34.2% on Qwen3 L14).

### 4.5 Fine-tuning on our 2,159 passages overfits

- Full fine-tuning of LUSR: 33.8%, worse than a linear probe on frozen LUSR (35.8%). It overfits after epoch 3.
- Training only the top 4 of 12 layers reaches 35.8%; refitting on the whole training fold, 37.5%. More data helps.
- Fine-tuning gets the **family** right more often (72.9% vs 69.5%) but the **model inside the family** less often (46.0% vs 52.8%). Its capacity goes into the easy distinctions, not where the errors are.

### 4.6 Errors are near-twins inside families

- 52% of errors stay inside the family (17.6% would if errors were random).
- Hardest groups: GPT-5.6 luna / sol / terra; Gemini 3.6 / 3.7 / 3.8-flash; Claude Fable 5 with GLM-5.3 and GLM-5.3-flash.
- **GLM writes like Claude.** Fable and GLM-5.3 centroids have cosine 0.976. In TF-IDF similarity, GLM sits inside the Anthropic cluster.
- Per-class difficulty is the same in every system. It correlates with how pure a class's 10 nearest neighbours are (Spearman 0.75) and with the distance to the nearest other class centre.
- Another team reports Gemini 3.7 vs 3.8 as close to indistinguishable (AUC 0.68 with 5,600 training pairs).

| Method | Balanced accuracy | Family accuracy | Accuracy inside the true family |
|---|---|---|---|
| LUSR, prompt-centred + logistic regression | 44.1% | 75.2% | 58.7% |
| LUSR + logistic regression | 35.8% | 69.5% | 52.8% |
| Qwen3 L14 + logistic regression | 34.2% | 64.1% | 53.3% |

### 4.7 Typography fingerprints (from the exploratory analysis)

- **Spaced em dash (" — "):** only Opus 4.6 and Opus 5 write it (26–29% of their texts).
- **Curly apostrophes (’):** the GPT family uses them; Claude and GLM never do. Quote style depends strongly on the model (Cramér's V = 0.61).
- **Em dash rate** is the strongest single hand-made feature. Gemini barely uses em dashes, colons or hyphens.
- **Vocabulary:** only Gemini has a strong word signature ("profound", "absolute", "microscopic", "tapestry", "within the realm of"). Other families differ mainly in function words.
- **14 hand-made features** survive the significance and redundancy filter (`KEEP_FEATURES` in `part1/project.ipynb`). Two directions explain 68% of how models differ: Gemini vs the rest, and Anthropic + GLM vs OpenAI + Qwen.
- Adding the typography counts to LUSR gives only +0.6 pp: the embeddings already capture most of it.

### 4.8 Preprocessing must keep every character

- Do not normalise quotes, dashes or whitespace. Use Unicode NFC only.
- Tokenisers differ: our own BPE keeps every cue mark as its own token; `roberta-bpe` splits a curly quote into two byte tokens; `qwen3-bpe` glues punctuation to the next word (`—it`). All of them still distinguish the characters.
- Static word embeddings: fastText Common Crawl is best (cased, keeps punctuation, 99.95% coverage). word2vec drops punctuation and *a / and / of / to*, which is exactly the style signal. Whitespace is never a token, so a spaced em dash looks the same as an unspaced one.
- Sparse bag-of-words: standard scaling hurts badly (32.8% unscaled vs 20.0% scaled).

### 4.9 Prompting a small LLM does not work; LoRA helps a little

- Qwen2.5-0.5B-Instruct and Llama-3.2-1B-Instruct asked "which model wrote this?" are at chance in every setting (instructions, few-shot, scoring the names). They answer the same name for almost every text, from the name list, not from the text.
- LoRA fine-tuning of the same 0.5B model to write the name: 15.6% at best (all linear layers, r = 8), still underfitting. IA³ (only rescales existing activations): 9.2%.
- The signal is in the model (a linear probe on Qwen3 hidden states reaches 48.7%), but generating the name is a poor way to read it. A classification head or a probe is far better.

### 4.10 Robustness and distribution shift

- On out-of-distribution passages (prvsiyan's `new` split: same 18 models, new topics, new prompt template), the best system drops from 48.7% to **34.0%**. Character n-grams drop from 23.3% to 19.2%.
- **Typography drifts over time:** in later generations, Gemini uses em dashes, GLM uses spaced ones (our Opus cue), and Kimi uses straight apostrophes. Features learned on the competition data can break on newer external data.
- Swapping quotes or removing em dashes barely moves the Qwen3 system (4–7% of predictions change), but a paraphrase (DIPPER) changes 64% of them.

## 5. External data

Built by `shared/external.py` (pinned versions, checksum-checked), counts in `shared/external_manifest.json`.

| Source | Licence | Rows kept |
|---|---|---|
| `crtproduction/name-that-llm-open-pool` v20 | CC BY-SA 4.0 | 239,186 train |
| `prvsiyan/prvsiyans-extended-name-that-llm-dataset` v13, split `new` | CC BY 4.0 | 4,163 train |

- **Total:** 243,349 training passages over 35,958 prompts, every class covered (Qwen3.8-max is smallest with 4,576; Gemini 3.8-flash largest with 26,650).
- **External validation set:** 3,600 passages, 200 complete 18-model panels. Its prompts are removed from training. Use it for early stopping, so our real folds stay clean for choosing between methods.
- **Filters:** prvsiyan's quality checks; exact duplicates of competition passages removed; em dashes removed from Gemini rows (Gemini uses them in under 2% of competition passages, so newer Gemini rows with em dashes are drift).
- **Left out on purpose:** prvsiyan's `train_regen*` (answers to the competition prompts, held-out ones included: leakage), `new2` (incomplete, stronger drift) and a few small splits.
- **Kept, flagged:** pool rows generated through Kaggle's Benchmarks proxy after the hosts said (28 Oct 2026) the quota is not meant for training data. They are public, and the hosts allow public datasets. Column `late_proxy`; drop with `df[~df["late_proxy"]]`.
- **Rule for us:** public pretrained weights fine-tuned on this competition are out, because they may have seen our held-out prompts.

## 6. What did not work (save yourself the time)

| Tried | Result |
|---|---|
| Bigger classifiers (MLP, ResMLP) on good embeddings | within 1 pp of logistic regression |
| Full fine-tuning of LUSR on our data | worse than a frozen probe |
| Max pooling next to mean pooling | −1.4 to −2.3 pp |
| PCA down to 50–200 dims (fastText) | −4.5 to −6.1 pp |
| LSTMs over word embeddings | 31–33% at best, below a centred mean |
| Tiny transformer from scratch | 21.6% |
| Prompting small instruct LLMs, any setting | chance |
| IA³ fine-tuning | 9.2% |
| Typography counts added to embeddings | +0.6 pp (inside the ROPE) |
| Standard scaling of sparse counts | −13 pp |

## 7. In progress

- **Fine-tune on external data only** (`kaggle_snellius/finetune_external.py`, toy-tested only): LUSR fully, or Qwen3-0.6B-Base cut at layer 14 with LoRA. Options: batches made of whole prompts, prompt-centring inside the network, an auxiliary family head, a supervised contrastive loss with sibling models on the same prompt as hard negatives. The encoder never sees our passages, so one run serves all 5 folds; a logistic regression is then fit per fold.
- **Frozen features from bigger LMs** (`kaggle_snellius/embed_frozen.py`): all-layer hidden states plus 7 likelihood features (surprisal, entropy, rank) per passage, e.g. Qwen3-1.7B-Base.
- **Safety-net submission:** not yet done. No public leaderboard score yet.

## 8. What other teams report (forum, 7 Dec)

Full list with sources in `kaggle-strategy.md`. The short version:

- **Public notebooks: 0.72–0.73** on the leaderboard. They blend LoRA-fine-tuned LLM classifiers (Qwen3-14B, Qwen3-8B, Llama-8B, Qwen3.8-27B) with a likelihood stage that runs the open GLM-5.3 weights, plus hand-made rules for sibling models.
- **Best single model reported: 0.711** (Qwen3.8-27B LoRA, ~250k external passages, fold 0). Dense models beat mixture-of-experts models; bigger dense models keep gaining from more data.
- **Style match beats volume** for external data: flatten to one paragraph, no markdown, Kimi with reasoning on.
- **Grouped CV runs 0.03–0.04 high** once external data is in training.
- Hierarchical (family-first) classifiers and pseudo-labelling did not help others either.
- **Test-time grouping is settled enough:** one team's blend scored 0.6865 in nested CV with full prompt groups and 0.56 on the board; every centring or Hungarian variant they submitted lost 0.009–0.017.
- **Rules:** private sharing of code or data with other teams is forbidden; merge teams (max 5, by 6 Jan) to work together.

## 9. Open questions

- Does the TA allow external data in the course report? (Kaggle allows public datasets.)
- How do CV and leaderboard scores relate? Only a first submission tells us.
- Which layer of a larger model is best? For Qwen3-0.6B it was layer 14 of 28, roughly the middle.

## 10. Glossary

- **Balanced accuracy:** mean recall over classes; equals accuracy when classes are balanced, and is not fooled by unequal classes.
- **Prompt-centring:** subtracting each prompt group's mean embedding from its passages.
- **Linear probe:** a logistic regression trained on frozen embeddings.
- **LoRA:** fine-tuning that freezes the model and learns a small low-rank correction to its weight matrices.
- **IA³:** fine-tuning that learns only scaling vectors for existing activations.
- **LUSR:** a RoBERTa-sized style embedder trained for authorship (Rivera Soto et al.).
- **ROPE:** region of practical equivalence; differences inside it count as no difference.
- **Hungarian algorithm:** finds the best one-to-one matching between two sets given a score per pair.
- **ARI (adjusted Rand index):** agreement between two clusterings; 1 = identical, 0 = chance.
