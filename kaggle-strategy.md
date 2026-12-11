# Name That LLM: strategy

Version 2, 7 Dec 2026. Sources: our own results (`kaggle-findings.md`), the competition rules, the public leaderboard (Kaggle CLI), nine public notebooks read in full and the forum (thread numbers in brackets: `kaggle.com/competitions/name-that-llm/discussion/<number>`). This replaces steps 0 and 4 of `kaggle-roadmap.md`.

## Verdict

**Team goal (7 Dec): top 10 as a stretch, with no money spent; the plan secures the top 100 (about 0.735–0.74) on the way.** Top 10 (0.802 today, rising) has no public evidence of being reachable from free data; section 9 says when we decide whether to keep pushing. The route is strong readers of our own (all trained on Snellius H100s), trained on the newest public data and blended into a licence-clean copy of the public 0.730 stack, and every change decided on an honest offline validation, never on the board.

| Rank on 7 Dec (8,493 teams) | Score |
|---|---|
| 1 | 0.829 |
| 10 | 0.802 |
| 50 | 0.752 |
| 100 | 0.734 |
| 200–1,000 | 0.729–0.730 |
| 2,000 | 0.721 |

About 2,000 teams sit at 0.72–0.73 on copies of the public notebooks. Top 10 needs +0.07 over them; the teams there almost certainly hold private generated data and large compute. Top 100 needs only +0.005 to +0.01, and the 2,000 tied copies will scatter on the private board, where a robust system gains places.

## 1. Rules that shape the plan

- **Notebook-only submission:** ≤ 9 h on 2×T4 (or CPU), internet off, `submission.parquet`, ~4,000 hidden passages. All weights and data must be attached as public Kaggle datasets or models.
- **5 submissions a day, 2 final picks.** The class mix differs between the public and the private board.
- **External data and models are allowed if publicly available to all at no or "reasonable" cost.** If we generate data, the safe course is to publish it.
- **Private sharing between teams is forbidden:** "Privately sharing code or data outside of Teams is not permitted" (rules 5d and 6a). **Our planned exchange with friends on another team must stay at the level of ideas, or happen through a team merger** (maximum 5 people; merger deadline **6 Jan**; the merged team's submission count must not exceed 5 × days so far). We are 3, so 2 more can join.
- **Winners must open-source code under an OSI licence.** Irrelevant at rank 100, but it explains why public notebooks track licences carefully.

## 2. What the top public stack is (0.730)

Read from `lightningv08/0-730-qwen3-8-27b-pb115-54-feature-glm-vote` and its ancestors (27 datasets, 9 base models attached):

1. **Readers** (LoRA-fine-tuned LLMs with a classification head reading several layers, cut at layer 24): Qwen3-14B, Qwen3-8B, Llama-3.1-8B, Qwen2.5-14B. Honest prompt-grouped out-of-fold scores 0.635 / 0.615 / 0.597, blend 0.643 [761507].
2. **Other members:** a 5-fold Qwen3-Embedding-8B expert, DeBERTa-v3 and ModernBERT encoders, sparse SVM and TF-IDF models fitted during the run, and a Qwen3.8-27B reader at only **3.25% weight** (more weight cost −0.005, twice [761507]).
3. **GLM likelihood stage:** runs the open GLM-5.3 and GLM-5.3-flash weights (3-bit GGUF, streamed in segments with llama.cpp) on the 15–40% of passages with the most GLM/Fable probability, and turns the token scores into 54 or 115 features. **+0.04 out of fold**, mostly GLM recall [761507]. This is the biggest single gain in the public line.
4. **Final pass:** sibling residual, Sibling Odds, Fable guard, a GLM "queue ramp", three typography vetoes (chiefly "an em dash means not Gemini", train has 1 exception in 1,052 em-dash passages), mild Sinkhorn balancing (0.65/0.35), and a GPT-sibling vote. Each adds 0.001–0.005; the forum agrees this part is saturated [761507].

**Noise on the public board:** identical code scored 0.682–0.694 in October and ±0.002 on the current line; a single submission gaining less than 0.005 proves nothing (alexchilton notebook; [761507]).

## 3. What is known not to work (do not spend time here)

| Idea | Evidence |
|---|---|
| Test-time prompt clustering + centring or Hungarian assignment | Lost 0.009–0.017 every time on the board; one blend went from 0.6865 in nested CV to 0.56 on the board (alexchilton); TF-IDF 0.353 → 0.329 [750390]; ModernBERT unchanged [765699]. The likely cause is 1–2 passages per prompt in the test (hosts never confirmed [758516]). |
| Gemini 3.7 vs 3.8 specialist | AUC 0.68 even with 5,600 matched pairs; the readers already reach that; adding it changes −0.0015 to +0.003 [763835] |
| Intra-family gates (Claude, GPT, Gemini, GLM) | 0.000 on the board (alexchilton table) |
| Hierarchical family → model classifier | within noise [751722] |
| More reader backbones on the same data | ±0.004 at most (alexchilton table) |
| New typography vetoes (quote masks) | −0.005 twice [761507] |
| Mixture-of-experts readers (Qwen4-35B-A3B) | 0.556 vs 0.596 for dense 27B on the same data [764822] |
| Pseudo-labelling the test | clusters follow the prompt [765465] |
| Fresh API text used as-is | wrong typography (Gemini em dashes 10–19% vs 0%; parentheses 15% vs 0.3%), wrong lengths; Kimi via OpenRouter recognised at 0% [761507, 763835, 765135] |
| Strong balancing to uniform classes | costs 0.06–0.07 under a skewed test mix [761507] |

## 4. Where our own findings help, and where they don't

| Our finding | Status in the field | Use for us |
|---|---|---|
| Prompt-centring (+8 to +14 pp in CV) | Widely tried; does not transfer at test time | Only inside training (prompt-grouped batches). Several public notebooks already do this ("twin heads", same-prompt triplets in LoRA24), with small gains, so expect little |
| Middle layers beat the last layer | Known; public readers pool layers up to 24 | Use multi-layer readout in our reader; nothing new |
| Fine-tuning learns families, not siblings | Same everywhere (half of errors are siblings) | Confirms that sibling separation is the frontier |
| Typography drifts in newer generations (Liam's OOD test) | Confirmed by three teams | Filter external data hard; add no new vetoes |
| Honest evaluation (prompt-grouped folds, Bayesian test with 1 pp ROPE, Kaggle-like subsamples) | Most public lines tune on the board | **Our real edge:** decide offline, protect the private score |
| Snellius GPUs | Most teams train on 2×T4 or a few rented hours | **Our other edge:** a big dense reader on all the data |
| `kaggle_snellius/finetune_external.py` (LoRA, external-only training, SupCon with sibling negatives) | Close to public recipes | Needs a multi-layer head (public readers read layers 2…24; ours reads one layer) |

## 5. Unexplored or under-explored gaps

Ranked by expected value for us.

1. **A strong dense reader trained on all current public data.** The 0.711 single model (Qwen3.8-27B, ~250k passages, fold 0 [764822]) is not public; the public 27B reader is weak (3.25% weight). Pool-trained CV reads 0.03–0.04 high, so expect about 0.67–0.68 on the board for such a reader alone. As an independent member it brings new errors to the blend, unlike another backbone on the same data.
2. **The newest public data is in no public stack yet:** 24k Claude passages with tuned settings (CC0, 6 Dec [765509]), 13k passages over all 18 models (7 Dec [765712]; licence and settings not yet checked), 8.7k matched Gemini pairs [763835]. The public readers were trained before these existed.
3. **Kimi-K3:** recall about 0.49, the largest room among non-sibling classes. Pool Kimi rows filtered to `gen_reasoning == "high"` raise Kimi recall by +0.09 to +0.17 in TF-IDF tests, but the public stack only uses that filter in a 15%-weight member, where it vanishes [761507]. A reader retrained with filtered Kimi data has not been tried publicly.
4. **Matched-settings generation for weak classes (needs budget).** The forum's top-10 voices agree settings matter more than volume: Kimi with reasoning on, Fable at low effort, Opus 4.8 with adaptive thinking + low effort [749447, 765509]. $100 bought 24k Claude passages. Only worth it for GLM, Fable, Kimi and the GPT-5.6 trio, and the data must then be published.
5. **Likelihood under other open-weight candidates.** The GLM stage works because GLM's weights are open. Check whether Kimi-K3 or Qwen3.8-max weights are public and small enough to stream on 2×T4 in the time left. Likely infeasible (Kimi-class models are very large), so check before spending effort.

## 6. Experiments, in order, with decision rules

| # | Experiment | Where, cost | Decides |
|---|---|---|---|
| E0 | **Fork and submit the licence-clean 0.730 stack unchanged.** Log the runtime of each stage | Kaggle, 1 submission | Our baseline score, and **how many of the 9 h are free** for a new reader. If < 1.5 h free, the new reader must replace a member, not join |
| E1 | **Validation harness.** Public out-of-fold reader predictions (`kaushikkaushik/ntl-honest-oof-l24-readers`) + our prompt-grouped folds, scored on subsamples with at most 2 passages per prompt and skewed class shares (20 draws) | CPU, 1–2 days | Valid if it reproduces the sign of three known board results: Hungarian hurts, GLM stage helps, strong Sinkhorn hurts. If not, we rely on the board with ≥ 2 submissions per change |
| E2 | **Data build.** Extend `shared/external.py` with the three new datasets above and the Kimi reasoning filter; keep our style filters. *In progress (7 Dec): Claude set and 13k set added (275,649 training rows), style filter added; Gemini pairs and Kimi filter still to do* | CPU, 1 day | Fixed training set for E3–E4 |
| E3 | **Reader pilot:** Qwen3-8B LoRA, multi-layer head, on E2 data. Arms: plain cross-entropy vs + SupCon with sibling negatives vs without the new data | Snellius, ~3 short runs | Which recipe wins on E1 by more than the draw spread. Also measures Kimi recall with and without the filter |
| E4 | **Scale up** the winning recipe to the largest dense model whose 4-bit inference fits E0's free time (Qwen3.8-27B or Qwen3-32B class). Estimate: ~50M training tokens per epoch, roughly 5–10 H100-hours per epoch | Snellius | Keep if its out-of-fold score beats the public Qwen3-14B reader (0.635) |
| E5 | **Blend:** add the E4 reader to the stack's out-of-fold log-probabilities; fit its weight on E1; then submit twice | CPU + 2 submissions | Keep if E1 gain > draw spread and both board scores ≥ baseline |
| E6 | Optional, only with budget: matched-settings generation for Kimi, Fable, GLM, GPT-5.6; publish; retrain E4 | API budget, ~1 week | Only if E3 shows the new Claude data helped Fable |

### Where the roadmap's contrastive fine-tuning and ensemble fit

- **Contrastive fine-tuning is an arm of E3, a training recipe for our reader.** Batches hold all the external answers to a few prompts; a supervised contrastive loss pulls passages by the same model together and pushes apart sibling models that answered the same prompt. It targets the sibling errors (half of all errors), and it needs prompt groups only during training, so the test layout cannot break it. The new data makes it more promising than in October: the Claude set has 4–5 Claude models per prompt and the Gemini set has matched 3.7/3.8 pairs, which are exactly the hard negatives the loss needs. **Expectation: small.** Similar same-prompt tricks in public notebooks (LoRA24 triplets, prompt-centred twin heads) gained little, and a 3.7/3.8 specialist on matched pairs plateaued at AUC 0.68. **Rule:** keep it only if it beats plain cross-entropy on E1 by more than the draw spread, and check sibling recall separately. It is coded in `kaggle_snellius/finetune_external.py` (`--batching prompt --supcon_weight`).
- **The ensemble is E5, and it changes shape.** The roadmap's step 3 stacked our own members (0.6B probe, TF-IDF, fastText, EDA features). Against a 0.730 stack those members are too weak to earn weight, and the stack already holds sparse SVM and TF-IDF members. The ensemble is now **the public stack + our big reader**: one weight for our reader's log-probabilities, fitted on the E1 harness (out-of-fold, at most 2 passages per prompt, skewed class shares), plain averaging if it ties. The roadmap's warnings still hold: few rows, so a linear combiner with strong regularisation, never trees on log-probabilities. If time allows, a second reader trained with a different seed or base model is the next member, as independent training runs disagree more than members trained on the same data.

Dropped from version 1: the A/B "group-size test" (the alexchilton table already answers it) and sibling specialists (no measurable gain anywhere).

## 7. Timeline

Per-person weekly plan: section 9. In short:

| Dates | Work |
|---|---|
| 8–14 Dec | E0, E1, E2 and the E3 pilots, in parallel |
| 15–28 Dec | E4: large readers on Snellius, a second large run in week 3; first blends |
| 29–31 Dec | **Snellius access ends 31 Dec:** copy every trained reader off the cluster |
| 29 Dec – 6 Jan | E5; **6 Jan: last day to merge teams** |
| 7–13 Jan | Final picks: **A** = best on E1 validation; **B** = the unchanged public stack plus our reader at a conservative weight. Never pick on public score alone |

## 8. Risks

| Risk | What we do |
|---|---|
| No time left in the 9 h budget | E0 measures it first; replace the weakest member |
| Public inputs withdrawn (has happened [765699, 763819]) | Copy every input into our own private Kaggle datasets on day 1 |
| Snellius queue or budget | Pilot at 8B; one run per size |
| Snellius access ends 31 Dec | Last training job ends 28 Dec; outputs copied off by 31 Dec. Afterwards no more training: Kaggle's GPUs only run and time the notebook |
| Leaderboard overfitting | Decide on E1; the board only confirms |
| Private sharing with friends | Ideas only, or merge |
| Course rules on external data | Course report stays on our own pipeline |

## 9. Team split (no money spent)

Three lanes that run in parallel and meet only through fixed file formats, so nobody waits on anyone.

| Lane | Owner | Owns | Why |
|---|---|---|---|
| **Readers** | Cecce | E3, E4: training recipe (multi-layer head, contrastive arm), Snellius jobs, scaling to 27–32B | Wrote the part 3 LoRA pipeline and `kaggle_snellius/` |
| **Data and validation** | Kazik | E1 harness, E2 data (Gemini pairs, Kimi filter, style audits), per-class error analysis; from week 2 a **second, different reader** on Snellius as an ensemble member (on his own account if he has one: 2 more job slots) | Did the EDA, tokenisers and part 3 step 1 runs |
| **Stack and submissions** | Liam | E0 fork, copies of every input into our own datasets, runtime budget, packaging our readers for 2×T4, E5 blend, the submission log, final picks with robustness checks | Did the OOD and attack tests (question 4); final picks are a robustness question |

**Hand-off formats (agree on day 1):**
1. **Out-of-fold file** for every member, ours or public: `oof_<name>.npz` with `ids` (train.csv ids), `logp` (n × 18 log-probabilities, class order of `shared.data.load_data().classes`) and `fold`. Reader lanes produce these; the stack lane consumes them.
2. **Harness:** `score(oof) -> (mean, spread)` over 20 test-like draws. Nothing is submitted without this number in the submission log.
3. **Reader package:** a private Kaggle dataset with the merged weights (or adapter), an inference script and its time per 1,000 passages on 2×T4.

**Compute:** all training on Snellius until 31 Dec (about 48,000 SBU, roughly 250 H100 hours). Kaggle's free GPUs only run the submission notebook and time each packaged reader on 2×T4; the weekly quota (about 30 h per person) covers that. A merger with friends adds up to 2 people at no cost.

**Weekly plan and gates:**

| Week | Cecce (readers) | Kazik (data, validation) | Liam (stack) | Gate at the end |
|---|---|---|---|---|
| 8–14 Dec | Qwen3-8B pilots: 7 arms (E3), including cut layer, epochs and all data | Harness (E1); finish E2 | Fork 0.730, runtime log, input copies (E0) | Harness reproduces 3 known board results; baseline score on the board |
| 15–21 Dec | 27B and 14B readers with the pilots' winning recipe (E4) | Error audit of the 8B pilots; start second reader | 8B reader packaged and timed; first blend submission | Does the 8B reader beat the draw spread on the harness? |
| 22–28 Dec | Two more large runs (one per job slot): a fix of the 27B, or another seed or base model; last Snellius job ends 28 Dec | Second reader out-of-fold | Blend the large reader | **Top-100 check:** blend ≥ 0.735 on the board |
| 29 Dec – 6 Jan | Copy all outputs off Snellius by 31 Dec; package readers with Liam | Second reader packaged | Blend weights; **merger decision by 6 Jan** | **Stretch check:** blend ≥ 0.75? If not, stop chasing top 10 and spend the last week on robustness |
| 7–13 Jan | Freeze | Robustness under skewed class shares | Final picks A and B | Submit |

**What top 10 would take:** about +0.07 over the public stack. The most plausible free route is two or three strong, independently trained readers (different base models, all ~300k public passages) blended with the GLM stage; no public evidence shows it reaches 0.80, so the 28 Dec and 6 Jan gates decide whether we keep trying.

## 10. Decisions needed from the team

1. Agree on the lane split in section 9 (a proposal), and on the hand-off formats on day 1.
2. Who is available over the holidays. Snellius: about 48,000 SBU until 31 Dec; the plan uses about 15,000, so time and the 9 h Kaggle limit bind, not budget.
3. Merge with friends' team before 6 Jan, or keep the exchange to ideas?
4. E6 (paid generation) is off: the team decided on no money spent (7 Dec).

## 11. What tells one model from another? A search (9 Dec)

A record of how we looked for new signals, written so it can become part of the blog post. Each idea starts from where a model's habits come from (tokenizer, pretraining data, post-training, decoding), is tested on our 2,159 training passages and kept only if it adds something to what we already have.

### 11.1 Topic first: why centring worked, in one picture

Before looking for new signals we checked what the embeddings already encode. `blog/figures/fig4_centring_embeddings.png` (script `blog_code/fig4_centring_embeddings.py`) shows a UMAP map (a 2-D layout that keeps nearby points nearby) of the Qwen3-0.6B-Base layer-14 embeddings, before and after prompt-centring. Before centring, every passage sits on a small island with the other answers to the same prompt: 97% of each passage's 10 nearest neighbours answer the same prompt, and only 21% come from the same family. The prompt explains 63% of the embedding variance and the model 3%. After centring, the islands vanish and the points group by family (2% same prompt, 59% same family); Gemini separates cleanly. Topic drowns authorship until it is removed, which is why centring gave +14.5 pp in CV. It cannot be used on Kaggle's test (section 3), so the search below looks for signals that need no prompt groups.

### 11.2 The EDA's features as a representation (part1/handcrafted_features.py)

The 23 features the part 1 EDA tested (word length, 13 punctuation rates, 4 quote rates, 6 vocabulary rates) reach 28.3% balanced accuracy alone with logistic regression, against 12.3% for length only. Added to the raw Qwen3-0.6B embedding they give +2.3 pp (P(better) 0.91), the setting Kaggle's test forces. Prompt-centred, all 29 hand features of 11.3 add +1.5 pp to the best centred system (50.3%, P(better) 0.74: inconclusive). Punctuation depends less on topic than embeddings do, so centring helps them less (+5.7 pp against +14.5 pp).

### 11.3 New candidate signals and what they gave

Sources: Wikipedia's "Signs of AI writing" (a field guide of the WikiProject AI Cleanup), "Idiosyncrasies in Large Language Models" (Sun et al., ICML 2025: 97% accuracy across five chatbots; the signal lives in word-level distributions and survives paraphrasing), FDLLM (tokenizer boundaries and sampling noise as fingerprints) and TRACE (token ranks under a small reference model). Kendall's W is the EDA's within-prompt test (0: models order randomly from prompt to prompt; 1: same order on every prompt). For scale, the em dash has W = 0.48.

| Signal (origin) | W | Who drives it | Verdict |
|---|---|---|---|
| 3-item lists, "X, Y and Z" (post-training) | 0.21 | GPT-5.5/5.6 and Qwen high; GPT-6 back at average | Kept |
| Oxford comma share (post-training) | 0.21 | same as lists | Kept |
| "AI vocabulary" from Wikipedia's lists: pivotal, testament, landscape, underscore, quietly... (post-training) | 0.15 (0.42 between families) | Gemini | Kept |
| Mean sentence length (post-training) | 0.11 | GPT-6 shortest of the GPTs, as Wikipedia notes for GPT-6; Opus 4.6 longest | Kept |
| Lexical diversity, MATTR: share of distinct words in a sliding 50-word window | 0.11 | Gemini 3.7/3.8 high, 3.1 low; Opus 5 lowest of the Claudes | Kept |
| Trailing "-ing" clauses, ", highlighting..." (post-training) | 0.09 | Gemini, Qwen, Sonnet 5 | Kept |
| "serves as / stands as"; sentence openers But/And/So, This/It | 0.04-0.07 | weak | Dropped |
| Negative parallelism: "not just X", "rather than", "it's not X, it's Y" | 0.05 | weak everywhere | Dropped, despite its fame |
| British spelling, colon + capital, question endings, number ranges | ≤ 0.02 | none | Dropped |
| Math notation: superscripts, the minus sign −, Greek letters | 0.01 | Opus and GLM superscripts; only GPT-5.6/6 use −; Kimi Greek | Too rare (1-2% of passages) |
| Own-tokenizer efficiency: is a model's text cheaper to encode with its own tokenizer? (tokenizer) | ≤ 0.03 | No: GPT text is not cheaper under GPT's o200k tokenizer, nor Qwen's under Qwen's | Failed; -0.1 pp in CV |
| Chinese-origin traces in GLM, Kimi and Qwen: CJK characters, full-width punctuation (pretraining data) | none | no such character in any passage | Failed |

The 6 kept features (`style_features`) add +0.8 pp to the 23 alone and +0.5 pp on top of Qwen3, both within the 1 pp ROPE (P(rope) 0.55 and 0.65). All 29 together add +2.7 pp to raw Qwen3 (36.9%, P(better) 0.97). Their value is narrower than the overall score shows: several of them separate siblings, the models of one family that cause half of all errors. With Qwen3, sibling accuracy (the right model, given the right family) rises from 51.1% to 52.3%: Gemini +2.7 pp, Claude +1.5 pp, GLM -3.0 pp. The general lesson matches Wikipedia's: these signs drift with each model generation (GPT-6 dropped GPT-5's list habit and shortened its sentences), so they tell versions apart better than families. All 29 hand features are now `hand_features`; the comparison script reports sibling accuracy next to balanced accuracy.

### 11.4 The idea worth GPU time: likelihood under an open relative of each family

The public stack's biggest single gain (+0.04) is the GLM stage: GLM's weights are open, and GLM finds its own text unsurprising. The same logic extends to closed models that have an open relative from the same lab, trained on similar data with the same tokenizer:

| Family | Open relative | `frozen-configs.txt` line |
|---|---|---|
| Qwen | Qwen3-8B-Base, Qwen3.8-27B | 2, 9 (configured since 7 Dec, never run) |
| GLM | GLM-4-9B (an older GLM; the stack's GLM stage uses GLM-5.3 itself) | 8 |
| GPT | gpt-oss-20b, OpenAI's open-weight model (Apache 2.0) | 10 (new) |
| Gemini | Gemma 4 12B, same lab and tokenizer | 11 (new) |
| Kimi | open weights exist but are too large for 2×T4 | none |
| Claude | none | none |

`embed_frozen.py` already computes 7 likelihood features per passage (mean and spread of surprisal, entropy, token rank, share of tokens that were the model's first choice). The first-choice share also reads the sampling temperature, which providers set differently. Changes for these runs: `embed_frozen.py` reads sizes through `config.get_text_config()`, because Gemma 4 loads as a multimodal model; both new architectures were checked end to end on randomly initialised small copies. `kaggle_snellius/stack.py --lm` feeds the likelihood features of several relatives into one regression, so it can use their ratios (GPT text should be less surprising under gpt-oss than under Gemma), and reports what they add overall and between siblings.

**Laptop check (9 Dec), Qwen3-0.6B-Base as the only relative** (5 folds of the first CV repeat, so wider error bars than the 50-fold numbers above). The 7 likelihood features add +2.7 pp to the 29 hand features (31.7% against 28.9%, P(better) 0.82) and lift sibling accuracy from 42.0% to 45.1%, mostly for GPT (+4.6 pp) and Gemini (+4.7 pp). On top of the raw Qwen3 embedding classifier and the hand features they add +1.1 pp (37.8%, P(better) 0.55, inconclusive); GLM siblings drop by 5.8 pp. That three-part stack beats the raw Qwen3 classifier alone by +3.7 pp (P(better) 0.95), a laptop version of the planned ensemble (fine-tuned reader, contrastive representations, hand features). A 0.6B Qwen is a weak relative of every family. Likelihood is cheap to add and helps where the representation is weak, so the matched relatives on Snellius are worth their 1 h jobs.

**On Snellius** (after the week-1 pilots, which have priority for the 2 job slots), from `~/nlp1-cesare`:

```bash
for m in openai/gpt-oss-20b google/gemma-4-12B zai-org/GLM-4-9B-0414; do   # login node; rerun if killed: it resumes
  uv run --no-project --with huggingface_hub hf download $m || break
done
sbatch --array=10 --partition=gpu_h100 --cpus-per-task=16 --time=00:20:00 kaggle_snellius/frozen.sh --limit 64  # smoke test
sbatch --array=2,8 --time=01:00:00 kaggle_snellius/frozen.sh                                                  # A100
sbatch --array=9-11%2 --partition=gpu_h100 --cpus-per-task=16 --time=01:00:00 kaggle_snellius/frozen.sh       # H100
```

**Scoring on the laptop:**

```bash
rsync -avh --include='*/' --include='labelled.npz' --include='info.json' --exclude='*' \
  scur0112@snellius.surf.nl:nlp1-cesare/outputs/kaggle/frozen/ outputs/kaggle/frozen/
F=outputs/kaggle/frozen
uv run python -m kaggle_snellius.stack --hand --lm $F/{Qwen--Qwen3-8B-Base,zai-org--GLM-4-9B-0414,Qwen--Qwen3.8-27B,openai--gpt-oss-20b,google--gemma-4-12B}/labelled.npz
uv run python -m kaggle_snellius.stack --members p1-base --hand --lm $F/openai--gpt-oss-20b/labelled.npz   # on top of a reader
```

**Decision rule:** a relative is worth packaging for Kaggle if its features, added to the best reader stack, gain more than the E1 draw spread or raise sibling accuracy in its own family. Then Liam checks it fits the 9 h notebook (gpt-oss-20b is a mixture of experts with about 3.6B active parameters, so it is the cheapest to run). One untested refinement: gpt-oss and Gemma 4 are chat-tuned, and the passages were written as chat answers, so scoring each passage inside the chat template may sharpen the signal.

### 11.5 Files

| File | What |
|---|---|
| `blog_code/fig4_centring_embeddings.py` | UMAP figure of 11.1 (`uv run --no-sync --with umap-learn python ...`) |
| `part1/handcrafted_features.py` | `eda_features` (23), `style_features` (6), `hand_features` (29), `sibling_accuracy`; the CV comparisons of 11.2-11.3 |
| `kaggle_snellius/stack.py` | Stacks saved readers, hand features and likelihood features with one logistic regression |
| `kaggle_snellius/frozen-configs.txt` | Lines 10-11: gpt-oss-20b and Gemma 4 12B |
