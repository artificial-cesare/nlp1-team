# Part 3: shared setup

Everything we need to run the course's part-3 scripts on our task instead of AG News, with the
same folds and metric as parts 1 and 2. Steps 1–4 build on this.

## What's here

- **`utils/task.py`**: the 18 labels (same order as `shared.data` classes, so label ids match
  parts 1 and 2), a first instruction that lists the model names, and `parse_label`, which maps the
  LLM's answer back to a class (-1 if it names none). It takes the longest name it finds, so
  "glm-5.3-flash" isn't read as "glm-5.3".
- **`utils/generate.py`** (course script, adapted): uses `task.py` instead of the news prompt and
  the A–D parser. Few-shot now really uses `--num_examples_per_class` examples per class, shuffles
  them (seeded with `--seed`, so order can be varied), and `--max_new_tokens` defaults to 32
  instead of 300 (the longest name is 8 tokens). `--framing score` doesn't generate: it ranks the
  18 names by their mean log-probability as the answer and writes `{model}_{instr}-score_{k}.json`
  (read back with `predictions_to_result(..., "0-shot-score")`), with probabilities in `oof_proba`.
- **`utils/shared_setup.py`**: builds `data/cross_validation_sets.pkl` from `shared/folds.json`
  (repeat 0, 5 folds grouped by prompt) and `data/heldout_set.pkl` (all of train vs. the held-out
  split). The tutorial's random split would put answers to the same prompt in train and validation.
- **`utils/eval_analysis_utils.py`**: `predictions_to_result(...)` turns `generate.py`'s prediction
  files into the `shared/results` format, so `H.compare` and `shared/analysis.py` work as before.
  `llm_scores(...)` gives balanced accuracy, accuracy, macro-F1 and the share of unparsable answers.

## How to use it

1. Locally, once: `uv run python part3/utils/shared_setup.py`. The pickles aren't in git, so
   `scp part3/data/*.pkl` to Snellius.
2. On Snellius, point the `.sh` scripts at your own venv (they still use the TA's paths) and run,
   e.g. `generate.py --fold 0 --instruction_type few-shot`.
3. Back locally, after copying the predictions folder back (from a notebook in `part3/`):

   ```python
   from utils.eval_analysis_utils import predictions_to_result
   from shared import eval_harness as H, analysis as A
   res = predictions_to_result("predictions", "qwen-0.5b-instruct", "0-shot")
   H.save_result(res)   # only for runs worth keeping
   ```

## Things to know

- **Dev set is fold 0** (431 texts). Try settings there, then run only the chosen ones on all
  5 folds. Fold 0 only gives one score, so dev runs are compared by eye; the Bayesian test needs
  all 5 folds.
- **Unparsable answers (-1) count as wrong.** `family_errors` and `misclassified` would read -1 as
  qwen3.8-max, so filter `oof_pred >= 0` for those and report the failure rate next to them.
- **Output files are `{model}_{instr}_{fold}.json`**, so two runs with different settings in the
  same folder overwrite each other. Use a separate `--output_path` per configuration, and one for
  the held-out run.
- Not done yet: `fine_tuning.py` still has the news prompt (import from `task.py`), there's no
  OOD pickle, and few-shot on paraphrases has a fold-key bug (string vs. int). All of these belong
  to steps 2 and 4.
