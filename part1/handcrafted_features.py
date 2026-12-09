"""Hand-engineered stylometric features, as a representation of their own and on top of Qwen3 embeddings.

    .venv/bin/python part1/handcrafted_features.py

Two groups, 29 features in all (hand_features):
- eda_features (23), from the part1/eda.py helpers, exactly the ones the EDA tested: word length, 13 punctuation
  rates (em dash is the strongest single feature), quote style (curly vs straight) and 6 vocabulary rates (of/an,
  hedges, contractions, second person, digits, number words).
- style_features (6), kept from a search of "Signs of AI writing" (Wikipedia) and the attribution literature
  (kaggle-strategy.md, section 11): 3-item lists, Oxford comma share, "AI vocabulary", mean sentence length,
  lexical diversity (MATTR) and trailing "-ing" clauses. Several separate sibling models (GPT-6 from GPT-5.x,
  Gemini 3.7/3.8 from 3.1, Opus 5 from the other Claudes), so results also report sibling accuracy.
Rates are skewed with many zeros, so they enter as log(1 + rate). All comparisons use the shared nested CV with
logistic regression and the Bayesian correlated t-test (ROPE 1 pp); results are printed, not saved. Raw (uncentred)
features are the ones that matter for Kaggle, whose test set has no usable prompt groups.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import re  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from part1.eda import (  # noqa: E402
    QUOTE_MARKS,
    add_length_features,
    add_punctuation_features,
    add_vocab_features,
    punct_cols,
    vocab_cols,
)
from shared import eval_harness as H  # noqa: E402
from shared.data import family, load_data  # noqa: E402
from shared.prompt_groups import prompt_centre  # noqa: E402

QWEN = ROOT / "cache" / "Qwen--Qwen3-0.6B-Base_L14_mean_d5deeba2cd.npy"  # rows in train.csv order
BEST = "qwen3-base-L14-mean-promptcentred/logreg"


NEVER_USED = {"spaced_hyphen_per100", "ellipsis_char_per100"}  # marks no training passage uses (part 1 EDA)


def eda_features(texts: pd.Series) -> pd.DataFrame:
    """One row per text: word length plus log(1 + per-100-word rate) of every EDA punctuation, quote and
    vocabulary pattern. Response length is left out: the EDA found no signal in it."""
    df = add_vocab_features(add_punctuation_features(add_length_features(pd.DataFrame({"text": texts}))))
    words = df["n_words"].replace(0, np.nan)
    for q in QUOTE_MARKS:
        df[f"{q}_per100"] = df[f"n_{q}"] / words * 100
    rates = [c for c in punct_cols() if c not in NEVER_USED] + [f"{q}_per100" for q in QUOTE_MARKS] + vocab_cols()
    return pd.concat([df[["chars_per_word", "letters_per_word"]], np.log1p(df[rates])], axis=1).fillna(0.0)


# Words Wikipedia's "Signs of AI writing" lists as AI vocabulary (2023-2026 lists), matched on lowercased text
AI_VOCAB = (r"\b(?:testament|pivotal|crucial|vital|landscape|tapestry|underscor\w*|highlight\w*|showcas\w*|vibrant|"
            r"enduring|delv\w*|intricate|interplay|foster\w*|nuanced|multifaceted|leverag\w*|realm|seamless\w*|robust|"
            r"profound\w*|resonat\w*|quietly|genuinely|ultimately|essentially|arguably)\b")
LIST3 = r"\b[\w-]+(?: [\w-]+)?, [\w-]+(?: [\w-]+)?,? (?:and|or) [\w-]+"  # "X, Y and Z", items of 1-2 words
OXFORD = r"\b[\w-]+, [\w-]+(?: [\w-]+)?, (?:and|or)\b"                  # the same with a comma before and/or
SENTENCE_END = r"(?<=[.!?])\s+(?=[A-Z“\"'])"


def mattr(text: str, window: int = 50, step: int = 10) -> float:
    """Moving-average type-token ratio: mean share of distinct words in windows of `window` words."""
    w = re.findall(r"[a-z']+", text.lower())
    if len(w) < window:
        return len(set(w)) / max(1, len(w))
    return float(np.mean([len(set(w[i:i + window])) / window for i in range(0, len(w) - window + 1, step)]))


def style_features(texts: pd.Series) -> pd.DataFrame:
    """The 6 features kept from the AI-writing search: list habits, AI vocabulary, sentence length, lexical
    diversity and trailing participle clauses. Rates are log(1 + per-100-word rate)."""
    texts = pd.Series(texts).reset_index(drop=True)
    words = texts.str.split().str.len().replace(0, np.nan)
    sent_len = texts.str.split(SENTENCE_END, regex=True).apply(lambda ss: np.mean([len(s.split()) for s in ss]))
    out = pd.DataFrame({
        "list3_per100": np.log1p(texts.str.count(LIST3) / words * 100),
        "oxford_share": texts.str.count(OXFORD) / (texts.str.count(LIST3) + 1),  # +1: 0 for texts without lists
        "ai_vocab_per100": np.log1p(texts.str.lower().str.count(AI_VOCAB) / words * 100),
        "sent_len_mean": sent_len,
        "mattr50": texts.apply(mattr),
        "ing_tail_per100": np.log1p(texts.str.count(r",\s+[a-z]+ing\b") / words * 100),
    })
    return out.fillna(0.0)


def hand_features(texts: pd.Series) -> pd.DataFrame:
    """All 29 hand features: the 23 EDA features and the 6 style features."""
    texts = pd.Series(texts).reset_index(drop=True)
    return pd.concat([eda_features(texts).reset_index(drop=True), style_features(texts)], axis=1)


def sibling_accuracy(y, pred, classes) -> pd.Series:
    """Among passages whose family is predicted correctly, the share whose exact model is also right, per family
    with siblings and overall (the 'all' row). Half of all errors are between siblings (kaggle-strategy.md)."""
    fam = np.array([family(c) for c in classes])
    y, pred = np.asarray(y), np.asarray(pred)
    with_siblings = [f for f in pd.unique(fam) if (fam == f).sum() > 1]
    same = (fam[y] == fam[pred]) & np.isin(fam[y], with_siblings)  # one-model families are right by construction
    out = {f: (y[same & (fam[y] == f)] == pred[same & (fam[y] == f)]).mean() for f in with_siblings}
    return pd.Series({**out, "all": (y[same] == pred[same]).mean()})


def main():
    D = load_data()
    folds = H.load_folds(D.train["id"].tolist())
    R = H.load_results()

    X_eda = eda_features(D.train["text"]).to_numpy()
    X_hand = hand_features(D.train["text"]).to_numpy()
    row = pd.Series(np.arange(len(D.full)), index=D.full["id"])
    qwen = np.load(QWEN).astype(np.float64)[row[D.train["id"]].to_numpy()]
    print(f"{X_eda.shape[1]} EDA + {X_hand.shape[1] - X_eda.shape[1]} style features, {len(D.train)} passages\n")

    def centre(X):
        return prompt_centre(X, D.groups)

    systems = {
        "eda23/logreg": X_eda,
        "hand29/logreg": X_hand,
        "hand29-promptcentred/logreg": centre(X_hand),
        "qwen3-L14+eda23/logreg": np.c_[qwen, X_eda],
        "qwen3-L14+hand29/logreg": np.c_[qwen, X_hand],
        "qwen3-L14-centred+hand29-centred/logreg": np.c_[centre(qwen), centre(X_hand)],
    }
    res = {name: H.run_cv(X, D.y, D.groups, folds, "logreg", name=name) for name, X in systems.items()}

    print("\nNew vs reference (balanced accuracy, 50 folds; P(new better) / P(equivalent) / P(reference better)):")
    pairs = [
        ("hand29/logreg", R["length/logreg"]),
        ("hand29/logreg", res["eda23/logreg"]),
        ("hand29-promptcentred/logreg", res["hand29/logreg"]),
        ("qwen3-L14+hand29/logreg", R["qwen3-base-L14-mean/logreg"]),
        ("qwen3-L14+hand29/logreg", res["qwen3-L14+eda23/logreg"]),
        ("qwen3-L14-centred+hand29-centred/logreg", R[BEST]),
    ]
    for new, ref in pairs:
        c = H.compare(ref, res[new])  # mean_diff = new - reference
        print(f"  {new}  vs  {ref['name']}: {100 * c['mean_diff']:+.1f} pp  "
              f"({c['p_b_better']:.2f} / {c['p_rope']:.2f} / {c['p_a_better']:.2f})")

    print("\nSibling accuracy (right model, given the right family; out-of-fold, first CV repeat):")
    table = pd.DataFrame({name: sibling_accuracy(D.y, r["oof_pred"], D.classes) for name, r in res.items()})
    print(table.round(3).to_string())


if __name__ == "__main__":
    main()
