"""DIPPER paraphrases for question 4 (GPU, Snellius: sbatch part3/dipper.sh --mode ...).

--mode instruction: 4 paraphrases of the instruction's two sentences (task.INTRO, task.ANSWER);
    the model names stay as they are. Writes part3/instruction_paraphrases.json, which task.py turns
    into the variants minimal-p1 .. minimal-p4.
--mode content: paraphrases every text of the held-out set (the attack). Writes
    part3/data/heldout_dipper_set.pkl in the same layout as heldout_set.pkl.
"""

import argparse
import json
import pickle
from pathlib import Path

import nltk
import torch
from paraphrase import DipperParaphraser
from task import ANSWER, INTRO

PART3 = Path(__file__).resolve().parents[1]

if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("--mode", choices=["instruction", "content"], required=True)
    args.add_argument("--lex_diversity", type=int, default=60)
    args.add_argument("--order_diversity", type=int, default=60)
    args = args.parse_args()

    nltk.download("punkt_tab", quiet=True)
    dp = DipperParaphraser()

    def para(text, seed, **kw):
        torch.manual_seed(seed)
        return dp.paraphrase(text, do_sample=True, top_p=0.75, max_length=512, **kw).strip()

    if args.mode == "instruction":
        # one sentence each: word order barely matters, so vary only the wording
        out, seed = [], 0
        while len(out) < 4 and seed < 50:
            pair = [para(s, seed, lex_diversity=args.lex_diversity, order_diversity=0) for s in (INTRO, ANSWER)]
            if pair not in out and pair != [INTRO, ANSWER]:
                out.append(pair)
            seed += 1
        assert len(out) == 4, "fewer than 4 distinct paraphrases"
        (PART3 / "instruction_paraphrases.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
        print(*out, sep="\n")
    else:
        with open(PART3 / "data" / "heldout_set.pkl", "rb") as f:
            fold = dict(pickle.load(f)[0][0])
        fold["validation"] = [
            (para(t, i, lex_diversity=args.lex_diversity, order_diversity=args.order_diversity), y)
            for i, (t, y) in enumerate(fold["validation"])
        ]
        with open(PART3 / "data" / "heldout_dipper_set.pkl", "wb") as f:
            pickle.dump([{0: fold}], f)
        print(f"{len(fold['validation'])} texts paraphrased")
