"""Name that LLM as a prompting task: the 18 labels, a first instruction and the output parser.

Plain Python with no dependencies, so generate.py can import it on Snellius without the data.
"""

import json
import random
from pathlib import Path

# The 18 classes in shared.data.load_data().classes order (sorted): label id = position.
LABELS = [
    "claude-fable-5",
    "claude-opus-4-6",
    "claude-opus-4-8",
    "claude-opus-5",
    "claude-sonnet-5",
    "gemini-3.1-pro-preview",
    "gemini-3.6-flash",
    "gemini-3.7-flash",
    "gemini-3.8-flash",
    "glm-5.3",
    "glm-5.3-flash",
    "gpt-5.5",
    "gpt-5.6-luna",
    "gpt-5.6-sol",
    "gpt-5.6-terra",
    "gpt-6-astra",
    "kimi-k3",
    "qwen3.8-max",
]

# Instruction variants (system message). Each differs from "minimal" in one way only; all share the
# same name list and answer line. Step 1, item 3 compares them (generate.py --instruction_variant).
NAMES = "\n".join(f"- {name}" for name in LABELS)
INTRO = "You are given a short text written by one of these language models:"
HEAD = INTRO + "\n" + NAMES
ANSWER = "Respond with the exact name of the model that wrote the text, and nothing else."

# expert: adds a role and what the task is about
EXPERT = (
    "You are an expert in authorship attribution for AI-generated text. All texts answer similar "
    "creative-writing prompts, so the topic does not tell the models apart; their writing style "
    "does: punctuation, word choice and sentence rhythm."
)

# cues: adds the style cues from our part-1 EDA (part1/project.ipynb, next-steps.md). The EDA used
# the whole train split, which contains every CV validation fold, so CV scores for "cues" are
# slightly optimistic; the held-out split is clean.
CUES = """Clues from how these models write:
- GPT models usually write curly apostrophes and quotes (’ “ ”); Claude and GLM models write straight ones (' ").
- Gemini models rarely use em dashes, colons or hyphens.
- Claude Opus 4.6 and Claude Opus 5 often put spaces around an em dash ( — ); Claude Fable 5 and the GLM models use em dashes without spaces (—).
- Gemini 3.1 Pro likes grand words such as "profound", "absolute", "abyss" and "tapestry".
- GPT models hedge more (may, might, could, perhaps).
- Claude Fable 5, GLM-5.3 and GLM-5.3-flash write very similarly."""

INSTRUCTIONS = {
    "minimal": HEAD + "\n" + ANSWER,
    "expert": EXPERT + "\n\n" + HEAD + "\n" + ANSWER,
    "cues": HEAD + "\n\n" + CUES + "\n\n" + ANSWER,
}

# Question 4 stress test: the same names in another order (seed 0)
SHUFFLED = random.Random(0).sample(LABELS, len(LABELS))
INSTRUCTIONS["minimal-shuffled"] = (
    INTRO + "\n" + "\n".join(f"- {name}" for name in SHUFFLED) + "\n" + ANSWER
)

# Question 4: DIPPER paraphrases of INTRO and ANSWER (names unchanged), made by
# utils/dipper.py --mode instruction. Only there once that job has run.
PARAPHRASES = Path(__file__).resolve().parents[1] / "instruction_paraphrases.json"
if PARAPHRASES.exists():
    for i, (intro, answer) in enumerate(json.loads(PARAPHRASES.read_text(encoding="utf-8")), 1):
        INSTRUCTIONS[f"minimal-p{i}"] = intro + "\n" + NAMES + "\n" + answer

INSTRUCTION = INSTRUCTIONS["minimal"]  # the first version, kept for compatibility

# Llama 3.2's chat template writes today's date into the system message, so the prompt would change
# from day to day; this fixed date (the template's own fallback) keeps runs reproducible. Qwen's
# template has no date and ignores it.
CHAT_DATE = "26 Jul 2024"


def chat(text: str, instruction: str) -> list[dict]:
    """The prompt as chat messages; generate.py (prompting) and fine_tuning.py (training) share it."""
    return [
        {"role": "system", "content": instruction},
        {"role": "user", "content": f"Input: {text}\nAnswer:"},
    ]


def parse_label(generated_string: str) -> int:
    """Map the LLM's output to a label id, or -1 if no model name is found.

    Exact match first; otherwise the longest name contained in the output, so that "glm-5.3-flash"
    is not read as "glm-5.3". Spaces count as hyphens ("Claude Opus 5").
    """
    text = generated_string.strip().lower().replace(" ", "-")
    if text in LABELS:
        return LABELS.index(text)
    found = [name for name in LABELS if name in text]
    if not found:
        return -1
    return LABELS.index(max(found, key=len))
