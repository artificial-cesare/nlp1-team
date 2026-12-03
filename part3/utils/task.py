"""Name that LLM as a prompting task: the 18 labels, a first instruction and the output parser.

Plain Python with no dependencies, so generate.py can import it on Snellius without the data.
"""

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

# First version of the instruction (system message); step 1 experiments with alternatives.
INSTRUCTION = (
    "You are given a short text written by one of these language models:\n"
    + "\n".join(f"- {name}" for name in LABELS)
    + "\nRespond with the exact name of the model that wrote the text, and nothing else."
)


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
