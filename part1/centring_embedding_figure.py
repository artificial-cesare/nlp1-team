"""Figure: UMAP of Qwen3-0.6B-Base layer-14 embeddings before and after prompt-centring (notebook step 7b).

    uv run --no-sync --with umap-learn python part1/centring_embedding_figure.py

Writes part1/figures/s7b_centring_embeddings.png with the blog script (blog_code/fig4_centring_embeddings.py), which holds
the code and the shared blog style; see its docstring for the method.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "blog_code"))

from fig4_centring_embeddings import main  # noqa: E402

if __name__ == "__main__":
    main(ROOT / "part1" / "figures" / "s7b_centring_embeddings.png")
