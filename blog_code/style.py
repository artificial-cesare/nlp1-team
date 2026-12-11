"""Shared style for the blog figures: the same publication style as the part 1 EDA figures
(graphs/eda/quote_style_heatmap.png, model_profiles_pca.png).

Fonts, ink colours and the doc-sized title, subtitle and caption come straight from part1/eda.py,
so a style change there carries over here. eda.py is loaded by file path: importing the part1
package would pull in torch and the rest of part 1 through part1/__init__.py.
"""

import importlib.util
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.transforms import Bbox

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "blog" / "figures"  # the PNGs the blog post links to
_spec = importlib.util.spec_from_file_location("_eda", ROOT / "part1" / "eda.py")
_eda = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_eda)

INK, INK_MUTED, RULE = _eda._INK, _eda._INK_MUTED, _eda._RULE
DASH = (0, (4, 3))  # the dashed reference-line pattern of the PCA figure

# One accent hue, the Purples ramp of the quote-style heatmap, plus neutral greys
PURPLES = plt.get_cmap("Purples")
ACCENT = PURPLES(0.82)  # author share, prompt-centred
ACCENT_LIGHT = PURPLES(0.35)  # topic share
BLANK = PURPLES(0.06)  # the heatmap's empty cell: "everything else"
RAW = "#a3a3a3"  # raw embedding

# Model families: the names and colours of the EDA figures (tab10 over the sorted names)
FAMILY_PALETTE = _eda.make_palette(["Anthropic", "GLM", "Google", "Kimi", "OpenAI", "Qwen"])
# shared.data.family() gives the model prefix family; the figures name the lab instead
FAMILY_NAME = {"GPT": "OpenAI", "Claude": "Anthropic", "Gemini": "Google", "GLM": "GLM", "Qwen": "Qwen", "Kimi": "Kimi"}

plt.rcParams.update(
    {
        **_eda._BLOG_RC,
        "text.color": INK,
        "axes.labelcolor": INK_MUTED,
        "axes.labelsize": 10,
        "axes.labelpad": 8,
        "axes.edgecolor": RULE,
        "xtick.color": INK_MUTED,
        "ytick.color": INK_MUTED,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "xtick.major.size": 3,
        "ytick.major.size": 3,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "savefig.facecolor": "white",
    }
)


def finish(fig, ax, path, *, title, subtitle, caption, base):
    """Fix the layout, add title, subtitle and caption sized for a 6.5 in doc page (as in the EDA
    figures), and save at 200 dpi.

    ``base``: points between the axes top and the subtitle, enough
    to clear anything drawn above the axes. Everything else must be drawn on ``ax`` (not ``fig``),
    so the text is measured and wrapped against it. ``ax`` may be a list of panels: the text is then
    measured against all of them together.
    """
    fig.tight_layout()
    if not isinstance(ax, plt.Axes):
        ax = _frame(fig, ax)
    _eda._doc_text(fig, ax, title, subtitle, caption, base=base)
    fig.savefig(path, dpi=200, bbox_inches="tight")


def _frame(fig, axes):
    """An invisible axes covering every panel with its labels, titles and legend, so the doc text is
    measured and placed against the whole figure body."""
    r = fig.canvas.get_renderer()
    boxes = [a.get_tightbbox(r) for a in axes] + [
        a.get_legend().get_window_extent(r) for a in axes if a.get_legend()
    ]
    bb = Bbox.union(boxes).transformed(fig.transFigure.inverted())
    frame = fig.add_axes(bb.bounds)
    frame.set_axis_off()
    return frame
