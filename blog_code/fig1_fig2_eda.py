"""Fig 1 (quote-style heatmap) and Fig 2 (model profiles PCA): the part 1 EDA figures, made with the same calls as
part1/project.ipynb (cells 22 and 24 for Fig 1, cells 42-44 for Fig 2) on the same train split.

    uv run python blog_code/fig1_fig2_eda.py

Needs data/name-that-llm/split_train.csv. Writes blog/figures/fig1_quote_style.png and fig2_model_profiles.png.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pandas as pd  # noqa: E402
from style import FAMILY_NAME, FIG_DIR, ROOT  # noqa: E402
from style import _eda as eda  # noqa: E402  (part1/eda.py, loaded without the part1 package)

sys.path.insert(0, str(ROOT))
from shared.data import DATA_DIR, family  # noqa: E402


def load_eda_df() -> pd.DataFrame:
    """The notebook's EDA table: the train split with family, length, punctuation and vocabulary features."""
    df = pd.read_csv(DATA_DIR / "split_train.csv")
    df = eda.add_length_features(df)
    df["family"] = df["model"].map(lambda m: FAMILY_NAME[family(m)])
    return eda.add_vocab_features(eda.add_punctuation_features(df))


def fig1(df: pd.DataFrame) -> None:
    qt = eda.quote_style_table(df)
    eda.plot_model_heatmap_wide(
        qt[["curly", "straight", "mixed"]],
        row_labels={"curly": "curly  “ ”", "straight": 'straight  " "', "mixed": "mixed"},
        cmap="Purples",
        title="Which quotation marks each model uses",
        subtitle="Share of each model's responses with quotes, by quote style (blank = 0%)",
        caption="Figure 1. Quote-style heatmap: Share of each quotation marks type across each model's responses that "
        "contain quotes.",
        save_path=FIG_DIR / "fig1_quote_style.png",
        show=False,
    )


def keep_features(df: pd.DataFrame) -> list[str]:
    """The notebook's selection rule: (1) model-level signal after Holm; (2) for each response-level pair with
    |r| >= 0.7, drop the feature with the lower model-level W."""
    candidates = ["n_words", "chars_per_word", "letters_per_word"] + eda.punct_cols() + eda.vocab_cols()
    features = [c for c in candidates if not (df[c].fillna(0) == 0).all()]
    tests = eda.feature_tests(df, features, adjust="holm")
    signal = tests.index[tests[("model", "sig")]].tolist()
    corr = eda.feature_correlations(df, signal, level="response")
    W = tests[("model", "W")]
    dropped = {c for c in features if c not in signal}
    for _, row in eda.correlated_pairs(corr, 0.7).iterrows():
        a, b = row["feature_a"], row["feature_b"]
        dropped.add(a if W[a] < W[b] else b)
    return [c for c in W.index if c not in dropped]


def fig2(df: pd.DataFrame) -> None:
    keep = keep_features(df)
    pca = eda.model_profile_pca(df, keep)
    eda.plot_model_profiles(
        pca,
        dict(zip(df["model"], df["family"])),
        palette=eda.make_palette(df["family"]),
        title=f"{len(pca['scores'])} language models in style space",
        subtitle=f"PCA of each model's mean within-prompt rank on {len(keep)} surface features; "
        "shaded areas group a family's models",
        caption=f"Figure 2. Model profiles (PCA): All 18 models placed by its average writing style across {len(keep)} "
        "surface features (punctuation, typography and word choice).",
        save_path=FIG_DIR / "fig2_model_profiles.png",
        show=False,
    )


if __name__ == "__main__":
    df = load_eda_df()
    fig1(df)
    fig2(df)
    print("wrote", *(p.relative_to(ROOT) for p in sorted(FIG_DIR.glob("fig[12]_*.png"))))
