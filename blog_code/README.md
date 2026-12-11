# Blog figures: code and data

`blog/` holds the post and the six PNGs it links to (`blog/figures/`), so that folder alone is the submission. This folder holds the code and data behind the figures. Run every script from the repo root with the project environment; each writes its PNG into `blog/figures/`.

All plot scripts import `style.py`, which reuses the publication style of the part 1 EDA figures: fonts and ink colours from `part1/eda.py`, the Purples accent of the quote-style heatmap, and `finish()`, which adds the title, subtitle and caption at the same size as the EDA figures once a figure is shrunk to a 6.5 in doc page, then saves at 200 dpi. To restyle, change `part1/eda.py` (shared with the EDA figures) or `style.py`.

| Figure | Plot (fast) | Data step (slow, needs untracked inputs) |
|---|---|---|
| Fig 1, quote styles, and Fig 2, model profiles | `python blog_code/fig1_fig2_eda.py` (the calls of `part1/project.ipynb`, cells 22-24 and 42-44) | none; needs `data/name-that-llm/split_train.csv` |
| Fig 3, variance by topic and author | `python blog_code/fig3_plot.py` reads `fig3_eta2.csv` | `python blog_code/fig3_eta.py` needs `data/name-that-llm/train.csv` and the embeddings in `cache/` |
| Fig 4, UMAP before and after centring | `uv run --no-sync --with umap-learn python blog_code/fig4_centring_embeddings.py` | none; needs `data/` and the `cache/` embeddings |
| Fig 5, centring gains | `python blog_code/fig5_centring_gains.py` reads `shared/results/*__logreg.json` | none |
| Fig 6, texts per prompt | `python blog_code/fig6_texts_per_prompt.py --repeats 10 --notebook-cache --plot-only` reads `fig6_texts_per_prompt_50folds_notebook-emb.csv` | the same command without `--plot-only` (about 30 s) needs `data/` and two `cache/` arrays from `part1/neural_project.ipynb` step 5: `Qwen--Qwen3-0.6B-Base_L14_mean_d5deeba2cd.npy` and `Qwen3-Embedding-0.6B_native_d5deeba2cd.npy` |

Fig 4 adds umap-learn for that run only. Its left panel's layout changes slightly between runs; the right panel and the neighbour percentages in both titles do not. `part1/centring_embedding_figure.py` runs the same script but writes `part1/figures/s7b_centring_embeddings.png`. The fastText row of Fig 3 is hard-coded in `fig3_plot.py` from the part 2 notebook.

**Fig 5 and Fig 6 agree.** Fig 6 uses the notebook's cached embeddings and its 50 folds, so its 18-text point is the notebook's prompt-centred score: 48.7% in both figures, and raw 34.2% in both. The script prints this check. The unrounded scores differ by 0.06 points (0.4867 against 0.4873 in the saved notebook results): in one fold two regularisation strengths (C = 0.01 and 0.1) tie exactly in inner tuning, and current library versions break the tie the other way. Without `--notebook-cache`, Fig 6 uses part 3's embeddings, which land 0.1-0.2 points off; those runs write their PNGs into this folder, not into the blog.
