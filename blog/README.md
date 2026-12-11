# Blog figures

Code and data behind the blog figures. Run every script from the repo root with the project environment.

All plot scripts import `blog/style.py`, which reuses the publication style of the part 1 EDA figures (`graphs/eda/quote_style_heatmap.png`, `model_profiles_pca.png`): fonts and ink colours from `part1/eda.py`, the Purples accent of the heatmap, and `finish()`, which adds the title, subtitle and caption at the same size as the EDA figures once a figure is shrunk to a 6.5 in doc page, then saves at 200 dpi. To restyle, change `part1/eda.py` (shared with the EDA figures) or `blog/style.py`.

| Figure | Plot (fast, tracked inputs only) | Data step (slow, needs untracked inputs) |
|---|---|---|
| Fig 2, variance by topic and author | `python blog/fig2_plot.py` reads `fig2_eta2.csv` | `python blog/fig2_eta.py` needs `data/name-that-llm/train.csv` and the embeddings in `cache/` |
| Fig 3, centring gains | `python blog/fig3_dumbbell.py` reads `shared/results/*__logreg.json` | none |
| Fig 4, texts per prompt | `python blog/fig4_plot.py` reads `fig4_texts_per_prompt.csv` | `python blog/fig4_sim.py` needs the same data and `cache/` embeddings |

The fastText row of fig 2 is hard-coded in `fig2_plot.py` from the part 2 notebook. Each script writes its PNG into `blog/`.
