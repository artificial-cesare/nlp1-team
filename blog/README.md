# Blog figures

Code and data behind the blog figures. Run every script from the repo root with the project environment.

All plot scripts share one palette and font setup, repeated at the top of each file (`INK`, `INK2`, `BASE`, the accent colours and `plt.rcParams`). To restyle, change those lines in every script so the figures stay consistent.

| Figure | Plot (fast, tracked inputs only) | Data step (slow, needs untracked inputs) |
|---|---|---|
| Fig 2, variance by topic and author | `python blog/fig2_plot.py` reads `fig2_eta2.csv` | `python blog/fig2_eta.py` needs `data/name-that-llm/train.csv` and the embeddings in `cache/` |
| Fig 3, centring gains | `python blog/fig3_dumbbell.py` reads `shared/results/*__logreg.json` | none |
| Fig 4, texts per prompt | `python blog/fig4_plot.py` reads `fig4_texts_per_prompt.csv` | `python blog/fig4_sim.py` needs the same data and `cache/` embeddings |

The fastText row of fig 2 is hard-coded in `fig2_plot.py` from the part 2 notebook. Each script writes its PNG into `blog/`.
