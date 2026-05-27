# 06. Tabular models, TF-IDF and stacking

_May 20–27, 2026. Public: 0.841 (CatBoost) → 0.844 (CatBoost + deep blend) → **0.847** (best tweet-level blend)._

| Script | Content |
|---|---|
| `tabular_experiment_base.py`, `run_tabular_metadata_experiments.py` | Metadata-only LogReg / CatBoost / LightGBM on V2/V3 feature sets ("safe" vs "aggressive" features) |
| `run_tfidf_experiments.py` | Word + char TF-IDF on text, bio, location, source and URL domains |
| `make_stacking_submissions.py` | Stacking LogReg on out-of-fold tabular predictions, optionally blended with deep models |
| `make_fusions_from_lists.py` | Hand-written weighted blends of tabular and deep probabilities (e.g. `E_cbsafe40_deep35_camnew25`) |

`results/` holds the run summaries for each family.

Takeaways:
- Metadata-only CatBoost (0.841) is as good as the best Transformer.
- Rich TF-IDF models overfit: high local scores, 0.74 public.
- Simple blends of CatBoost and deep models beat stacking. The best tweet-level blend plateaued at 0.847.
