# Experiments

The folders follow the order in which the ideas came. Each has its own README with dates, scores and takeaways. Scores are public leaderboard accuracies.

| Phase | Dates (2026) | Idea | Best public |
|---|---|---|---:|
| [01_baseline](01_baseline) | May 14–16 | TF-IDF + logistic regression | 0.662 |
| [02_first_transformer](02_first_transformer) | May 16 | Twitter-XLM-R + metadata MLP | 0.810 |
| [03_transformer_sweeps](03_transformer_sweeps) | May 16–18 | Cluster sweeps: text pairing, freezing, separate learning rates | 0.837 |
| [04_eda_leakage](04_eda_leakage) | May | Feature analysis, quasi-identifiers, leakage checks | - |
| [05_y_series](05_y_series) | May 18–27 | Richer metadata fusion, CamemBERT(-large), deep ensembles | 0.842 |
| [06_tabular_tfidf_stacking](06_tabular_tfidf_stacking) | May 20–27 | CatBoost/LightGBM, TF-IDF, stacking, tabular + deep blends | 0.847 |
| [07_user_level](07_user_level) | June 10 | **The turning point**: user key, GroupKFold by user, per-user aggregates, weights, smoothing, calibrated threshold | 0.860 |
| [08_user_level_transformers](08_user_level_transformers) | June 11 | Transformers retrained in the user-level protocol | 0.861 |
| [09_final_blends](09_final_blends) | June 10–12 | Blends of user-level models, consensus final submission | **0.866** (private 0.862) |

The scripts are kept as they were run during the competition, with their original (mostly French) comments. They expect the competition CSV files in `data/` (see [`final_pipeline/prepare_data_from_json.py`](../final_pipeline/prepare_data_from_json.py)) and were run from the project root or from their own folder on a GPU cluster. Large outputs (probabilities, checkpoints, submissions) are not stored. To rebuild the final submission, use [`final_pipeline/`](../final_pipeline).
