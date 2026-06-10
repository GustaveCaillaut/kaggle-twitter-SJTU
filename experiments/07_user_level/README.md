# 07. The turning point: modelling at the user level

_June 10, 2026. Public: 0.847 → **0.858** (Laurent's pipeline, calibrated) → **0.860** (best classical user-level model)._

## The problem

Up to here every model treated each tweet as an independent row, and validation used a random split. But many tweets come from the same account, and the profile fields (creation date, profile colours, bio, source client) are nearly identical across an account's tweets. With a random split, a model sees other tweets of the same account in training and recognises the account instead of learning the role. Local validation was therefore far too optimistic (about 0.90 locally against 0.81 on Kaggle for the first model), and every tweet-level model and blend plateaued around 0.84–0.847.

## The fix

Laurent Zhu's pipeline treats the **user** as the statistical unit:

1. Rebuild a `user_key` by hashing `user.created_at` and the four profile colours.
2. Validate with `GroupKFold(user_key)`, so no account is split between train and validation. Grouped CV now matches the leaderboard.
3. Add per-user aggregate features (`--user-agg`).
4. Weight each tweet by `1 / u_ntweets`, so heavy posters don't dominate training (`--user-weight`).
5. Smooth the predicted probabilities across each user's tweets.
6. Calibrate the decision threshold on the out-of-fold predictions (`--calibrate`).

| Step | Public |
|---|---:|
| Best tweet-level blend | 0.847 |
| User-level (grouping + aggregates + weights) | 0.855 |
| + per-user smoothing | 0.857 |
| + threshold calibration | 0.858 |

## Contents

- [`PIPELINE.md`](PIPELINE.md): detailed description of Laurent's pipeline, stages P0 → P6 (features, gradient boosting, text, fusion, user consistency, implicit network, ensembling).
- [`laurent_user_pipeline_csv_v1/`](laurent_user_pipeline_csv_v1/): the pipeline code, adapted to read our CSV files ([`README_RUN.md`](laurent_user_pipeline_csv_v1/README_RUN.md)).
- `campaign_user_level_v1.py`, `run_campaign_user_level_v1.sh`: our campaign built on Laurent's features (C01–C15): LightGBM and CatBoost variants, MLP, stacked TF-IDF text probability, SVD early fusion, network features, all with grouped validation, per-user smoothing and OOF-calibrated thresholds. Best runs: `C09_lgbm_svd200` (0.860 public), `C12_catboost_stack_text` (0.857 public, best OOF), `C15_mlp_svd100` (weak alone but useful in blends).
- `submit_campaign_top15.ps1`: submission of the best campaign runs.

Run the campaign from this folder (it imports `laurent_user_pipeline_csv_v1/kaggle_src`):

```bash
python campaign_user_level_v1.py --data-dir ../../data --out-dir campaign_user_level_v1
```
