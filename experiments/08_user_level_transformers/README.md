# User-level Transformer campaign (v1)

_June 2026. Public score of the best single model: **0.861** (CAMU)._

This campaign retrains CamemBERT-base and Twitter-XLM-R inside the user-level protocol of [`07_user_level`](../07_user_level):

- `GroupKFold` on `user_key`;
- metadata + per-user aggregates fused with the text encoder;
- `1/u_ntweets` sample weights;
- final per-user smoothing of the probabilities;
- decision threshold calibrated on the smoothed out-of-fold (OOF) predictions;
- outputs `oof_predictions.csv`, `probabilities.csv`, `submission.csv`.

| Run | Backbone | OOF smooth + cal. | Public |
|---|---|---:|---:|
| `CAM_USER_Y11BAL_l256` (CAMU) | CamemBERT-base | 0.85837 | 0.861 |
| `TXLMR_USER_Y11BAL_l256` (TX11) | Twitter-XLM-R | 0.85753 | 0.860 |
| `TXLMR_USER_Y26_l256` (TX26) | Twitter-XLM-R | 0.85699 | 0.858 |
| `CAM_USER_TWEETONLY_l256` | CamemBERT-base, tweet text only | 0.85364 | - |

## Required files

From the folder you run the script in:

```text
data/X_train.csv
data/y_train.csv
data/X_kaggle.csv
```

To rebuild `user_key`, the CSV files should contain:

```text
user.created_at
user.profile_link_color
user.profile_sidebar_fill_color
user.profile_text_color
user.profile_background_color
```

## Recommended run

```bash
bash run_user_transformers_v1.sh data user_transformer_campaign_v1
```

This only runs:

```text
CAM_USER_Y11BAL_l256
TXLMR_USER_Y26_l256
```

To run all 4 variants:

```bash
bash run_all_user_transformers_v1.sh data user_transformer_campaign_v1_all
```

Quick debug run:

```bash
python run_user_transformer_campaign_v1.py \
  --data-dir data \
  --out-dir debug_user_transformer \
  --folds 3 \
  --limit 5000 \
  --epochs 1 \
  --only-run CAM_USER_Y11BAL_l256
```

## Outputs

For each run:

```text
runs/<run_id>/
├── probabilities.csv
├── submission.csv
├── submission_05.csv
├── oof_predictions.csv
├── result.json
├── feature_info.json
└── DONE
```

The column to use for blending is:

```text
proba_final_deploy
```

## Saved models

By default the checkpoints are not kept, to avoid several GB of files. Add `--save-models` if you need them.
