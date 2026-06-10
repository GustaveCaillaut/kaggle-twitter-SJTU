# Laurent's user-level pipeline (CSV version)

This version no longer reads the raw JSONL files. It starts from the preprocessed CSV files:

```text
data/X_train.csv
data/y_train.csv
data/X_kaggle.csv
```

It keeps the ideas of Laurent's original code:

- rebuild a `user_key` by hashing `user.created_at` and the profile colours;
- `GroupKFold` on `user_key`;
- per-user aggregates with `--user-agg`;
- `1/u_ntweets` sample weights with `--user-weight`;
- decision threshold calibration with `--calibrate`;
- export of probabilities so they can be blended with our other models.

## Recommended run

From this folder:

```bash
bash scripts/train_best_csv.sh data models_best_csv
```

This runs:

```bash
python main.py train \
  --data-dir data \
  --train-file data/X_train.csv \
  --label-file data/y_train.csv \
  --up-to P4 \
  --user-agg \
  --user-weight \
  --calibrate \
  --tune \
  --tune-iters 20 \
  --model-dir models_best_csv

python main.py predict \
  --data-dir data \
  --test-file data/X_kaggle.csv \
  --model-dir models_best_csv \
  --out models_best_csv/submission.csv \
  --proba-out models_best_csv/probabilities.csv
```

## Faster run without hyperparameter tuning

```bash
bash scripts/train_best_no_tune_csv.sh data models_best_csv_no_tune
```

## Main outputs

```text
models_best_csv/submission.csv
models_best_csv/probabilities.csv
models_best_csv/test_probabilities.csv
models_best_csv/oof_predictions.csv
models_best_csv/oof_user_predictions.csv
models_best_csv/cv_results.json
```

The column to use for blends is:

```text
proba_final_deploy
```

It is the final probability after per-user smoothing when `P4` is enabled.

## Columns needed for user grouping

The code mainly looks for:

```text
user.created_at
user.profile_link_color
user.profile_sidebar_fill_color
user.profile_text_color
user.profile_background_color
```

If they are missing, `user_key` becomes almost unique per row and a warning is printed. In that case the user aggregates and the smoothing cannot reproduce the user-level gain.

## Text

The code rebuilds `full_text` from the available flat columns, in this order:

```text
extended_tweet.full_text
extended_tweet_full_text
full_text
expanded_text
text
tweet_text
```

It then builds:

```text
text_plus_desc = full_text + " ▁ " + user.description
```

## Note

The CSV loader handles the usual column names (`user.xxx`, variants without dots, etc.), but the score can differ slightly from the JSONL pipeline if some nested fields were lost during CSV preprocessing, especially `entities.urls`, `extended_entities` and `quoted_status.*`.
