# Reproducing the final submission

This folder rebuilds the last Kaggle submission of the competition **Influencer or Observer? Predicting Social Roles 2026**. It is a cleaned-up version of the code delivered with the project.

The final submission is a calibrated blend of five separately trained models:

| Key | Run | Role in the final blend | Weight |
|---|---|---|---:|
| `camu` | `CAM_USER_Y11BAL_l256` | Main user-level CamemBERT Transformer | 0.6167 |
| `c12` | `C12_catboost_stack_text` | User-level CatBoost + classical text model | 0.2000 |
| `c15` | `C15_mlp_svd100` | User-level MLP + text SVD, for diversity | 0.1000 |
| `tx11` | `TXLMR_USER_Y11BAL_l256` | Complementary Twitter-XLM-R | 0.0667 |
| `tx26` | `TXLMR_USER_Y26_l256` | Complementary Twitter-XLM-R, very small weight | 0.0167 |

These weights are the average of the three blends that scored `0.866` on the public leaderboard:

```text
12 : CAMU65 C12_20 C15_10 TX11_05
16 : CAMU60 C12_20 C15_10 TX11_10
20 : CAMU60 C12_20 C15_10 TX11_05 TX26_05
```

It scored `0.866` public and `0.862` on the private half of the test set, 1st place.

The training code itself is the competition code and stays with its experiment phase. This folder only orchestrates it:

- classical models (`c12`, `c15`): [`experiments/07_user_level/campaign_user_level_v1.py`](../experiments/07_user_level/campaign_user_level_v1.py), on top of [Laurent's user-level features](../experiments/07_user_level/laurent_user_pipeline_csv_v1/);
- Transformers (`camu`, `tx11`, `tx26`): [`experiments/08_user_level_transformers/run_user_transformer_campaign_v1.py`](../experiments/08_user_level_transformers/run_user_transformer_campaign_v1.py).

All commands below are run from this `final_pipeline/` folder.

## 1. Prepare the data

Download the competition data from Kaggle and put it in a `data/` folder:

```text
data/
├── train.jsonl
└── kaggle_test.jsonl
```

Convert the nested JSONL files into flat CSV files (same logic as the baseline notebook: `pandas.json_normalize`, label moved to `y_train`, `full_text` rebuilt from `extended_tweet.full_text` when it exists):

```bash
python prepare_data_from_json.py --data-dir data --overwrite
```

This writes `X_train.csv`, `y_train.csv`, `X_kaggle.csv` (and small `*_sample.csv` files) next to the JSONL files.

The key construction is the `user_key`, built from these profile fields:

```text
user.created_at
user.profile_link_color
user.profile_sidebar_fill_color
user.profile_text_color
user.profile_background_color
```

It is used for grouped validation by user, per-user aggregates, `1 / n_tweets_of_user` sample weights, final per-user smoothing and threshold calibration on out-of-fold predictions.

## 2. Install

```bash
pip install -r requirements.txt
```

The Transformers also need the Hugging Face models `camembert-base` and `cardiffnlp/twitter-xlm-roberta-base` (downloaded on first use, or from a local cache with `--offline`).

## 3. Quick check without training

```bash
python run_pipeline.py --mode smoke
```

This creates fake probabilities for the five models and checks that the final blend writes `outputs_final/smoke/final_blend/runs/AVG_TOP3_866/submission.csv`. It does not test predictive quality, only that the orchestration, paths, imports and blend work.

```bash
python run_pipeline.py --mode list-models
python run_pipeline.py --mode train-all --dry-run   # print the training commands
```

## 4. Train

Training the three Transformers takes many GPU hours (5 folds, several epochs per fold). Train one model:

```bash
python run_pipeline.py --mode train --models camu --data-dir data --out-dir outputs_final
python run_pipeline.py --mode train --models c12  --data-dir data --out-dir outputs_final
```

or all five, in the order `camu, c12, c15, tx11, tx26`:

```bash
python run_pipeline.py --mode train-all --data-dir data --out-dir outputs_final
```

Light debug run for a Transformer (`--limit` does not apply to `c12`/`c15`):

```bash
python run_pipeline.py --mode train --models camu --data-dir data --out-dir debug_outputs --folds 3 --epochs 1 --limit 5000
```

Each model writes at least `probabilities.csv`, `submission.csv` and `oof_predictions.csv` to `outputs_final/transformers/runs/<RUN_ID>/` or `outputs_final/classical/runs/<RUN_ID>/`.

## 5. Blend

Once the five probability files exist:

```bash
python run_pipeline.py --mode blend --out-dir outputs_final
```

The final submission is `outputs_final/final_blend/runs/AVG_TOP3_866/submission.csv` (with `probabilities.csv` and `blend_config.json` next to it).

Everything at once:

```bash
python run_pipeline.py --mode full --data-dir data --out-dir outputs_final --folds 5 --seed 42
```

## Options

| Option | Effect |
|---|---|
| `--force` | Retrain even if a run is already marked `DONE` |
| `--offline` | Load Hugging Face models from the local cache only |
| `--dry-run` | Print the commands without running them |
| `--folds N` | Number of grouped CV folds |
| `--epochs N`, `--batch-size N`, `--grad-accum-steps N` | Transformer overrides |
| `--save-models` | Keep the Transformer fold checkpoints |

## Code layout

```text
run_pipeline.py            single entry point
prepare_data_from_json.py  JSONL → CSV conversion
models/model_*.py          one thin wrapper per model
src/model_registry.py      run names and final weights
src/common_runner.py       builds and runs the training commands
src/blend_final.py         AVG_TOP3_866 blend with OOF threshold calibration
src/smoke_test.py          quick test without real data
```

## Reproducibility notes

- Transformers are not bit-for-bit deterministic despite the seed: GPU, CUDA/PyTorch versions and operation order can change results slightly, so the Kaggle score may differ by a few thousandths.
- The final blend calibrates its threshold on the available OOF predictions. If they are missing, it falls back to the weighted mean of the source thresholds.
- Keep the `outputs_final/...` layout so that `--mode blend` finds the five models.
