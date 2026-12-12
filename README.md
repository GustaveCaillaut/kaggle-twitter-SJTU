# Influencer or Observer? Predicting the social role of Twitter accounts

Deep learning course project (SPEIT, 2026) for the Kaggle competition **Influencer or Observer? Predicting Social Roles 2026**: given a tweet and its author's metadata, predict whether the account is an *influencer* or an *observer*. The metric is accuracy.

**Final result: 0.866 public, 0.862 private, 1st place** (baseline: 0.662).

Team: Laurent Zhu, Gustave Caillaut, Alexandre Le Droucpeet.

Slides: [English](presentation/presentation_en.pdf) · [French](presentation/presentation_fr.pdf)

## The short story

1. **Wide exploration at the tweet level.** TF-IDF baselines, then Transformers (Twitter-XLM-R, CamemBERT, CamemBERT-large) fused with metadata, CatBoost/LightGBM on metadata, stacking and blends: about 200 runs and submissions. Everything plateaued around **0.847**.
2. **The diagnosis.** The metadata carry most of the signal, and many tweets come from the same account. A random validation split lets a model recognise accounts it has already seen, so local scores were far too optimistic (0.90 locally against 0.81 on Kaggle for the first model).
3. **The turning point: the user as the statistical unit.** Rebuild a user key from profile fields, validate with `GroupKFold` by user, add per-user aggregates, weight each tweet by `1/n_tweets`, smooth predictions per user and calibrate the threshold on out-of-fold predictions: **0.847 → 0.858**, then 0.860 with tuned classical models.
4. **Transformers retrained in that protocol.** CamemBERT user-level (CAMU) becomes the best single model at **0.861**.
5. **Blends of complementary families.** CAMU + CatBoost + MLP + a little Twitter-XLM-R. The final submission averages the three public-0.866 blends instead of chasing one peak. It held on the private leaderboard: **0.862, still 1st**.

The main lesson: the gain came less from a better algorithm than from choosing the right statistical unit, the user.

## Repository layout

| Path | Content |
|---|---|
| [`experiments/`](experiments) | The project in chronological order, one folder per idea (`01_baseline` → `09_final_blends`), each with a README giving dates, scores and takeaways |
| [`final_pipeline/`](final_pipeline) | Single entry point that rebuilds the final submission (data preparation, training of the five models, final blend, smoke test) |
| [`docs/`](docs) | Project brief and the detailed report of the final phase |
| [`presentation/`](presentation) | Final presentation, LaTeX sources in English and French, with the figure script |
| [`results/`](results) | Inventory of the exploration runs and history of the Kaggle submissions |

The git history follows the same chronology: each commit adds one phase of the project, with its date.

## Getting started

The competition data is not included. Download it from the Kaggle competition page into `final_pipeline/data/`, then:

```bash
pip install -r requirements.txt
cd final_pipeline
python prepare_data_from_json.py --data-dir data --overwrite
python run_pipeline.py --mode smoke                       # checks the pipeline without training
python run_pipeline.py --mode full --data-dir data --out-dir outputs_final
```

Full training needs a GPU and many hours. See [`final_pipeline/README.md`](final_pipeline/README.md).

## Stack

Python, PyTorch, Hugging Face Transformers, scikit-learn, LightGBM, CatBoost, pandas. Training ran on the school's GPU cluster.
