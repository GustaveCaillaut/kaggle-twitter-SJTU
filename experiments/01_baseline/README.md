# 01. Baseline

_May 14–16, 2026. Public: 0.534 (dummy) → **0.662** (TF-IDF + logistic regression)._

- `baseline.ipynb`: loads `train.jsonl` / `kaggle_test.jsonl`, flattens the nested tweet JSON with `pandas.json_normalize`, writes `data/X_train.csv`, `data/y_train.csv`, `data/X_kaggle.csv` (the CSV format used by every later experiment), then trains a TF-IDF (20,000 word + 50,000 `char_wb` features) logistic regression on the tweet text.
- `utilsProjet.py`: `log_experiment()`, a small helper that appends each experiment (description, CV accuracy, Kaggle score, model path) to `model_results.csv`.
- `model_results.csv`: the experiment log of the first days.

Takeaway: text alone gets about 0.66. The tweet text is a weak signal for this task.
