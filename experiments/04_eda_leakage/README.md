# 04. Feature analysis and leakage checks

_May 2026, run alongside the sweeps._

- `analyze_features.py` → [`feature_eda_report.md`](feature_eda_report.md) and `feature_eda/`: profile of the 46 metadata features (label AUC, mutual information, train/test shift), cross-validated scores per feature family, and a train-vs-test discriminator.
- `analyze_features_big.py` → [`raw_column_eda_report.md`](raw_column_eda_report.md) and `raw_column_eda/`: profile of all ~194 raw JSON columns and ~455 engineered features, flags for leaking or dangerous columns, quasi-constant columns, categorical value distributions.
- `check_identifier_leakage.py` → `top_id_columns.txt`: checks whether identifier-like columns (names, URLs, IDs) are shared between train and test and how predictive a simple majority vote over them would be.

Takeaways:
- The metadata separate the classes far better than the text (for example, 56% of influencer tweets have a profile URL against 16% for observers).
- Several profile fields act as quasi-identifiers of the account. This is what later led to rebuilding a user key (see [`07_user_level`](../07_user_level)).
