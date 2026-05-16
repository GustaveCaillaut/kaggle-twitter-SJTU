# 02. First Transformer + metadata model

_May 16, 2026. Public: **0.810**._

`transformer_metadata_notebook.ipynb` fine-tunes `cardiffnlp/twitter-xlm-roberta-base` on the tweet text (`full_text`, paired with the user bio and the quoted tweet) and fuses it with an MLP over 46 hand-made metadata features (follower/friend counts, account age, profile flags, ...). `training_history.csv` holds the per-epoch losses and accuracies. The notebook logs its run with `log_experiment()` from [`../01_baseline/utilsProjet.py`](../01_baseline/utilsProjet.py).

A first warning sign: the random validation split gave about **0.90** accuracy, but Kaggle gave 0.81. That gap only got explained much later (see [`07_user_level`](../07_user_level)): many tweets come from the same account, so a random split leaks users between train and validation.
