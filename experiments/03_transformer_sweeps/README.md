# 03. Transformer sweeps on the GPU cluster

_May 16–18, 2026. Public: 0.80 → **0.837**._

The notebook model was turned into scripts and swept on the school's GPU cluster.

| Series | Script | What varied | Best public |
|---|---|---|---:|
| A–E | `run_all_transformer_experiments.py` | Single-sequence input; backbone (Twitter-XLM-R, XLM-R, CamemBERT, DistilBERT), pooling, length, learning rate, dropout, which text fields to concatenate | 0.804 |
| N, T, H, P | `run_notebook_style_transformer_sweep.py` | Back to the notebook design: `text_pair` input, CLS pooling, class weights, separate encoder/head learning rates, encoder frozen for the first epoch | 0.836 (T1) |
| X | `run_variants.py` (imports the sweep script above) | Priority variants around T1/T4: length, seed, dropout, freezing | 0.837 (X13) |
| Ensemble | `make_ensemble.py` | Probability averaging of the best X runs | 0.837 |

`results/` holds the run summaries (`global_results.csv`) and per-epoch logs (`epoch_results.csv`) for each series.

Takeaway: freezing the encoder for one epoch and giving it a much smaller learning rate than the new head (5e-6 vs 5e-4) mattered more than the choice of backbone.
