# 05. Y series: richer metadata fusion, CamemBERT, long sweeps

_May 18–27, 2026. Public: **0.839** (Y26) single model, **0.842** deep ensemble._

`run_base_2.py` is the evolved training core (from `../03_transformer_sweeps/run_notebook_style_transformer_sweep.py`): V2 metadata (207 features), deeper fusion heads, grouped shuffle split, full-train mode. The other scripts import it and define experiment lists:

| Script | Content |
|---|---|
| `run_y_experiments.py` | Y1–Y34: metadata sets, fusion/head depth, pooling, text variants |
| `run_y_metadata_only.py` | Metadata-only logistic regression reference |
| `run_y_fusion_experiments.py` | More flexible fusion heads (gated, deeper MLPs) |
| `run_y26_seed_y32_regul_experiments.py` | Seeds of the best run (Y26) and regularisation variants |
| `run_camembert_y26_experiments.py` | The Y26/Y11 setups with CamemBERT-base |
| `make_fusion_submissions.py` | Weighted averages of Y runs (`E_y26_y11_y17_equal` = 0.842) |
| `run_camembert_large_experiments.py`, `run_camembert_large_tuned_experiments.py` | CamemBERT-large (May 27) |
| `run_staged_transformer_full_sweep.py`, `launch_long_sweeps.sh` | Long staged sweeps over backbone × length × freezing × learning rates |

`results/` holds run summaries and per-epoch logs, plus `camembert_validation_reports/`.

Takeaway: many configurations land between 0.835 and 0.839. Bigger models (CamemBERT-large) did not move the plateau. Tweet-level deep models had hit a ceiling.
