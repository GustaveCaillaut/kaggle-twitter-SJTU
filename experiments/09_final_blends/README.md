# Final blends and submissions

_June 10–12, 2026. Public score: 0.858 → **0.866**; private: **0.862** (1st place)._

Once the user-level models existed (see [`07_user_level`](../07_user_level) and [`08_user_level_transformers`](../08_user_level_transformers)), the last days were spent blending them. Each script below reads the `probabilities.csv` files of the source runs, builds a set of weighted blends, calibrates the decision threshold on out-of-fold (OOF) predictions when they are available, and writes one folder per candidate plus a `submission_plan.csv`. The PowerShell scripts submit the planned files with the Kaggle CLI.

The scripts look for the run outputs (`probabilities.csv`, `oof_predictions.csv`) in the project tree. Those outputs are not stored in this repository, so the scripts are kept as a record of what was submitted rather than as something you can rerun as is. To rebuild the final submission from scratch, use [`final_pipeline/`](../../final_pipeline).

| Wave | Script | What it explored | Best public |
|---|---|---|---:|
| Laurent blends | `make_laurent_blends_v1.py` | Laurent's calibrated model blended with the older tweet-level models | 0.859 |
| Evening wave (15) | `make_final_evening15_blends.py` | Single user-level models, then first CAMU + C12 + C15 blends | 0.865 (`14_CAMU70_C12_20_C15_10`) |
| Day wave (15) | `make_final_day15_blends.py` | C09 instead of C12, weight variations, first small TX11 weight | 0.866 (`12_CAMU65_C12_20_C15_10_TX11_05`) |
| Extra wave (7) | `make_final_extra7_blends.py` | Adaptive variations around the first 0.866 (numbers 16–22) | 0.866 (two more blends) |
| Final submission | `make_ultimate_submit.py` | Average of the three public 0.866 blends (`AVG_TOP3_866`) | 0.866 public, 0.862 private |

Final weights of `AVG_TOP3_866`: CAMU 61.67%, C12 20%, C15 10%, TX11 6.67%, TX26 1.67%. The full story, with every score, is in [`docs/final_phase_report.md`](../../docs/final_phase_report.md).

## Usage (as during the competition, from the project root)

Generate a wave:

```bash
python experiments/09_final_blends/make_final_evening15_blends.py --clean
```

This creates:

```text
final_evening15/
├── inputs/
├── runs/
│   ├── 01_ind_CAMU/
│   ├── 02_ind_C12/
│   └── ...
└── submission_plan.csv
```

Each run folder contains `probabilities.csv`, `submission.csv` and `blend_config.json`.

Dry run, then submit:

```powershell
powershell -ExecutionPolicy Bypass -File .\experiments\09_final_blends\submit_final_evening15.ps1 -DryRun
powershell -ExecutionPolicy Bypass -File .\experiments\09_final_blends\submit_final_evening15.ps1
```

The day wave works the same way (`make_final_day15_blends.py`, `submit_final_day15.ps1`). The extra wave was submitted a few at a time with `submit_by_numbers.ps1`, which accepts lists and ranges:

```powershell
powershell -ExecutionPolicy Bypass -File .\experiments\09_final_blends\submit_by_numbers.ps1 -PlanPath final_extra7/submission_plan.csv -Numbers "16,17,18" -DryRun
powershell -ExecutionPolicy Bypass -File .\experiments\09_final_blends\submit_by_numbers.ps1 -PlanPath final_extra7/submission_plan.csv -Numbers "20-22"
```
