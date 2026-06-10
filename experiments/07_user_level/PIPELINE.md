# User-level pipeline (P0 → P6)

_Pipeline designed by Laurent Zhu; this is the version that turned the project around (see [`docs/final_phase_report.md`](../../docs/final_phase_report.md))._

Follow-up to Model 1 (an earlier write-up, not included in this repository). This document describes the pipeline **in its
current state** in detail, including everything added after the first model:
per-user aggregated features, URL-domain and role features, early fusion
(SVD or CamemBERT), an embedding cache, Apple Silicon (MPS) support and
hyperparameter search.

The code lives in [`laurent_user_pipeline_csv_v1/`](laurent_user_pipeline_csv_v1/)
next to this README (`main.py`, `kaggle_src/`, `scripts/`).

> Current score: **~0.856** (grouped CV ≈ Kaggle). Central diagnosis confirmed:
> **the metadata carries most of the signal; the text is saturated** (TF-IDF
> and CamemBERT give the same score → we are at the ceiling on the text side).

---

## What changed since Model 1

| Addition | Flag | Measured effect |
|---|---|---|
| Per-user feature aggregation | `--user-agg` | **+0.5 pt** (proxy) — best lever |
| Rich aggregates (max/min/"any") | `--user-agg` (included) | +0.2 pt |
| Tweet weighting (1/ntweets) | `--user-weight` | +0.15 pt |
| Decision threshold calibrated on OOF | `--calibrate` | +0.1 pt |
| Per-user smoothing | `--up-to P4` | +0.15 pt |
| URL-domain + role (desc) features | (automatic) | ~0 (redundant with automation) |
| Early fusion (dense embedding instead of a probability) | `--fusion early` | = stacking (text saturated) |
| Frozen CamemBERT embeddings (MPS) | `--text-embed camembert` | = TF-IDF (text saturated) |
| Embedding cache | (automatic) | Halves CamemBERT time |
| Hyperparameter search | `--tune` | +0.1 to 0.3 pt |

---

## Overview

```
tweets ─► [P0] features (meta + URL/desc + user aggregates) + user_key + GroupKFold
                │
                ├─► [P1] gradient boosting (optionally --tune) ────────► oof_tab ┐
                ├─► [P2] text: TF-IDF/LogReg  or  fine-tuned CamemBERT ► oof_txt ┤
                └─► [P3] fusion:                                                 ┤
                        • stack  : oof_txt (1 column) + meta -> boosting         │
                        • early  : dense embedding (SVD/CamemBERT) + meta        │
                                                                  ──► oof_stack  ┤
                                                                                 ▼
                                          [P6] mean(tab, txt, stack) = final
                                                                                 ▼
                                          [P4] mean of probas per user_key
                                                                                 ▼
                                                     threshold 0.5 → label
```

---

## P0 — Features, user reconstruction, validation

### Parsing and base features
`load_features` streams the `.jsonl` and produces ~63 features per tweet:
profile (`listed_count`, `statuses_count`, `account_age_days`, `default_profile`,
`has_url`…), behaviour (`is_reply`, `is_quote`, entity/engagement counters),
text shape, time (`tweet_hour`, `tweet_dow`) and source
(`src_is_automation`, one-hot of the 12 main clients). Details unchanged: see
the Model 1 write-up.

### New features: URL domains and role (description)
Derived from a log-odds analysis on the train set:

- **Link shorteners**: `n_shortener`, `has_shortener`, `n_distinct_domains`.
  Influencers make heavy use of bit.ly / ow.ly / buff.ly / dlvr.it / cutt.ly
  (the signature of scheduling tools). Observers share alternative media
  and youtu.be.
- **Role keywords in the description**: `desc_official`, `desc_political`
  (député, ministre, maire, président…), `desc_media` (actualité, magazine,
  presse…), `desc_individual` (artiste, coach, consultant, avocat, docteur…).

Honest note: in practice these features add ~0, because the "shortener" signal
overlaps with `src_is_automation` and the keywords are already in the
TF-IDF. Kept because they are harmless.

### User reconstruction
Key `user_key` = MD5 hash of the account's `created_at` + 4 profile colours
(~30,700 groups, 0 label collisions). Used for GroupKFold and aggregation.

### Per-user aggregated features (`--user-agg`) — main lever
The label is **per user** and each user has ~4 tweets. `add_user_aggregates`
computes, for each user, over all of their tweets:

- the **mean** and **standard deviation** of about twenty strong features
  (`log_listed`, `log_statuses`, `listed_per_1k_statuses`, `is_reply`,
  `src_is_automation`, `statuses_per_day`, `has_shortener`…),
- counters: `u_ntweets`, `u_nsrc` (number of distinct clients),
  `u_frac_reply`, `u_frac_auto`.

- **min/max** of the strong features (`log_listed`, `listed_per_1k_statuses`…)
  and **"has it ever…"** indicators: `u_any_auto`, `u_any_shortener`. A single
  scheduled tweet is enough to give away a broadcaster, which the mean dilutes.

These columns (broadcast onto every tweet) give the model a **stable
user-level** signal instead of judging each tweet in isolation → +0.5 pt
(means/standard deviations) then +0.2 pt (max/min/any).

**Why there is no leakage**: under GroupKFold, a user's tweets never straddle
the split. A user's aggregate therefore only mixes tweets from one side; it can
be computed once on the whole DataFrame without contaminating validation.

### Protocol
GroupKFold grouped by `user_key`, always. Each stage reports its out-of-fold
accuracy (an honest estimator of the Kaggle score). With `--user-agg`, we go
from about 63 to ~110 tabular features.

---

## P1 — Gradient boosting (+ hyperparameter search)

### The model
`TabularModel`: LightGBM if available (otherwise HistGradientBoosting, otherwise
a numpy logistic regression). Trained on `Xmeta` (meta + URL/desc + aggregates).
All LightGBM parameters are exposed: `n_estimators`, `learning_rate`, `num_leaves`,
`min_child_samples`, `subsample`, `colsample_bytree`, `reg_lambda`.

### `--tune`: random hyperparameter search
`_tune_tabular` samples `--tune-iters` parameter sets (the current default is
included as a candidate), evaluates **each one with full GroupKFold**, and keeps
the best. The winning params are then reused for the tabular model, the
stacker/fusion and the final model. Cost: `tune_iters × n_folds` LightGBM
fits (fast). Expected gain: +0.1 to 0.3 pt.

### What P1 relies on
Hierarchy (proxy coefficients): `listed_per_1k_statuses` and `log_listed` dominate
(notoriety per unit of activity = proxy for the followers/following ratio that
defines the label), followed by activity volume, profile care, automation client.
Conversational style (mentions, replies, old account) leans Observer.

---

## P2 — Text

### TF-IDF (default)
`TextModel`: `FeatureUnion` of TF-IDF char_wb(3-5) + word(1-2), `sublinear_tf`,
followed by a balanced logistic regression. See the Model 1 write-up for the mechanics
(sparse vector → dot product → sigmoid). Accuracy on its own ≈ 0.66.

### Fine-tuned CamemBERT (`--use-camembert`)
Option: fine-tune CamemBERT (French RoBERTa) end-to-end as a text classifier,
and keep the better of the two. The device is chosen automatically
(`mps` on Apple Silicon, otherwise `cuda`/`cpu`). Heavy (retrains 110M parameters
× n_folds) → reserve for tests, with `--folds 3`.

**Key finding**: TF-IDF and CamemBERT give the **same** final score → the text
is saturated. No point investing more in it.

---

## P3 — Text + metadata fusion

Two modes, selected with `--fusion`.

### `--fusion stack` (Model 1)
The *out-of-fold* text probability `oof_txt` is added as **a single column** to
`Xmeta`, then a gradient boosting model is retrained. Using OOF prevents the
stacker from placing inflated trust in the text column.

### `--fusion early` (Model 2)
The probability (1 number) is replaced by a **dense vector** of the text,
concatenated with the meta features in a single model. The embedding is produced
by `TextEmbedder`:

- `--text-embed svd`: TF-IDF → **TruncatedSVD** (`--emb-dim`, default 200). This
  is latent semantic analysis: the ~400,000 TF-IDF dimensions are projected
  onto the `k` highest-variance axes (topics) → `k` dense numbers per tweet,
  which group co-occurring words and capture a form of synonymy.
- `--text-embed camembert`: **frozen CamemBERT embeddings** (mean-pooling of the
  hidden states, 768 dims). No fine-tuning: a single forward pass. MPS device
  selected automatically on Apple Silicon Macs. DistilCamemBERT is available via
  `--camembert-model cmarkea/distilcamembert-base` (~2× faster).

**No leakage**: SVD and CamemBERT are unsupervised / frozen (they never use the
label). SVD is refitted per fold; CamemBERT, being a frozen function, is computed
once on the whole corpus and then reused.

**Finding**: early fusion (SVD or CamemBERT) = stacking, to within a point. When
the model is given the full text detail rather than a summary, the score does not
move → the text has nothing more to offer once the metadata is known.

### Embedding cache
`_cached_camembert` computes the embeddings **only once** per run, keeps them
in RAM and on disk (`models/emb_train.npy`, key = model + corpus hash),
and reuses them for CV, the final model and reruns. Roughly halves CamemBERT
time (otherwise they are computed during CV and then recomputed for the final model).

---

## P4 — Per-user consistency

`_per_user_smooth` replaces each tweet's probability with the **mean of the
probabilities of all tweets from the same user**, then thresholds. This exploits
the fact that a user has a single label. Legitimate (a user is entirely within one
fold). Applied last, on top of the final predictor. +0.15 pt, almost free.

---

## P5 — Implicit network

Extension of the feature set: once the target is ≥ P5, the `q_*` columns (profile
of the **quoted** user: followers/friends/verified/listed) are added to
`Xmeta`. Weak signal (most tweets quote no one → columns at 0).

---

## P6 — Ensembling

Mean of the available out-of-fold probabilities (`tab`, `txt`, `stack`). Kept
only if it does not degrade the score. Simple soft voting, marginal gain since one
model (P1/P3) already dominates. With `--up-to P6`, the final chain is:
**mean(P1,P2,P3) → per-user smoothing (P4) → threshold 0.5**, with network
features enabled.

---

## Final polish: weighting and calibration

Two cross-cutting settings, validated empirically, that squeeze out the last
tenths of a point.

### Tweet weighting (`--user-weight`)
Each user contributes ~4 near-identical rows. Left as is, users who tweet a lot
**weigh more** in training, whereas evaluation counts each user once. Each tweet
is therefore weighted by **1/u_ntweets**: every user contributes the same total
weight. The weight is propagated to all tabular models (P1, stacker/fusion, final
models) via `sample_weight`. Gain ≈ +0.15 pt.

### Calibrated decision threshold (`--calibrate`)
By default the threshold is 0.5. Since there are slightly more Observers than
Influencers, the optimal threshold is slightly **below 0.5**. It is chosen by
maximizing accuracy **on the out-of-fold predictions** (hence no leakage: the
threshold is not tuned on data seen during training), stored in the bundle, and
`predict` applies it automatically. Gain ≈ +0.1 pt.

---

## Saving and reuse

`train` writes to `--model-dir`:

- `tabular.pkl`, `text.pkl`;
- `stacker.pkl` (stack mode) **or** `fusion.pkl` + `embedder.pkl` (early mode);
- `emb_train.npy` (CamemBERT embedding cache);
- `bundle.json`: the full config (stage, final predictor, `use_peruser`,
  `use_net`, `fusion`, `emb_dim`, `user_agg`, columns, source vocabulary).

For CamemBERT, `embedder.pkl` stores **only** the model name (not the 445 MB);
it is reloaded from the HuggingFace cache at `predict` time.

`predict` reloads the bundle, rebuilds exactly the same features (including
user aggregates and URL/desc), predicts, applies the ensemble and the smoothing,
and writes `submission.csv` in `ID,Prediction` format. No retraining.

**CV vs final model**: CV trains K models on ~80% of the data to *measure*
performance honestly; the final model is trained once on **100%** of the
train set, and it is the one that produces the submission.

---

## Options summary (`train` command)

| Option | Role |
|---|---|
| `--up-to P0..P6` | highest stage executed |
| `--user-agg` | per-user aggregated features (recommended) |
| `--user-weight` | weights tweets by 1/ntweets |
| `--calibrate` | decision threshold calibrated on OOF |
| `--tune` / `--tune-iters N` | LightGBM hyperparameter search |
| `--fusion stack\|early` | fusion type in P3 |
| `--text-embed svd\|camembert` | embedder for early fusion |
| `--emb-dim N` | SVD embedding size |
| `--use-camembert` | standalone fine-tuned CamemBERT in P2 |
| `--camembert-model NAME` | HF model (e.g. distilcamembert-base) |
| `--folds N`, `--seed N`, `--limit N` | validation / debugging |

### Current recommended command

Run from `laurent_user_pipeline_csv_v1/`:

```bash
python main.py train --up-to P4 --user-agg --user-weight --calibrate \
  --tune --tune-iters 20 --model-dir models_best
python main.py predict --model-dir models_best --out submission.csv
```

(Text is saturated → we stay with TF-IDF stacking, faster than CamemBERT for the
same result. Do not pass `--limit` to `predict`: the user aggregates need the
whole test set.)

---

## Where we stand

| Step | Score |
|---|---|
| Metadata ceiling (text alone, P1/P3) | 0.854 |
| + user aggregation + smoothing | 0.856 |
| + rich aggregates + weighting + calibration (+ tune) | **> 0.856** |

We are **at the ceiling** set by the proxies for the followers/following ratio
(not provided). This ceiling was confirmed from **four** independent angles:

1. the text is saturated on average (TF-IDF = CamemBERT, same score);
2. a cascade / re-partitioning by predicted group adds nothing (no new information);
3. in the ambiguous zone, the optimal text weight is **0** (text is at chance level there);
4. error analysis shows that the mistakes are **genuine metadata
   ambiguities** (false positives = influencer-looking observers, and vice versa),
   of which ~1/3 are confidently wrong and therefore irreducible (noise / labels).

The remaining levers amount to fractions of a point: weighting, calibration,
rich aggregates, tuning — all included above. Beyond that, external information
absent from the dataset would be needed. The project has therefore reached its
goal: **explore the methods and establish their effectiveness**, with a rigorous
demonstration that the signal lives in the metadata and the per-user structure,
the text being only a saturated complement.
