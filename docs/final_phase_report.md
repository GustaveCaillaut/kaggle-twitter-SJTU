# Final phase report: user-level models, Transformers and final blends

_Date written: 2026-06-12_  
_Competition: `influencer-or-observer-predicting-social-roles-2026`_  
_Metric: accuracy_  
_Purpose of this document: complement the previous summary by covering the whole final phase, from the ideas inspired by Laurent up to the last public submission at `0.866`._

---

## 1. Starting point of this phase

Before this phase, we had already explored classical models and "row-by-row" or partly metadata-based Transformers extensively. The best public score was around `0.847`, with blends combining in particular:

- a solid, safe tabular model of the CatBoost/LightGBM kind;
- deep models such as `Y26`, `Y11`, `Y17`;
- CamemBERT / XLM-RoBERTa models, depending on the experiment;
- manual blends such as `E_cbsafe40_deep35_camnew25` or similar.

These models were already decent, but we were clearly stuck below a ceiling. The real breakthrough came from reframing the task: not only as a classification of isolated rows, but as a problem with a very strong user structure.

The intuition was that several tweets can belong to the same user, that some account fields identify a user or a group of users very strongly, and that predictions must therefore respect this structure. This is exactly what Laurent's ideas brought to light.

---

## 2. What Laurent's ideas contributed

Laurent's key contribution was not just "a TF-IDF model". What really changed our reasoning was the move to a **user-level** approach.

### 2.1 Building a user identifier

We used a `user_key` identifier built from profile fields, typically:

```python
user_key = md5(
    user.created_at,
    user.profile_link_color,
    user.profile_sidebar_fill_color,
    user.profile_text_color,
    user.profile_background_color
)
```

The idea is that these fields, combined, often make it possible to group rows that belong to the same user, or at least to a very similar account identity. This has two major consequences:

1. **Validation must avoid leakage between users.**  
   If tweets from the same user appear in both train and validation, the local score becomes overly optimistic.

2. **Final predictions should be smoothed at the user level.**  
   If the same user appears several times, it is more consistent to average or smooth the probabilities before thresholding.

---

### 2.2 Validation with `GroupKFold`

We therefore switched to validation of the form:

```python
GroupKFold(..., groups=user_key)
```

This point is fundamental. Previously, a random split could leave very similar rows from the same user in both train and validation. This inflated some models locally and made the local/public ranking unreliable.

With `GroupKFold`, we get closer to the real problem: predicting on users that the model must not have seen in the validation fold.

---

### 2.3 User aggregates

We then added per-user aggregates:

- number of tweets per user;
- mean, min, max and standard deviation of some numeric variables;
- aggregated information on posting behavior;
- aggregated text or structural statistics;
- possibly source, reply, quote, network-type variables, etc.

These aggregates serve two purposes:

1. give the model a more stable view of the account;
2. reduce the variance of tweet-by-tweet predictions.

---

### 2.4 Sample weight `1 / u_ntweets`

Since some users have many more tweets than others, a standard row-level loss gives disproportionate weight to the most frequent users.

We therefore used a weighting of the form:

```python
sample_weight = 1 / u_ntweets
```

The idea is that each user gets a more comparable overall weight during training, rather than every tweet getting the same weight regardless of its user.

This was particularly important to make the models more consistent with an evaluation where the user distribution may differ between train, public test and private test.

---

### 2.5 User-level smoothing

After training, probabilities are smoothed by `user_key`. Schematically:

```python
proba_final = weighted_mean(proba_row, mean_proba_user)
```

Smoothing reduces internal inconsistencies: if the same user receives several slightly different predictions across tweets, they are pulled toward a shared user probability.

This step had a very clear impact, especially on the user-level Transformers:

```text
CAM_USER_Y11BAL_l256
raw@0.5        ≈ 0.85394
smooth@0.5     ≈ 0.85803
smooth + cal   ≈ 0.85837
```

Smoothing was therefore not a detail but a central component.

---

### 2.6 Threshold calibration

Since the Kaggle metric is accuracy, we are not only looking for good probabilities: we are also looking for the right threshold.

We therefore calibrated the threshold on OOF predictions, usually after smoothing:

```python
threshold = argmax_t accuracy(y_oof, proba_oof > t)
```

The learned thresholds were not always close to `0.5`, especially for the XLM-R Transformers. This indicated that probabilities were calibrated differently from one model to another.

Observed examples:

```text
CAMU      threshold ≈ 0.507
TX11      threshold ≈ 0.600
TX26      threshold ≈ 0.475
```

So, in blends, we preferred to recalibrate the blend threshold on OOF whenever OOF predictions were available, rather than assuming a fixed `0.5` threshold.

---

## 3. First strong result: Laurent's pipeline

Laurent's original pipeline (`experiments/07_user_level/laurent_user_pipeline_csv_v1/`) combined:

- user-level tabular features;
- text TF-IDF;
- stacking;
- user smoothing;
- threshold calibration.

The first notable public score was around:

```text
Laurent calibrated : 0.858
Laurent threshold 0.5 : 0.855
```

This immediately showed two things:

1. the move to user-level brought a huge gain compared to our older models around `0.847`;
2. threshold calibration was genuinely useful, as it gave about `+0.003` public.

We then clarified that what we sometimes called "Laurent" was not a fully separate family: it was essentially a user-level tabular + TF-IDF + stack + smoothing pipeline. The models from our campaign `C06`, `C07`, `C09`, `C12`, etc. were therefore variants of the same broad family, not fully independent sources.

---

## 4. User-level tabular / text campaign without Transformers

Once Laurent's ideas were understood, we launched a campaign of non-Transformer user-level models (`experiments/07_user_level/campaign_user_level_v1.py`), with several variants.

The main runs were in:

```text
campagne_laurent/downloaded_runs/
```

We tested variants of:

- LightGBM;
- CatBoost;
- text stacking;
- TF-IDF;
- text SVD;
- network / source / quote / reply features;
- tabular MLP;
- variants with or without certain feature groups.

---

### 4.1 Main local results of the campaign

The best smooth/cal OOF scores were approximately:

```text
C12_catboost_stack_text      ≈ 0.85719
C11_catboost_reg             ≈ 0.85562
C09_lgbm_svd200              ≈ 0.85531
C07_lgbm_stack_text_p5       ≈ 0.85524
C06_lgbm_stack_text          ≈ 0.85468
C10_catboost_useragg         ≈ 0.85451
C08_lgbm_svd100              ≈ 0.85431
C04_lgbm_p5_net              ≈ 0.85345
C01_lgbm_laurent_like        ≈ 0.85276
```

The tabular MLPs were clearly weaker locally:

```text
C15_mlp_svd100               ≈ 0.8305
C14_mlp                      ≈ 0.8187
C13_mlp                      ≈ 0.8144
```

This could have led us to drop them entirely, but we kept `C15` as a potential source of diversity in blends, since a weak but different model can sometimes fix a few errors of a strong model.

---

### 4.2 Local lessons

The local takeaways were:

1. **CatBoost + text stack was the best local model.**  
   `C12_catboost_stack_text` dominated the other variants.

2. **LightGBM remained competitive.**  
   `C09_lgbm_svd200`, `C07_lgbm_stack_text_p5` and `C06_lgbm_stack_text` were close.

3. **Text SVD helped.**  
   `SVD200` seemed better than `SVD100`.

4. **The source/top30 features were not a silver bullet.**  
   Some very specific features did not bring the expected gain.

5. **Tabular MLPs were weak on their own, but potentially useful for diversity.**

---

### 4.3 OOF blends from this campaign

On OOF, a few blends were slightly better than the individual models:

```text
C12 76 + C08 24                  ≈ 0.85778
C12 94 + C15 6                   ≈ 0.85775
C12 82 + C06 18                  ≈ 0.85772
C12 68 + C06 20 + C15 12         ≈ 0.85836
```

This confirmed that:

- `C12` was a good base;
- `C15`, despite being weak on its own, could add a little diversity;
- blend gains were small but real locally.

---

## 5. First wave of submissions with user-level models

We then started submitting individual models and blends.

Some important public scores:

```text
C12 alone                        = 0.857
C11 alone                        = 0.852
C09 alone                        = 0.860
C07 alone                        = 0.856
C06 alone                        = 0.857
C12_68_C06_20_C15_12             = 0.859
```

The surprising result was:

```text
C09 public > C12 public
```

whereas `C12` was ahead locally. This showed that the new user-level validation was better, but not perfect at ranking very close models.

This observation became important later, as it made us cautious about the risk of overfitting the public leaderboard.

---

## 6. Moving to user-level Transformers

The next step was to revisit Transformers, but within the new user-level framework:

- `GroupKFold` by `user_key`;
- metadata/user-level features;
- `1/u_ntweets` weighting;
- user smoothing;
- threshold calibrated on OOF;
- enriched text depending on the chosen mode.

The Transformer campaign scripts (`experiments/08_user_level_transformers/run_user_transformer_campaign_v1.py`) wrote their outputs in particular to:

```text
user_transformer_campaign_v1/runs/
```

Main models:

```text
CAM_USER_Y11BAL_l256
TXLMR_USER_Y11BAL_l256
TXLMR_USER_Y26_l256
CAM_USER_TWEETONLY_l256
```

---

### 6.1 PyTorch 2.6 technical fix

We hit the well-known issue with PyTorch 2.6 and `torch.load`, caused by the change in the default value of `weights_only`.

The fix was to explicitly use:

```python
torch.load(..., weights_only=False)
```

in the affected scripts.

---

### 6.2 CAMU result: the new base

The first major user-level Transformer result was:

```text
CAM_USER_Y11BAL_l256
OOF raw@0.5       ≈ 0.85394
OOF smooth@0.5    ≈ 0.85803
OOF smooth+cal    ≈ 0.85837
public            = 0.861
```

This result was crucial:

- it beat Laurent alone;
- it was above `C12` on public;
- it showed that the real gain did not come only from TF-IDF, but from applying Laurent's approach to Transformers.

We then called it `CAMU` in the blends.

---

### 6.3 Results of the other Transformers

The other Transformer runs gave:

```text
CAM_USER_Y11BAL_l256      OOF smooth+cal ≈ 0.85837   public = 0.861
TXLMR_USER_Y11BAL_l256    OOF smooth+cal ≈ 0.85753   public = 0.860
TXLMR_USER_Y26_l256       OOF smooth+cal ≈ 0.85699   public = 0.858
CAM_USER_TWEETONLY_l256   OOF smooth+cal ≈ 0.85364
```

Conclusions:

1. `CAMU` remains the best Transformer.
2. `TX11` is good and can serve as a complement.
3. `TX26` is weaker, but potentially adds diversity.
4. `CAM_TWEETONLY` is too weak: the enriched `v2_no_source` text is much more useful than tweets alone.

The fact that `CAM_TWEETONLY` was clearly lower confirmed that the bio/quote/textual context information was important.

---

## 7. First major phase of final blends

We then created a first wave of 15 submissions (blend/submit scripts in `experiments/09_final_blends/`), with the goals of:

1. measuring the key individual models;
2. testing `CAMU + C12 + C15`;
3. testing whether the older Laurent-like models still added anything;
4. starting to explore robust blends without excessive micro-tuning.

The important public results were:

```text
01_ind_CAMU                          = 0.861
02_ind_C12                           = 0.857
03_ind_C11                           = 0.852
04_ind_C09                           = 0.860
05_ind_C07                           = 0.856
06_ind_C06                           = 0.857

07_L90_CAMU10                        = 0.858
08_L85_CAMU15                        = 0.859
09_L80_CAMU20                        = 0.861
10_L85_C12_15                        = 0.857
11_L80_C12_20                        = 0.857
12_L75_CAMU15_C12_10                 = 0.859
13_L70_CAMU20_C12_10                 = 0.861

14_CAMU70_C12_20_C15_10              = 0.865
15_C12_68_C06_20_C15_12              = 0.859
```

Run `14_CAMU70_C12_20_C15_10` was the first jump to `0.865`.

---

### 7.1 Interpreting the 0.865 score

The blend:

```text
CAMU 70%
C12  20%
C15  10%
```

showed that:

1. `CAMU` was the best base;
2. `C12` corrected some of `CAMU`'s errors;
3. `C15`, although poor on its own, added useful diversity at a small weight;
4. the gain was probably not just luck, since `CAMU` alone was already at `0.861`.

It also confirmed that the older `Laurent`-based blends were no longer central. Laurent's pipeline had helped find the right structure, but the best final blend came mainly from `CAMU + C12 + C15`.

---

## 8. The public leaderboard overfitting risk

At this point, we discussed the following risk:

```text
The public leaderboard evaluates only 50% of the test set.
If the local/public ranking is not perfectly preserved,
we may overfit our choices to the public 50%.
```

This risk was real, especially because:

```text
C12 local > C09 local
but
C09 public > C12 public
```

So the user-level validation was useful, but not perfect.

We adopted two rules:

1. no absurd micro-tuning of weights, such as `71/19/10`;
2. prefer structurally robust and interpretable variants.

---

## 9. Testing C09 in the blends

Since `C09` alone scored `0.860`, we tested whether it could replace `C12` in the best blend.

Results:

```text
CAMU70_C09_20_C15_10        = 0.864
CAMU75_C09_15_C15_10        = 0.864
CAMU80_C09_10_C15_10        = 0.864
```

Conclusion:

```text
C09 is good on its own, but worse than C12 as a complement to CAMU.
```

In other words, `C09` probably had better individual public behavior, but its errors were more correlated with, or less complementary to, those of `CAMU` than `C12`'s were.

We therefore stopped pushing `C09` in the final blends.

---

## 10. Exploring around the best CAMU/C12/C15 blend

We tested variants with less `C12`:

```text
CAMU75_C12_15_C15_10        = 0.865
CAMU80_C12_10_C15_10        = 0.864
```

Conclusion:

```text
CAMU around 70–75%
C12 around 15–20%
C15 around 10%
```

Increasing `CAMU` too much and reducing `C12` too much cost a little.

The best pattern therefore remained close to:

```text
CAMU 70
C12  20
C15  10
```

---

## 11. Adding TX11 to the blends

Next, we tested adding a small weight of `TX11`, since `TX11` alone scored `0.860`.

The blend:

```text
CAMU65_C12_20_C15_10_TX11_05
```

obtained:

```text
public = 0.866
```

This result was very important, as it showed that `TX11` added real diversity at a small weight.

Interpretation:

```text
CAMU remains the base.
C12 and C15 keep their role.
TX11 adds a few different corrections.
```

---

## 12. Last adaptive series of submissions

After the first `0.866`, we used the last submissions to explore around this new pattern.

The main runs tested:

```text
16_CAMU60_C12_20_C15_10_TX11_10
17_CAMU65_C12_15_C15_10_TX11_10
18_CAMU70_C12_15_C15_10_TX11_05
19_CAMU65_C12_20_C15_10_TX26_05
20_CAMU60_C12_20_C15_10_TX11_05_TX26_05
22_CAMU60_C12_25_C15_10_TX11_05
```

Observed public results:

```text
16_CAMU60_C12_20_C15_10_TX11_10         = 0.866
17_CAMU65_C12_15_C15_10_TX11_10         = 0.865
18_CAMU70_C12_15_C15_10_TX11_05         = 0.864
19_CAMU65_C12_20_C15_10_TX26_05         = 0.865
20_CAMU60_C12_20_C15_10_TX11_05_TX26_05 = 0.866
22_CAMU60_C12_25_C15_10_TX11_05         = 0.865
```

We did not pursue `21_CAMU65_C12_25_C15_05_TX11_05`, since `C12=25` had just degraded the score and reducing `C15` to `5%` seemed risky.

---

### 12.1 Lessons from this last series

Final observations:

1. `C12=20%` seems better than `C12=25%`.
2. `C15=10%` seems useful.
3. `TX11=5–10%` is useful, or at least not harmful.
4. `TX26` can replace a small part of `TX11`, but gives no clear net gain.
5. The robust pattern is:

```text
CAMU 60–65
C12  20
C15  10
TX   5–10
```

The best public score stays at `0.866`, but several very close variants reach that level, which is more reassuring than a single isolated peak.

---

## 13. Last submission: consensus of the best 0.866 blends

For the final submission, instead of inventing a new direction, we chose to average the three public blends at `0.866`:

```text
12 : CAMU65 C12_20 C15_10 TX11_05
16 : CAMU60 C12_20 C15_10 TX11_10
20 : CAMU60 C12_20 C15_10 TX11_05 TX26_05
```

Averaging the weights gives:

```text
CAMU = 61.67%
C12  = 20.00%
C15  = 10.00%
TX11 =  6.67%
TX26 =  1.67%
```

This last submission:

```text
23_AVG_TOP3_866
```

also obtained:

```text
public = 0.866
```

It ranked slightly higher in the displayed public ordering, but since Kaggle rounds scores, this should not be over-interpreted. It nevertheless remains a good final candidate, as it represents a consensus between several good blends rather than an isolated point.

---

## 14. Chronological summary of the best public scores

Key milestones:

```text
Earlier pre-Laurent phase                          ≈ 0.847

Laurent calibrated                                 = 0.858
Laurent threshold 0.5                              = 0.855

C12_catboost_stack_text alone                      = 0.857
C09_lgbm_svd200 alone                              = 0.860
CAM_USER_Y11BAL_l256 alone                         = 0.861
TXLMR_USER_Y11BAL_l256 alone                       = 0.860
TXLMR_USER_Y26_l256 alone                          = 0.858

CAMU70_C12_20_C15_10                               = 0.865
CAMU75_C12_15_C15_10                               = 0.865

CAMU65_C12_20_C15_10_TX11_05                       = 0.866
CAMU60_C12_20_C15_10_TX11_10                       = 0.866
CAMU60_C12_20_C15_10_TX11_05_TX26_05               = 0.866
AVG_TOP3_866                                       = 0.866
```

---

## 15. What we learned about model families

### 15.1 Tabular models

We seriously tested:

```text
Logistic regression / linear models
LightGBM
CatBoost
Tabular MLP
Tabular + text stacking
Text SVD + tabular
TF-IDF + user-level
```

We did not exhaustively test:

```text
XGBoost
RandomForest / ExtraTrees
SVM
kNN
TabNet / tabular FT-Transformer / SAINT
```

But it is unlikely that we missed a magic tabular family. The main gain did not come from a specific tabular algorithm, but from the structure:

```text
GroupKFold by user_key
user aggregates
sample_weight = 1 / u_ntweets
user-level smoothing
threshold calibration
```

The only untested tabular model that could have been interesting with more time is `XGBoost`, but `LightGBM` and `CatBoost` already covered the gradient boosted trees family very well.

---

### 15.2 Classical text models

We tested:

```text
TF-IDF
SVD on text
text/tabular stacking
```

These models were useful, mainly through `C12` and the Laurent-like variants. Classical text alone did not beat the user-level Transformers, but it remained very useful as a complement.

---

### 15.3 Transformers

We tested:

```text
CamemBERT user-level
Twitter-XLM-R user-level
CamemBERT tweet-only
```

The main result is:

```text
Enriched CamemBERT user-level > Twitter-XLM-R user-level > CamemBERT tweet-only
```

The enriched text information, including more than the raw tweet, was important.

---

### 15.4 Blends

The final robust blend is not a random assembly. It combines:

```text
CAMU : best user-level Transformer base
C12  : best classical tabular/text complement
C15  : weak alone but adds diversity
TX11 : second Transformer, useful at a small weight
TX26 : possibly a very light weight in the consensus
```

---

## 16. Discussion of public overfitting

Caution is required: the public leaderboard covers only about 50% of the test set. The final weights were partly chosen from public results, so there is necessarily a risk of overfitting.

However, several factors make the result relatively reassuring:

1. The main jump `0.847 -> 0.858/0.861` comes from a clear structural improvement, not from leaderboard tuning.
2. `CAMU` alone is already strong (`0.861`).
3. The `CAMU + C12 + C15` blend has several robust variants around `0.865`.
4. Adding `TX11` gives several variants at `0.866`, not a single peak.
5. The last submission is an average of several good blends, not an arbitrary micro-optimization.

But it remains true that:

```text
A gap between 0.865 and 0.866 is small.
It may correspond to very few rows.
We should not assume the private leaderboard will keep exactly the same ranking.
```

---

## 17. Final candidates to keep

If Kaggle allows choosing two final submissions, the most rational candidates are:

### Candidate 1: best final consensus

```text
AVG_TOP3_866
CAMU 61.67%
C12  20.00%
C15  10.00%
TX11  6.67%
TX26  1.67%
```

Advantage: consensus of the three good blends at `0.866`.

---

### Candidate 2: simple blend with TX11

```text
CAMU65_C12_20_C15_10_TX11_05
```

Advantage: very simple, stable, less diluted, also at `0.866`.

---

### Alternative candidate

```text
CAMU60_C12_20_C15_10_TX11_10
```

Advantage: same public score, slightly more weight on the second Transformer.

---

### Simpler safety candidate

```text
CAMU70_C12_20_C15_10
```

Advantage: score `0.865`, without depending on the additional XLM-R models. Lower public score, but conceptually robust.

---

## 18. What we would do with more time

To extend the project, the most important directions would be:

### 18.1 Build a more reliable validation

We could create several `GroupKFold` or `StratifiedGroupKFold` splits to estimate score variance and stabilize the model ranking.

The goal would be to avoid depending on a single OOF split.

---

### 18.2 Train several seeds of CAMU and TX11

Transformers have non-negligible variance. Averaging several seeds of `CAMU` and `TX11` would probably have been very strong, but was too costly on the last day.

---

### 18.3 Train a true user-document model

We considered concatenating all of a user's tweets. We did not do it for lack of time.

One option would be to build one document per user:

```text
bio + concatenated tweets + quoted/reply text
```

then train a Transformer or a classical model on it. This could better capture the overall style of the account.

---

### 18.4 Test user-level XGBoost

This is not a priority, but with more time, a well-calibrated user-level `XGBoost` could have complemented LightGBM/CatBoost.

---

### 18.5 Optimize blends over several validations

Instead of choosing weights using the public leaderboard, we could optimize weights over several independent OOF sets, then submit only robust blends.

---

### 18.6 Error analysis

It would be useful to compare the errors of:

```text
CAMU
C12
C15
TX11
TX26
AVG_TOP3_866
```

We could identify the types of accounts where each model corrects the others:

- very active accounts;
- low-activity accounts;
- accounts with an informative bio;
- short tweets;
- accounts with many quotes/replies;
- profiles with very distinctive metadata.

---

## 19. Overall conclusion

The final phase completely changed the model hierarchy. The main gain did not come from a new standalone algorithm, but from a change in problem formulation:

```text
isolated row -> user / account / user-level smoothing
```

Laurent's ideas made it possible to identify the essential structure:

```text
user_key
GroupKFold
user aggregates
sample_weight = 1 / u_ntweets
smoothing
threshold calibration
```

We then applied this structure to Transformers, which produced the real final jump:

```text
previous best around 0.847
Laurent calibrated around 0.858
CAMU alone at 0.861
best blends at 0.866
```

The best final model is therefore neither simply a big Transformer nor simply a TF-IDF model. It is a coherent ensemble:

```text
main user-level Transformer
+ classical user-level tabular/text model
+ weak but diversifying source
+ second Transformer at a small weight
+ smoothing and calibration
```

The last robust state is:

```text
CAMU ≈ 60–65%
C12  ≈ 20%
C15  ≈ 10%
TX11 ≈ 5–10%
TX26 ≈ 0–2%
```

The best final candidate is probably the consensus:

```text
AVG_TOP3_866
```

but we will have to wait for the private evaluation on the remaining 50% to know whether the public leaderboard generalized well.

---

## Epilogue: private leaderboard

_Added after the competition closed._

`AVG_TOP3_866` was the final selected submission. On the private leaderboard (the other 50% of the test set) it scored **0.862**, down from 0.866 public. Scores dropped for every team, and ours stayed **1st**. Keeping a consensus of several structurally similar blends instead of chasing the single best public peak held up.
