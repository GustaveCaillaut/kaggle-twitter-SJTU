# Inventory of trained / configured models

Inventory rebuilt automatically from the `config.json`, `all_run_configs.json`, `global_results.csv`, `train_log.csv`, `result.json`, `stack_config.json` and result files of each run. It covers the tweet-level exploration phase (May 14–21, 2026); the user-level models of June are described in [`docs/final_phase_report.md`](../docs/final_phase_report.md).

Kaggle scores are not stored in the run files unless entered by hand, so the `manual_kaggle_score` column is often empty. Public scores are matched in the submission sections below.

## Summary by family

| family                         | source_group                           |   n |   ok |   failed |
|:-------------------------------|:---------------------------------------|----:|-----:|---------:|
| metadata_only_logreg           | cluster4/outputs_y_metadata_only       |   2 |    2 |        0 |
| stacking                       | tabularExperiences/outputs_stacking    |   6 |    6 |        0 |
| tabular_metadata               | tabularExperiences/outputs_tabular     |  13 |   13 |        0 |
| tfidf_linear                   | tfidf_experiments/outputs_tfidf        |   8 |    6 |        0 |
| transformer_Y                  | cluster4/4_et_demi/outputs_y26_full    |   1 |    1 |        0 |
| transformer_Y                  | cluster4/4_et_demi/outputs_y_fusion    |   7 |    7 |        0 |
| transformer_Y                  | cluster4/4_et_demi/outputs_y_fusion_v1 |  15 |   15 |        0 |
| transformer_Y                  | cluster4/outputs_y                     |  17 |   17 |        0 |
| transformer_notebook_sweep     | cluster2/outputs_h1_test               |   1 |    0 |        0 |
| transformer_notebook_sweep     | cluster2/outputs_notebook_sweep        |  26 |   19 |        7 |
| transformer_notebook_sweep     | cluster2/testaaa                       |   1 |    1 |        0 |
| transformer_priority_X         | cluster3/outputs_priority_variants     |  14 |   14 |        0 |
| transformer_v0_single_sequence | cluster1/outputs_cluster               |  25 |   22 |        0 |


## Compact list by family


### transformer_v0_single_sequence (25 entries)

| source_group       | run_id                                    | status_final   | backbone_or_model                   | text_setup       | metadata_setup   | pooling   |   length |   epochs |   seed |   dropout |   fusion_type | local_metric_name   | local_metric_value   |
|:-------------------|:------------------------------------------|:---------------|:------------------------------------|:-----------------|:-----------------|:----------|---------:|---------:|-------:|----------:|--------------:|:--------------------|:---------------------|
| c1/outputs_cluster | A1_txlmr_cls_meta_full_l128               | OK             | cardiffnlp/twitter-xlm-roberta-base | full             |                  | cls       |      128 |        3 |     42 |       0.2 |           nan |                     |                      |
| c1/outputs_cluster | A2_txlmr_cls_meta_full_l192               | OK             | cardiffnlp/twitter-xlm-roberta-base | full             |                  | cls       |      192 |        3 |     42 |       0.2 |           nan |                     |                      |
| c1/outputs_cluster | A3_txlmr_mean_meta_full_l128              | OK             | cardiffnlp/twitter-xlm-roberta-base | full             |                  | mean      |      128 |        3 |     42 |       0.2 |           nan |                     |                      |
| c1/outputs_cluster | A4_txlmr_mean_meta_full_l192              | OK             | cardiffnlp/twitter-xlm-roberta-base | full             |                  | mean      |      192 |        3 |     42 |       0.2 |           nan |                     |                      |
| c1/outputs_cluster | A5_txlmr_clsmean_meta_full_l128           | OK             | cardiffnlp/twitter-xlm-roberta-base | full             |                  | cls_mean  |      128 |        3 |     42 |       0.2 |           nan |                     |                      |
| c1/outputs_cluster | B1_txlmr_mean_meta_full_lr1e5             | OK             | cardiffnlp/twitter-xlm-roberta-base | full             |                  | mean      |      128 |        3 |     42 |       0.2 |           nan |                     |                      |
| c1/outputs_cluster | B2_txlmr_mean_meta_full_lr3e5             | OK             | cardiffnlp/twitter-xlm-roberta-base | full             |                  | mean      |      128 |        3 |     42 |       0.2 |           nan |                     |                      |
| c1/outputs_cluster | B3_txlmr_mean_meta_full_drop01            | OK             | cardiffnlp/twitter-xlm-roberta-base | full             |                  | mean      |      128 |        3 |     42 |       0.1 |           nan |                     |                      |
| c1/outputs_cluster | B4_txlmr_mean_meta_full_drop03            | OK             | cardiffnlp/twitter-xlm-roberta-base | full             |                  | mean      |      128 |        3 |     42 |       0.3 |           nan |                     |                      |
| c1/outputs_cluster | B5_txlmr_mean_meta_full_drop04            | OK             | cardiffnlp/twitter-xlm-roberta-base | full             |                  | mean      |      128 |        3 |     42 |       0.4 |           nan |                     |                      |
| c1/outputs_cluster | C1_txlmr_mean_textonly_full_l128          | OK             | cardiffnlp/twitter-xlm-roberta-base | full             |                  | mean      |      128 |        3 |     42 |       0.2 |           nan |                     |                      |
| c1/outputs_cluster | C2_txlmr_mean_meta_desc_l128              | OK             | cardiffnlp/twitter-xlm-roberta-base | full_desc        |                  | mean      |      128 |        3 |     42 |       0.2 |           nan |                     |                      |
| c1/outputs_cluster | C3_txlmr_mean_meta_quoted_l128            | OK             | cardiffnlp/twitter-xlm-roberta-base | full_quoted      |                  | mean      |      128 |        3 |     42 |       0.2 |           nan |                     |                      |
| c1/outputs_cluster | C4_txlmr_mean_meta_descquoted_l128        | OK             | cardiffnlp/twitter-xlm-roberta-base | full_desc_quoted |                  | mean      |      128 |        3 |     42 |       0.2 |           nan |                     |                      |
| c1/outputs_cluster | C5_txlmr_mean_meta_rich_l128              | OK             | cardiffnlp/twitter-xlm-roberta-base | rich             |                  | mean      |      128 |        3 |     42 |       0.2 |           nan |                     |                      |
| c1/outputs_cluster | D1_camembert_mean_meta_rich_l128          | OK             | camembert-base                      | rich             |                  | mean      |      128 |        3 |     42 |       0.2 |           nan |                     |                      |
| c1/outputs_cluster | D2_camembert_cls_meta_rich_l128           | OK             | camembert-base                      | rich             |                  | cls       |      128 |        3 |     42 |       0.2 |           nan |                     |                      |
| c1/outputs_cluster | D3_distilbert_mean_meta_rich_l128         | OK             | distilbert-base-multilingual-cased  | rich             |                  | mean      |      128 |        3 |     42 |       0.2 |           nan |                     |                      |
| c1/outputs_cluster | D4_xlmroberta_mean_meta_rich_l128         | OK             | xlm-roberta-base                    | rich             |                  | mean      |      128 |        3 |     42 |       0.2 |           nan |                     |                      |
| c1/outputs_cluster | D5_txlmr_mean_meta_rich_l256              | OK             | cardiffnlp/twitter-xlm-roberta-base | rich             |                  | mean      |      256 |        3 |     42 |       0.2 |           nan |                     |                      |
| c1/outputs_cluster | E1_txlmr_mean_meta_descquoted_l192        | OK             | cardiffnlp/twitter-xlm-roberta-base | full_desc_quoted |                  | mean      |      192 |        3 |     42 |       0.2 |           nan |                     |                      |
| c1/outputs_cluster | E2_txlmr_mean_meta_descquoted_seed123     | OK             | cardiffnlp/twitter-xlm-roberta-base | full_desc_quoted |                  | mean      |      128 |        3 |    123 |       0.2 |           nan |                     |                      |
| c1/outputs_cluster | E3_txlmr_mean_meta_descquoted_seed777     | CONFIG_ONLY    | cardiffnlp/twitter-xlm-roberta-base | full_desc_quoted |                  | mean      |      128 |        3 |    777 |       0.2 |           nan |                     |                      |
| c1/outputs_cluster | E4_txlmr_mean_meta_rich_l192_lr1e5_drop03 | CONFIGURED     | cardiffnlp/twitter-xlm-roberta-base | rich             |                  | mean      |      192 |        3 |     42 |       0.3 |           nan |                     |                      |
| c1/outputs_cluster | E5_txlmr_meanmax_meta_rich_l128           | CONFIGURED     | cardiffnlp/twitter-xlm-roberta-base | rich             |                  | mean_max  |      128 |        3 |     42 |       0.2 |           nan |                     |                      |



### transformer_notebook_sweep (28 entries)

| source_group              | run_id                               | status_final   | backbone_or_model                   | text_setup        | metadata_setup     | pooling   |   length |   epochs |   seed |   dropout |   fusion_type | local_metric_name   | local_metric_value   |
|:--------------------------|:-------------------------------------|:---------------|:------------------------------------|:------------------|:-------------------|:----------|---------:|---------:|-------:|----------:|--------------:|:--------------------|:---------------------|
| c2/outputs_h1_test        | H1_txlmr_cls_lr1e5_l192              | CONFIG_ONLY    | cardiffnlp/twitter-xlm-roberta-base | bio_quoted        | notebook           | cls       |      192 |     3    |     42 |       0.2 |           nan |                     |                      |
| c2/outputs_notebook_sweep | D1_xlmroberta_cls_pair_notebook_l192 | OK             | xlm-roberta-base                    | bio_quoted        | notebook           | cls       |      192 |     3    |     42 |       0.2 |           nan | best_val_acc        | 0.83712              |
| c2/outputs_notebook_sweep | D2_camembert_cls_pair_notebook_l192  | OK             | camembert-base                      | bio_quoted        | notebook           | cls       |      192 |     3    |     42 |       0.2 |           nan | best_val_acc        | 0.93407              |
| c2/outputs_notebook_sweep | D3_distilbert_cls_pair_notebook_l192 | OK             | distilbert-base-multilingual-cased  | bio_quoted        | notebook           | cls       |      192 |     3    |     42 |       0.2 |           nan | best_val_acc        | 0.94006              |
| c2/outputs_notebook_sweep | E1_txlmr_cls_pair_seed123_l192       | OK             | cardiffnlp/twitter-xlm-roberta-base | bio_quoted        | notebook           | cls       |      192 |     3    |    123 |       0.2 |           nan | best_val_acc        | 0.83514              |
| c2/outputs_notebook_sweep | E2_txlmr_cls_pair_seed777_l192       | OK             | cardiffnlp/twitter-xlm-roberta-base | bio_quoted        | notebook           | cls       |      192 |     3    |    777 |       0.2 |           nan | best_val_acc        | 0.90855              |
| c2/outputs_notebook_sweep | H1_txlmr_cls_lr1e5_l192              | FAILED         | 1e-05                               | 0.001             | 0.2                | 64        |      256 |     0.01 |     42 |       0.2 |           nan | best_val_acc        | notebook             |
| c2/outputs_notebook_sweep | H2_txlmr_cls_lr3e5_l192              | OK             | cardiffnlp/twitter-xlm-roberta-base | bio_quoted        | notebook           | cls       |      192 |     3    |     42 |       0.2 |           nan | best_val_acc        | 0.90447              |
| c2/outputs_notebook_sweep | H3_txlmr_cls_head5e4_l192            | OK             | cardiffnlp/twitter-xlm-roberta-base | bio_quoted        | notebook           | cls       |      192 |     3    |     42 |       0.2 |           nan | best_val_acc        | 0.90838              |
| c2/outputs_notebook_sweep | H4_txlmr_cls_drop03_l192             | FAILED         | 2e-05                               | 0.001             | 0.3                | 64        |      256 |     0.01 |     42 |       0.3 |           nan | best_val_acc        | notebook             |
| c2/outputs_notebook_sweep | H5_txlmr_cls_freeze1_l192            | FAILED         | 2e-05                               | 0.001             | 0.2                | 64        |      256 |     0.01 |     42 |       0.2 |           nan | best_val_acc        | notebook             |
| c2/outputs_notebook_sweep | M1_txlmr_cls_no_meta_l192            | FAILED         | 2e-05                               | 0.001             | 0.2                | 64        |      256 |     0.01 |     42 |       0.2 |           nan | best_val_acc        | none                 |
| c2/outputs_notebook_sweep | M2_txlmr_cls_core_meta_l192          | FAILED         | 2e-05                               | 0.001             | 0.2                | 64        |      256 |     0.01 |     42 |       0.2 |           nan | best_val_acc        | core                 |
| c2/outputs_notebook_sweep | M3_txlmr_cls_noquoted_meta_l192      | OK             | cardiffnlp/twitter-xlm-roberta-base | bio_quoted        | no_quoted          | cls       |      192 |     3    |     42 |       0.2 |           nan | best_val_acc        | 0.91028              |
| c2/outputs_notebook_sweep | M4_txlmr_cls_numericbool_meta_l192   | OK             | cardiffnlp/twitter-xlm-roberta-base | bio_quoted        | numeric_bool       | cls       |      192 |     3    |     42 |       0.2 |           nan | best_val_acc        | 0.90615              |
| c2/outputs_notebook_sweep | M5_txlmr_cls_pres_text_meta_l192     | OK             | cardiffnlp/twitter-xlm-roberta-base | bio_quoted        | presence_textstats | cls       |      192 |     3    |     42 |       0.2 |           nan | best_val_acc        | 0.88020              |
| c2/outputs_notebook_sweep | N0_exact_notebook_txlmr_l192         | OK             | cardiffnlp/twitter-xlm-roberta-base | bio_quoted        | notebook           | cls       |      192 |     3    |     42 |       0.2 |           nan | best_val_acc        | 0.91290              |
| c2/outputs_notebook_sweep | N1_exact_notebook_txlmr_l128         | OK             | cardiffnlp/twitter-xlm-roberta-base | bio_quoted        | notebook           | cls       |      128 |     3    |     42 |       0.2 |           nan | best_val_acc        | 0.90124              |
| c2/outputs_notebook_sweep | N2_exact_notebook_txlmr_l256         | OK             | cardiffnlp/twitter-xlm-roberta-base | bio_quoted        | notebook           | cls       |      256 |     3    |     42 |       0.2 |           nan | best_val_acc        | 0.88248              |
| c2/outputs_notebook_sweep | P1_txlmr_mean_pair_notebook_l192     | OK             | cardiffnlp/twitter-xlm-roberta-base | bio_quoted        | notebook           | mean      |      192 |     3    |     42 |       0.2 |           nan | best_val_acc        | 0.91759              |
| c2/outputs_notebook_sweep | P2_txlmr_clsmean_pair_notebook_l192  | OK             | cardiffnlp/twitter-xlm-roberta-base | bio_quoted        | notebook           | cls_mean  |      192 |     3    |     42 |       0.2 |           nan | best_val_acc        | 0.92663              |
| c2/outputs_notebook_sweep | P3_txlmr_meanmax_pair_notebook_l192  | OK             | cardiffnlp/twitter-xlm-roberta-base | bio_quoted        | notebook           | mean_max  |      192 |     3    |     42 |       0.2 |           nan | best_val_acc        | 0.91733              |
| c2/outputs_notebook_sweep | T1_txlmr_cls_full_only_noaux_l192    | OK             | cardiffnlp/twitter-xlm-roberta-base | empty             | notebook           | cls       |      192 |     3    |     42 |       0.2 |           nan | best_val_acc        | 0.83759              |
| c2/outputs_notebook_sweep | T2_txlmr_cls_bio_only_l192           | OK             | cardiffnlp/twitter-xlm-roberta-base | bio_only          | notebook           | cls       |      192 |     3    |     42 |       0.2 |           nan | best_val_acc        | 0.92306              |
| c2/outputs_notebook_sweep | T3_txlmr_cls_quoted_only_l192        | FAILED         | 2e-05                               | 0.001             | 0.2                | 64        |      256 |     0.01 |     42 |       0.2 |           nan | best_val_acc        | notebook             |
| c2/outputs_notebook_sweep | T4_txlmr_cls_bioquoted_source_l192   | OK             | cardiffnlp/twitter-xlm-roberta-base | bio_quoted_source | notebook           | cls       |      192 |     3    |     42 |       0.2 |           nan | best_val_acc        | 0.83604              |
| c2/outputs_notebook_sweep | T5_txlmr_cls_rich_aux_l192           | FAILED         | 2e-05                               | 0.001             | 0.2                | 64        |      256 |     0.01 |     42 |       0.2 |           nan | best_val_acc        | notebook             |
| c2/testaaa                | H1_txlmr_cls_lr1e5_l192              | OK             | cardiffnlp/twitter-xlm-roberta-base | bio_quoted        | notebook           | cls       |      192 |     3    |     42 |       0.2 |           nan | best_val_acc        | 0.88312              |



### transformer_priority_X (14 entries)

| source_group                 | run_id                                    | status_final   | backbone_or_model                   | text_setup        | metadata_setup   | pooling   |   length |   epochs |   seed |   dropout |   fusion_type | local_metric_name   |   local_metric_value |
|:-----------------------------|:------------------------------------------|:---------------|:------------------------------------|:------------------|:-----------------|:----------|---------:|---------:|-------:|----------:|--------------:|:--------------------|---------------------:|
| c3/outputs_priority_variants | X10_T4_bioquotedsource_l256_lr1e5_seed777 | OK             | cardiffnlp/twitter-xlm-roberta-base | bio_quoted_source | notebook         | cls       |      256 |        3 |    777 |       0.2 |           nan | best_val_acc        |              0.88269 |
| c3/outputs_priority_variants | X11_T1_noaux_l256_lr1e5_drop03            | OK             | cardiffnlp/twitter-xlm-roberta-base | empty             | notebook         | cls       |      256 |        3 |     42 |       0.3 |           nan | best_val_acc        |              0.83411 |
| c3/outputs_priority_variants | X12_T4_bioquotedsource_l256_lr1e5_drop03  | OK             | cardiffnlp/twitter-xlm-roberta-base | bio_quoted_source | notebook         | cls       |      256 |        3 |     42 |       0.3 |           nan | best_val_acc        |              0.87146 |
| c3/outputs_priority_variants | X13_T1_noaux_l256_lr1e5_freeze1           | OK             | cardiffnlp/twitter-xlm-roberta-base | empty             | notebook         | cls       |      256 |        3 |     42 |       0.2 |           nan | best_val_acc        |              0.83845 |
| c3/outputs_priority_variants | X14_T4_bioquotedsource_l256_lr1e5_freeze1 | OK             | cardiffnlp/twitter-xlm-roberta-base | bio_quoted_source | notebook         | cls       |      256 |        3 |     42 |       0.2 |           nan | best_val_acc        |              0.87292 |
| c3/outputs_priority_variants | X1_T1_noaux_l256                          | OK             | cardiffnlp/twitter-xlm-roberta-base | empty             | notebook         | cls       |      256 |        3 |     42 |       0.2 |           nan | best_val_acc        |              0.83738 |
| c3/outputs_priority_variants | X2_T1_noaux_l192_lr1e5                    | OK             | cardiffnlp/twitter-xlm-roberta-base | empty             | notebook         | cls       |      192 |        3 |     42 |       0.2 |           nan | best_val_acc        |              0.83703 |
| c3/outputs_priority_variants | X3_T1_noaux_l256_lr1e5                    | OK             | cardiffnlp/twitter-xlm-roberta-base | empty             | notebook         | cls       |      256 |        3 |     42 |       0.2 |           nan | best_val_acc        |              0.83703 |
| c3/outputs_priority_variants | X4_T1_noaux_l256_lr1e5_seed123            | OK             | cardiffnlp/twitter-xlm-roberta-base | empty             | notebook         | cls       |      256 |        3 |    123 |       0.2 |           nan | best_val_acc        |              0.83772 |
| c3/outputs_priority_variants | X5_T1_noaux_l256_lr1e5_seed777            | OK             | cardiffnlp/twitter-xlm-roberta-base | empty             | notebook         | cls       |      256 |        3 |    777 |       0.2 |           nan | best_val_acc        |              0.8345  |
| c3/outputs_priority_variants | X6_T4_bioquotedsource_l256                | OK             | cardiffnlp/twitter-xlm-roberta-base | bio_quoted_source | notebook         | cls       |      256 |        3 |     42 |       0.2 |           nan | best_val_acc        |              0.83579 |
| c3/outputs_priority_variants | X7_T4_bioquotedsource_l192_lr1e5          | OK             | cardiffnlp/twitter-xlm-roberta-base | bio_quoted_source | notebook         | cls       |      192 |        3 |     42 |       0.2 |           nan | best_val_acc        |              0.87787 |
| c3/outputs_priority_variants | X8_T4_bioquotedsource_l256_lr1e5          | OK             | cardiffnlp/twitter-xlm-roberta-base | bio_quoted_source | notebook         | cls       |      256 |        3 |     42 |       0.2 |           nan | best_val_acc        |              0.87189 |
| c3/outputs_priority_variants | X9_T4_bioquotedsource_l256_lr1e5_seed123  | OK             | cardiffnlp/twitter-xlm-roberta-base | bio_quoted_source | notebook         | cls       |      256 |        3 |    123 |       0.2 |           nan | best_val_acc        |              0.88144 |



### transformer_Y (40 entries)

| source_group             | run_id                                | status_final   | backbone_or_model                   | text_setup   | metadata_setup   | pooling   |   length |   epochs |   seed |   dropout | fusion_type   | local_metric_name   |   local_metric_value |
|:-------------------------|:--------------------------------------|:---------------|:------------------------------------|:-------------|:-----------------|:----------|---------:|---------:|-------:|----------:|:--------------|:--------------------|---------------------:|
| c4.5/outputs_y26_full    | Y261_seed12                           | OK             | cardiffnlp/twitter-xlm-roberta-base | empty        | v2_no_source     | cls       |      256 |        3 |     12 |      0.3  | concat        | best_val_acc        |              0.84353 |
| c4.5/outputs_y_fusion    | Y261_seed12                           | OK             | cardiffnlp/twitter-xlm-roberta-base | empty        | v2_no_source     | cls       |      256 |        3 |     12 |      0.3  | concat        | best_val_acc        |              0.84353 |
| c4.5/outputs_y_fusion    | Y262_seed23                           | OK             | cardiffnlp/twitter-xlm-roberta-base | empty        | v2_no_source     | cls       |      256 |        3 |     23 |      0.3  | concat        | best_val_acc        |              0.84194 |
| c4.5/outputs_y_fusion    | Y263_seed34                           | OK             | cardiffnlp/twitter-xlm-roberta-base | empty        | v2_no_source     | cls       |      256 |        3 |     34 |      0.3  | concat        | best_val_acc        |              0.84211 |
| c4.5/outputs_y_fusion    | Y264_seed46                           | OK             | cardiffnlp/twitter-xlm-roberta-base | empty        | v2_no_source     | cls       |      256 |        3 |     46 |      0.3  | concat        | best_val_acc        |              0.84207 |
| c4.5/outputs_y_fusion    | Y35_y32_meta_depth3_drop035           | OK             | cardiffnlp/twitter-xlm-roberta-base | empty        | v2_no_source     | cls       |      256 |        5 |     42 |      0.35 | concat        | best_val_acc        |              0.84018 |
| c4.5/outputs_y_fusion    | Y36_y32_meta_depth3_drop04            | OK             | cardiffnlp/twitter-xlm-roberta-base | empty        | v2_no_source     | cls       |      256 |        5 |     42 |      0.4  | concat        | best_val_acc        |              0.84151 |
| c4.5/outputs_y_fusion    | Y37_y32_meta_depth3_smaller_meta      | OK             | cardiffnlp/twitter-xlm-roberta-base | empty        | v2_no_source     | cls       |      256 |        5 |     42 |      0.3  | concat        | best_val_acc        |              0.84125 |
| c4.5/outputs_y_fusion_v1 | Y20_y11_bigfusion                     | OK             | cardiffnlp/twitter-xlm-roberta-base | empty        | v2_no_source     | cls       |      256 |        3 |     42 |      0.3  | concat        | best_val_acc        |              0.83746 |
| c4.5/outputs_y_fusion_v1 | Y21_y11_bigfusion_drop035             | OK             | cardiffnlp/twitter-xlm-roberta-base | empty        | v2_no_source     | cls       |      256 |        3 |     42 |      0.35 | concat        | best_val_acc        |              0.8388  |
| c4.5/outputs_y_fusion_v1 | Y22_y11_gatedfusion                   | OK             | cardiffnlp/twitter-xlm-roberta-base | empty        | v2_no_source     | cls       |      256 |        3 |     42 |      0.3  | gated_concat  | best_val_acc        |              0.83854 |
| c4.5/outputs_y_fusion_v1 | Y23_y11_gatedfusion_freeze1           | OK             | cardiffnlp/twitter-xlm-roberta-base | empty        | v2_no_source     | cls       |      256 |        3 |     42 |      0.3  | gated_concat  | best_val_acc        |              0.83901 |
| c4.5/outputs_y_fusion_v1 | Y24_y11_freeze1                       | OK             | cardiffnlp/twitter-xlm-roberta-base | empty        | v2_no_source     | cls       |      256 |        3 |     42 |      0.2  | concat        | best_val_acc        |              0.83794 |
| c4.5/outputs_y_fusion_v1 | Y25_y11_freeze1_drop03                | OK             | cardiffnlp/twitter-xlm-roberta-base | empty        | v2_no_source     | cls       |      256 |        3 |     42 |      0.3  | concat        | best_val_acc        |              0.83622 |
| c4.5/outputs_y_fusion_v1 | Y26_y11_freeze1_bigfusion             | OK             | cardiffnlp/twitter-xlm-roberta-base | empty        | v2_no_source     | cls       |      256 |        3 |     42 |      0.3  | concat        | best_val_acc        |              0.84164 |
| c4.5/outputs_y_fusion_v1 | Y27_y12_no_ratios_bigfusion           | OK             | cardiffnlp/twitter-xlm-roberta-base | empty        | v2_no_ratios     | cls       |      256 |        3 |     42 |      0.3  | concat        | best_val_acc        |              0.84233 |
| c4.5/outputs_y_fusion_v1 | Y28_y14_noquoted_bigfusion            | OK             | cardiffnlp/twitter-xlm-roberta-base | empty        | v2_no_quoted     | cls       |      256 |        3 |     42 |      0.3  | concat        | best_val_acc        |              0.83897 |
| c4.5/outputs_y_fusion_v1 | Y29_y26_epochs5                       | OK             | cardiffnlp/twitter-xlm-roberta-base | empty        | v2_no_source     | cls       |      256 |        5 |     42 |      0.3  | concat        | best_val_acc        |              0.83772 |
| c4.5/outputs_y_fusion_v1 | Y30_y26_epochs5_drop035               | OK             | cardiffnlp/twitter-xlm-roberta-base | empty        | v2_no_source     | cls       |      256 |        5 |     42 |      0.35 | concat        | best_val_acc        |              0.83927 |
| c4.5/outputs_y_fusion_v1 | Y31_y26_hidden768                     | OK             | cardiffnlp/twitter-xlm-roberta-base | empty        | v2_no_source     | cls       |      256 |        5 |     42 |      0.3  | concat        | best_val_acc        |              0.8425  |
| c4.5/outputs_y_fusion_v1 | Y32_y26_meta_depth3                   | OK             | cardiffnlp/twitter-xlm-roberta-base | empty        | v2_no_source     | cls       |      256 |        5 |     42 |      0.3  | concat        | best_val_acc        |              0.84237 |
| c4.5/outputs_y_fusion_v1 | Y33_y26_classifier_depth3             | OK             | cardiffnlp/twitter-xlm-roberta-base | empty        | v2_no_source     | cls       |      256 |        5 |     42 |      0.3  | concat        | best_val_acc        |              0.84009 |
| c4.5/outputs_y_fusion_v1 | Y34_y26_epochs6_drop035               | OK             | cardiffnlp/twitter-xlm-roberta-base | empty        | v2_no_source     | cls       |      256 |        6 |     42 |      0.35 | concat        | best_val_acc        |              0.83906 |
| c4/outputs_y             | Y10_txlmr_source_only_l256            | OK             | cardiffnlp/twitter-xlm-roberta-base | empty        | source_only      | cls       |      256 |        3 |     42 |      0.2  | nan           | best_val_acc        |              0.71301 |
| c4/outputs_y             | Y11_txlmr_v2_no_source_l256           | OK             | cardiffnlp/twitter-xlm-roberta-base | empty        | v2_no_source     | cls       |      256 |        3 |     42 |      0.2  | nan           | best_val_acc        |              0.83764 |
| c4/outputs_y             | Y12_txlmr_v2_no_ratios_l256           | OK             | cardiffnlp/twitter-xlm-roberta-base | empty        | v2_no_ratios     | cls       |      256 |        3 |     42 |      0.2  | nan           | best_val_acc        |              0.84022 |
| c4/outputs_y             | Y13_txlmr_v2_min_quoted_l256          | OK             | cardiffnlp/twitter-xlm-roberta-base | empty        | v2_min_quoted    | cls       |      256 |        3 |     42 |      0.2  | nan           | best_val_acc        |              0.83807 |
| c4/outputs_y             | Y14_txlmr_v2_no_quoted_l256           | OK             | cardiffnlp/twitter-xlm-roberta-base | empty        | v2_no_quoted     | cls       |      256 |        3 |     42 |      0.2  | nan           | best_val_acc        |              0.84237 |
| c4/outputs_y             | Y15_txlmr_bio_aux_v2_no_quoted_l256   | OK             | cardiffnlp/twitter-xlm-roberta-base | bio_only     | v2_no_quoted     | cls       |      256 |        3 |     42 |      0.2  | nan           | best_val_acc        |              0.90029 |
| c4/outputs_y             | Y16_txlmr_v2_full_l320                | OK             | cardiffnlp/twitter-xlm-roberta-base | empty        | v2_full          | cls       |      320 |        3 |     42 |      0.2  | nan           | best_val_acc        |              0.83329 |
| c4/outputs_y             | Y17_x13_like_notebook_freeze1_epochs6 | OK             | cardiffnlp/twitter-xlm-roberta-base | empty        | notebook         | cls       |      256 |        6 |     42 |      0.2  | nan           | best_val_acc        |              0.83751 |
| c4/outputs_y             | Y18_txlmr_text_only_l256_epochs6      | OK             | cardiffnlp/twitter-xlm-roberta-base | empty        | none             | cls       |      256 |        6 |     42 |      0.2  | nan           | best_val_acc        |              0.69739 |
| c4/outputs_y             | Y19_txlmr_v2_full_l256_epochs6        | OK             | cardiffnlp/twitter-xlm-roberta-base | empty        | v2_full          | cls       |      256 |        6 |     42 |      0.2  | nan           | best_val_acc        |              0.83746 |
| c4/outputs_y             | Y1_txlmr_text_only_l256               | OK             | cardiffnlp/twitter-xlm-roberta-base | empty        | none             | cls       |      256 |        3 |     42 |      0.2  | nan           | best_val_acc        |              0.69434 |
| c4/outputs_y             | Y4_txlmr_v2_struct_l256               | OK             | cardiffnlp/twitter-xlm-roberta-base | empty        | v2_struct        | cls       |      256 |        3 |     42 |      0.2  | nan           | best_val_acc        |              0.83871 |
| c4/outputs_y             | Y5_txlmr_v2_full_l256                 | OK             | cardiffnlp/twitter-xlm-roberta-base | empty        | v2_full          | cls       |      256 |        3 |     42 |      0.2  | nan           | best_val_acc        |              0.83587 |
| c4/outputs_y             | Y6_camembert_text_only_l256           | OK             | camembert-base                      | empty        | none             | cls       |      256 |        3 |     42 |      0.2  | nan           | best_val_acc        |              0.69481 |
| c4/outputs_y             | Y7_camembert_v2_full_l256             | OK             | camembert-base                      | empty        | v2_full          | cls       |      256 |        3 |     42 |      0.2  | nan           | best_val_acc        |              0.83656 |
| c4/outputs_y             | Y8_xlmroberta_text_only_l256          | OK             | xlm-roberta-base                    | empty        | none             | cls       |      256 |        3 |     42 |      0.2  | nan           | best_val_acc        |              0.69416 |
| c4/outputs_y             | Y9_xlmroberta_v2_full_l256            | OK             | xlm-roberta-base                    | empty        | v2_full          | cls       |      256 |        3 |     42 |      0.2  | nan           | best_val_acc        |              0.83389 |



### metadata_only_logreg (2 entries)

| source_group               | run_id                              | status_final   | backbone_or_model   | text_setup   | metadata_setup   |   pooling | length   |   epochs |   seed |   dropout |   fusion_type | local_metric_name   |   local_metric_value |
|:---------------------------|:------------------------------------|:---------------|:--------------------|:-------------|:-----------------|----------:|:---------|---------:|-------:|----------:|--------------:|:--------------------|---------------------:|
| c4/outputs_y_metadata_only | Y2_metadata_only_v1_notebook_logreg | OK             | logreg              |              | notebook         |       nan |          |      nan |     42 |       nan |           nan | cv_accuracy_mean    |              0.81718 |
| c4/outputs_y_metadata_only | Y3_metadata_only_v2_full_logreg     | OK             | logreg              |              | v2_full          |       nan |          |      nan |     42 |       nan |           nan | cv_accuracy_mean    |              0.83166 |



### tabular_metadata (13 entries)

| source_group                       | run_id                          | status_final   | backbone_or_model   | text_setup   | metadata_setup    |   pooling | length   |   epochs |   seed |   dropout |   fusion_type | local_metric_name   |   local_metric_value |
|:-----------------------------------|:--------------------------------|:---------------|:--------------------|:-------------|:------------------|----------:|:---------|---------:|-------:|----------:|--------------:|:--------------------|---------------------:|
| tabularExperiences/outputs_tabular | TAB_CB_v2_full_depth6           | OK             | catboost            |              | v2_full           |       nan |          |      nan |     42 |       nan |           nan | oof_acc             |              0.88306 |
| tabularExperiences/outputs_tabular | TAB_CB_v2_no_source_depth6      | OK             | catboost            |              | v2_no_source      |       nan |          |      nan |     42 |       nan |           nan | oof_acc             |              0.8827  |
| tabularExperiences/outputs_tabular | TAB_CB_v3_aggressive_depth4     | OK             | catboost            |              | v3_aggressive     |       nan |          |      nan |     42 |       nan |           nan | oof_acc             |              0.9521  |
| tabularExperiences/outputs_tabular | TAB_CB_v3_aggressive_depth6     | OK             | catboost            |              | v3_aggressive     |       nan |          |      nan |     42 |       nan |           nan | oof_acc             |              0.9581  |
| tabularExperiences/outputs_tabular | TAB_CB_v3_safe_depth4           | OK             | catboost            |              | v3_safe           |       nan |          |      nan |     42 |       nan |           nan | oof_acc             |              0.94472 |
| tabularExperiences/outputs_tabular | TAB_CB_v3_safe_depth6           | OK             | catboost            |              | v3_safe           |       nan |          |      nan |     42 |       nan |           nan | oof_acc             |              0.95319 |
| tabularExperiences/outputs_tabular | TAB_CB_v3_safe_depth6_seed12    | OK             | catboost            |              | v3_safe           |       nan |          |      nan |     12 |       nan |           nan | oof_acc             |              0.95311 |
| tabularExperiences/outputs_tabular | TAB_CB_v3_safe_depth8_reg       | OK             | catboost            |              | v3_safe           |       nan |          |      nan |     42 |       nan |           nan | oof_acc             |              0.95928 |
| tabularExperiences/outputs_tabular | TAB_CB_v3_safe_no_source_depth6 | OK             | catboost            |              | v3_safe_no_source |       nan |          |      nan |     42 |       nan |           nan | oof_acc             |              0.95061 |
| tabularExperiences/outputs_tabular | TAB_LGBM_v3_aggressive          | OK             | lightgbm            |              | v3_aggressive     |       nan |          |      nan |     42 |       nan |           nan | oof_acc             |              0.94118 |
| tabularExperiences/outputs_tabular | TAB_LGBM_v3_safe                | OK             | lightgbm            |              | v3_safe           |       nan |          |      nan |     42 |       nan |           nan | oof_acc             |              0.93778 |
| tabularExperiences/outputs_tabular | TAB_LR_v2_no_source             | OK             | logreg              |              | v2_no_source      |       nan |          |      nan |     42 |       nan |           nan | oof_acc             |              0.82759 |
| tabularExperiences/outputs_tabular | TAB_LR_v3_safe                  | OK             | logreg              |              | v3_safe           |       nan |          |      nan |     42 |       nan |           nan | oof_acc             |              0.83846 |



### stacking (6 entries)

| source_group                        | run_id                       | status_final   | backbone_or_model   | text_setup   | metadata_setup   |   pooling | length   |   epochs |   seed |   dropout |   fusion_type | local_metric_name   |   local_metric_value |
|:------------------------------------|:-----------------------------|:---------------|:--------------------|:-------------|:-----------------|----------:|:---------|---------:|-------:|----------:|--------------:|:--------------------|---------------------:|
| tabularExperiences/outputs_stacking | S_cb_safe_aggr_logreg        | OK             | logreg              |              |                  |       nan |          |      nan |    nan |       nan |           nan | oof_acc_05          |              0.95815 |
| tabularExperiences/outputs_stacking | S_cb_safe_aggr_logreg_deep50 | OK             | logreg              |              |                  |       nan |          |      nan |    nan |       nan |           nan | oof_acc_05          |              0.95815 |
| tabularExperiences/outputs_stacking | S_tab_all_logreg             | OK             | logreg              |              |                  |       nan |          |      nan |    nan |       nan |           nan | oof_acc_05          |              0.96641 |
| tabularExperiences/outputs_stacking | S_tab_all_logreg_deep50      | OK             | logreg              |              |                  |       nan |          |      nan |    nan |       nan |           nan | oof_acc_05          |              0.96641 |
| tabularExperiences/outputs_stacking | S_tab_all_logreg_deep60      | OK             | logreg              |              |                  |       nan |          |      nan |    nan |       nan |           nan | oof_acc_05          |              0.96641 |
| tabularExperiences/outputs_stacking | S_tab_all_raw_logit_logreg   | OK             | logreg              |              |                  |       nan |          |      nan |    nan |       nan |           nan | oof_acc_05          |              0.96685 |



### tfidf_linear (8 entries)

| source_group                    | run_id                       | status_final   | backbone_or_model   | text_setup      | metadata_setup   |   pooling | length   |   epochs |   seed |   dropout |   fusion_type | local_metric_name   | local_metric_value   |
|:--------------------------------|:-----------------------------|:---------------|:--------------------|:----------------|:-----------------|----------:|:---------|---------:|-------:|----------:|--------------:|:--------------------|:---------------------|
| tfidf_experiments/outputs_tfidf | TF_FULL_BIO_LOGREG_C4        | OK             | logreg              | full_bio        |                  |       nan |          |      nan |     42 |       nan |           nan | oof_acc             | 0.87046              |
| tfidf_experiments/outputs_tfidf | TF_FULL_RICH_LOGREG_C2       | OK             | logreg              | full_rich       |                  |       nan |          |      nan |     42 |       nan |           nan | oof_acc             | 0.88348              |
| tfidf_experiments/outputs_tfidf | TF_FULL_RICH_LOGREG_C4       | OK             | logreg              | full_rich       |                  |       nan |          |      nan |     42 |       nan |           nan | oof_acc             | 0.90031              |
| tfidf_experiments/outputs_tfidf | TF_FULL_RICH_NUM_LOGREG_C3   | CONFIG_ONLY    | logreg              | full_rich       |                  |       nan |          |      nan |     42 |       nan |           nan |                     |                      |
| tfidf_experiments/outputs_tfidf | TF_FULL_RICH_QUOTE_LOGREG_C3 | OK             | logreg              | full_rich_quote |                  |       nan |          |      nan |     42 |       nan |           nan | oof_acc             | 0.87524              |
| tfidf_experiments/outputs_tfidf | TF_FULL_RICH_REPLY_LOGREG_C3 | OK             | logreg              | full_rich_reply |                  |       nan |          |      nan |     42 |       nan |           nan | oof_acc             | 0.89168              |
| tfidf_experiments/outputs_tfidf | TF_FULL_RICH_SGD_LOGLOSS     | CONFIGURED     | sgd_logloss         | full_rich       |                  |       nan |          |      nan |     42 |       nan |           nan |                     |                      |
| tfidf_experiments/outputs_tfidf | TF_FULL_TEXT_LOGREG_C4       | OK             | logreg              | full_text       |                  |       nan |          |      nan |     42 |       nan |           nan | oof_acc             | 0.65998              |



## Reading notes

- `transformer_v0_single_sequence`: first Cardiff Twitter-XLM-R models (and other encoders), text concatenated into one sequence, simple hand-made metadata.

- `transformer_notebook_sweep`: notebook-style models with `text_pair`, CLS pooling, class weights, separate encoder/head learning rates.

- `transformer_priority_X`: priority variants around T1/T4 (length, seed, dropout, freeze).

- `transformer_Y`: Y wave with V2 metadata, then more flexible fusion/heads, Y26 seeds, and `split_full`.

- `tabular_metadata`: metadata-only LogReg/CatBoost/LightGBM, V2/V3 feature sets.

- `stacking`: stacking LogReg on tabular OOF predictions, sometimes blended with deep models afterwards.

- `tfidf_linear`: word+char TF-IDF models on text/bio/location/source/domain.

## Public Kaggle submissions

Built from two exports of the Kaggle submissions API: one covering the recent submissions and one adding the older ones.

- Total merged entries: **86**.
- Statuses: **COMPLETE=85**, **ERROR=1**.
- Period covered: **2026-05-14 14:24:20 UTC → 2026-05-21 06:05:14 UTC**.
- Best public score observed: **0.844**.

### Submissions at the best public score

|   public_score | details               | title          | submission_family   | date_submitted           | status   |
|---------------:|:----------------------|:---------------|:--------------------|:-------------------------|:---------|
|          0.844 | E_cbagg70_deep30      | submission.csv | blend_tabular_deep  | 2026-05-21T03:30:13.973Z | COMPLETE |
|          0.844 | E_cbagg40_deep60      | submission.csv | blend_tabular_deep  | 2026-05-21T03:27:02.207Z | COMPLETE |
|          0.844 | E_cbsafe_deep_equal_5 | submission.csv | blend_tabular_deep  | 2026-05-21T03:24:33.657Z | COMPLETE |
|          0.844 | E_cbagg_deep_equal_5  | submission.csv | blend_tabular_deep  | 2026-05-21T03:24:16.140Z | COMPLETE |

### Best submissions by public score

|   public_score | details                       | title          | submission_family   | date_submitted           | status   |
|---------------:|:------------------------------|:---------------|:--------------------|:-------------------------|:---------|
|          0.844 | E_cbagg70_deep30              | submission.csv | blend_tabular_deep  | 2026-05-21T03:30:13.973Z | COMPLETE |
|          0.844 | E_cbagg40_deep60              | submission.csv | blend_tabular_deep  | 2026-05-21T03:27:02.207Z | COMPLETE |
|          0.844 | E_cbsafe_deep_equal_5         | submission.csv | blend_tabular_deep  | 2026-05-21T03:24:33.657Z | COMPLETE |
|          0.844 | E_cbagg_deep_equal_5          | submission.csv | blend_tabular_deep  | 2026-05-21T03:24:16.140Z | COMPLETE |
|          0.843 | S_cb_safe_aggr_logreg_deep50  | submission.csv | stacking            | 2026-05-21T06:04:59.807Z | COMPLETE |
|          0.843 | E_cbagg30_deep70              | submission.csv | blend_tabular_deep  | 2026-05-21T03:26:43.727Z | COMPLETE |
|          0.842 | S_tab_all_logreg_deep60_5     | submission.csv | stacking            | 2026-05-21T06:05:14.387Z | COMPLETE |
|          0.842 | E_y26_y11_y17_equal           | submission.csv | deep_ensemble       | 2026-05-19T13:51:57.193Z | COMPLETE |
|          0.841 | TAB_CB_v3_aggressive_depth6   | submission.csv | tabular_metadata    | 2026-05-21T03:16:27.103Z | COMPLETE |
|          0.84  | S_tab_all_logreg_deep50_5     | submission.csv | stacking            | 2026-05-21T06:04:05.037Z | COMPLETE |
|          0.84  | TAB_CB_v3_safe_depth6         | submission.csv | tabular_metadata    | 2026-05-21T03:16:03.570Z | COMPLETE |
|          0.84  | TAB_CB_v3_safe_depth8_reg_5   | submission.csv | tabular_metadata    | 2026-05-21T03:15:33.997Z | COMPLETE |
|          0.84  | E_y26seeds_70_y11_15_y17_15   | submission.csv | deep_ensemble       | 2026-05-20T10:34:55.547Z | COMPLETE |
|          0.84  | E_y26_seeds_y11_y17_equal     | submission.csv | deep_ensemble       | 2026-05-20T10:34:39.847Z | COMPLETE |
|          0.84  | E_y26_all_seeds_equal         | submission.csv | deep_ensemble       | 2026-05-20T10:34:16.683Z | COMPLETE |
|          0.84  | E_y26_50_y11_20_y17_20_y32_10 | submission.csv | deep_ensemble       | 2026-05-20T02:01:34.393Z | COMPLETE |
|          0.84  | E_y26_50_y11_25_y17_25        | submission.csv | deep_ensemble       | 2026-05-20T02:01:02.137Z | COMPLETE |
|          0.84  | E_y26_60_y11_20_y17_20        | submission.csv | deep_ensemble       | 2026-05-20T02:00:36.013Z | COMPLETE |
|          0.84  | E_y26_y11_50_50               | submission.csv | deep_ensemble       | 2026-05-19T13:51:28.757Z | COMPLETE |
|          0.84  | E_y26_y17_50_50               | submission.csv | deep_ensemble       | 2026-05-19T13:50:12.810Z | COMPLETE |
|          0.839 | TAB_LGBM_v3_aggressive        | submission.csv | tabular_metadata    | 2026-05-21T03:17:01.613Z | COMPLETE |
|          0.839 | Y261_seed12                   | submission.csv | transformer_Y       | 2026-05-20T10:35:30.547Z | COMPLETE |
|          0.839 | Y26_4                         | submission.csv | transformer_Y       | 2026-05-19T13:22:27.057Z | COMPLETE |
|          0.837 | Y26_seed12_full               | submission.csv | transformer_Y       | 2026-05-20T14:28:07.660Z | COMPLETE |
|          0.837 | Y34_4                         | submission.csv | transformer_Y       | 2026-05-20T01:49:16.283Z | COMPLETE |
|          0.837 | Y33_4                         | submission.csv | transformer_Y       | 2026-05-20T01:48:40.527Z | COMPLETE |
|          0.837 | Y32_4                         | submission.csv | transformer_Y       | 2026-05-20T01:47:42.260Z | COMPLETE |
|          0.837 | Y22_4                         | submission.csv | transformer_Y       | 2026-05-19T13:38:19.990Z | COMPLETE |
|          0.837 | Y11_4                         | submission.csv | transformer_Y       | 2026-05-19T01:25:30.707Z | COMPLETE |
|          0.837 | Y17_4                         | submission.csv | transformer_Y       | 2026-05-19T01:14:50.047Z | COMPLETE |

### Summary by submission family

| submission_family              |   n_submissions |   best_public_score |   mean_public_score |   min_public_score |
|:-------------------------------|----------------:|--------------------:|--------------------:|-------------------:|
| blend_tabular_deep             |               5 |               0.844 |            0.8438   |              0.843 |
| stacking                       |               3 |               0.843 |            0.841667 |              0.84  |
| deep_ensemble                  |              10 |               0.842 |            0.8399   |              0.837 |
| tabular_metadata               |               6 |               0.841 |            0.830667 |              0.811 |
| transformer_Y                  |              23 |               0.839 |            0.821087 |              0.693 |
| transformer_X                  |              14 |               0.837 |            0.832    |              0.819 |
| transformer_notebook_sweep     |              10 |               0.836 |            0.8108   |              0.792 |
| transformer_v0_single_sequence |              12 |               0.81  |            0.786417 |              0.768 |
| tfidf_linear                   |               1 |               0.662 |            0.662    |              0.662 |
| dummy                          |               1 |               0.534 |            0.534    |              0.534 |

### Short interpretation

- The best public scores are still the **simple CatBoost/deep blends**, at `0.844`: `E_cbagg70_deep30`, `E_cbagg40_deep60`, `E_cbsafe_deep_equal_5`, `E_cbagg_deep_equal_5`.
- The older submissions show the progression: the first single-sequence Transformers plateaued around `0.80`, then the notebook-style T1–T4 and X variants climbed to `0.834–0.837`, before the Y models and the ensembles.
- The best pure deep model/ensemble is `E_y26_y11_y17_equal` at `0.842`; tabular models alone reach `0.841`; the gain to `0.844` comes from combining CatBoost and deep models.
- The submitted stacking does not beat the simple blend: it reaches `0.840–0.843` depending on the variant.
- The very first baselines, `dummy` and the initial TF-IDF/logistic regression, were very low (`0.534` and `0.662`), which confirmed that the first features/pipelines were not enough.
- One entry failed because a three-column `probabilities.csv` was submitted instead of a two-column `submission.csv`.

### All listed submissions

| date_submitted           | public_score   | details                       | title                                              | submission_family              | status   | processing_details                            |
|:-------------------------|:---------------|:------------------------------|:---------------------------------------------------|:-------------------------------|:---------|:----------------------------------------------|
| 2026-05-21T06:05:14.387Z | 0.842          | S_tab_all_logreg_deep60_5     | submission.csv                                     | stacking                       | COMPLETE |                                               |
| 2026-05-21T06:04:59.807Z | 0.843          | S_cb_safe_aggr_logreg_deep50  | submission.csv                                     | stacking                       | COMPLETE |                                               |
| 2026-05-21T06:04:05.037Z | 0.840          | S_tab_all_logreg_deep50_5     | submission.csv                                     | stacking                       | COMPLETE |                                               |
| 2026-05-21T03:30:13.973Z | 0.844          | E_cbagg70_deep30              | submission.csv                                     | blend_tabular_deep             | COMPLETE |                                               |
| 2026-05-21T03:27:02.207Z | 0.844          | E_cbagg40_deep60              | submission.csv                                     | blend_tabular_deep             | COMPLETE |                                               |
| 2026-05-21T03:26:43.727Z | 0.843          | E_cbagg30_deep70              | submission.csv                                     | blend_tabular_deep             | COMPLETE |                                               |
| 2026-05-21T03:24:33.657Z | 0.844          | E_cbsafe_deep_equal_5         | submission.csv                                     | blend_tabular_deep             | COMPLETE |                                               |
| 2026-05-21T03:24:16.140Z | 0.844          | E_cbagg_deep_equal_5          | submission.csv                                     | blend_tabular_deep             | COMPLETE |                                               |
| 2026-05-21T03:17:01.613Z | 0.839          | TAB_LGBM_v3_aggressive        | submission.csv                                     | tabular_metadata               | COMPLETE |                                               |
| 2026-05-21T03:16:27.103Z | 0.841          | TAB_CB_v3_aggressive_depth6   | submission.csv                                     | tabular_metadata               | COMPLETE |                                               |
| 2026-05-21T03:16:03.570Z | 0.840          | TAB_CB_v3_safe_depth6         | submission.csv                                     | tabular_metadata               | COMPLETE |                                               |
| 2026-05-21T03:15:33.997Z | 0.840          | TAB_CB_v3_safe_depth8_reg_5   | submission.csv                                     | tabular_metadata               | COMPLETE |                                               |
| 2026-05-20T14:28:07.660Z | 0.837          | Y26_seed12_full               | submission.csv                                     | transformer_Y                  | COMPLETE |                                               |
| 2026-05-20T10:35:30.547Z | 0.839          | Y261_seed12                   | submission.csv                                     | transformer_Y                  | COMPLETE |                                               |
| 2026-05-20T10:34:55.547Z | 0.840          | E_y26seeds_70_y11_15_y17_15   | submission.csv                                     | deep_ensemble                  | COMPLETE |                                               |
| 2026-05-20T10:34:39.847Z | 0.840          | E_y26_seeds_y11_y17_equal     | submission.csv                                     | deep_ensemble                  | COMPLETE |                                               |
| 2026-05-20T10:34:16.683Z | 0.840          | E_y26_all_seeds_equal         | submission.csv                                     | deep_ensemble                  | COMPLETE |                                               |
| 2026-05-20T08:37:09.873Z | 0.813          |                               | lightgbm_advanced_submission.csv                   | tabular_metadata               | COMPLETE |                                               |
| 2026-05-20T02:01:34.393Z | 0.840          | E_y26_50_y11_20_y17_20_y32_10 | submission.csv                                     | deep_ensemble                  | COMPLETE |                                               |
| 2026-05-20T02:01:02.137Z | 0.840          | E_y26_50_y11_25_y17_25        | submission.csv                                     | deep_ensemble                  | COMPLETE |                                               |
| 2026-05-20T02:00:36.013Z | 0.840          | E_y26_60_y11_20_y17_20        | submission.csv                                     | deep_ensemble                  | COMPLETE |                                               |
| 2026-05-20T01:49:16.283Z | 0.837          | Y34_4                         | submission.csv                                     | transformer_Y                  | COMPLETE |                                               |
| 2026-05-20T01:48:40.527Z | 0.837          | Y33_4                         | submission.csv                                     | transformer_Y                  | COMPLETE |                                               |
| 2026-05-20T01:48:26.783Z | 0.833          | Y30_4                         | submission.csv                                     | transformer_Y                  | COMPLETE |                                               |
| 2026-05-20T01:48:08.177Z | 0.835          | Y27_4                         | submission.csv                                     | transformer_Y                  | COMPLETE |                                               |
| 2026-05-20T01:47:42.260Z | 0.837          | Y32_4                         | submission.csv                                     | transformer_Y                  | COMPLETE |                                               |
| 2026-05-20T01:47:25.050Z | 0.835          | Y31_4                         | submission.csv                                     | transformer_Y                  | COMPLETE |                                               |
| 2026-05-19T13:51:57.193Z | 0.842          | E_y26_y11_y17_equal           | submission.csv                                     | deep_ensemble                  | COMPLETE |                                               |
| 2026-05-19T13:51:28.757Z | 0.840          | E_y26_y11_50_50               | submission.csv                                     | deep_ensemble                  | COMPLETE |                                               |
| 2026-05-19T13:50:12.810Z | 0.840          | E_y26_y17_50_50               | submission.csv                                     | deep_ensemble                  | COMPLETE |                                               |
| 2026-05-19T13:49:50.720Z |                | E_y26_y11_50_50               | probabilities.csv                                  | deep_ensemble                  | ERROR    | Invalid number of submission columns. Found 3 |
| 2026-05-19T13:38:19.990Z | 0.837          | Y22_4                         | submission.csv                                     | transformer_Y                  | COMPLETE |                                               |
| 2026-05-19T13:22:27.057Z | 0.839          | Y26_4                         | submission.csv                                     | transformer_Y                  | COMPLETE |                                               |
| 2026-05-19T01:40:46.723Z | 0.808          | Y15_4                         | submission.csv                                     | transformer_Y                  | COMPLETE |                                               |
| 2026-05-19T01:25:54.587Z | 0.699          | Y6_4                          | submission.csv                                     | transformer_Y                  | COMPLETE |                                               |
| 2026-05-19T01:25:42.147Z | 0.836          | Y12_4                         | submission.csv                                     | transformer_Y                  | COMPLETE |                                               |
| 2026-05-19T01:25:30.707Z | 0.837          | Y11_4                         | submission.csv                                     | transformer_Y                  | COMPLETE |                                               |
| 2026-05-19T01:16:08.080Z | 0.833          | Y7_4                          | submission.csv                                     | transformer_Y                  | COMPLETE |                                               |
| 2026-05-19T01:15:21.227Z | 0.832          | Y4_4                          | submission.csv                                     | transformer_Y                  | COMPLETE |                                               |
| 2026-05-19T01:15:09.947Z | 0.835          | Y14_4                         | submission.csv                                     | transformer_Y                  | COMPLETE |                                               |
| 2026-05-19T01:14:50.047Z | 0.837          | Y17_4                         | submission.csv                                     | transformer_Y                  | COMPLETE |                                               |
| 2026-05-19T01:14:37.020Z | 0.831          | Y19_4                         | submission.csv                                     | transformer_Y                  | COMPLETE |                                               |
| 2026-05-18T14:09:57.693Z | 0.693          | Y1_4                          | submission.csv                                     | transformer_Y                  | COMPLETE |                                               |
| 2026-05-18T14:09:43.307Z | 0.830          | Y5_4                          | submission.csv                                     | transformer_Y                  | COMPLETE |                                               |
| 2026-05-18T14:07:14.420Z | 0.830          | Y3_4                          | submission.csv                                     | transformer_Y                  | COMPLETE |                                               |
| 2026-05-18T14:06:21.420Z | 0.818          | Y2_4                          | submission.csv                                     | transformer_Y                  | COMPLETE |                                               |
| 2026-05-18T13:55:25.880Z | 0.832          | X12_3                         | submission.csv                                     | transformer_X                  | COMPLETE |                                               |
| 2026-05-18T13:55:15.370Z | 0.834          | X6_3                          | submission.csv                                     | transformer_X                  | COMPLETE |                                               |
| 2026-05-18T13:54:51.587Z | 0.832          | X8_3                          | submission.csv                                     | transformer_X                  | COMPLETE |                                               |
| 2026-05-18T03:53:50.860Z | 0.837          | ensemble1_3                   | ensemble_X1_X2_X3_X5_X13_submission.csv            | deep_ensemble                  | COMPLETE |                                               |
| 2026-05-18T03:42:52.850Z | 0.833          | X11_3                         | submission.csv                                     | transformer_X                  | COMPLETE |                                               |
| 2026-05-18T03:42:42.310Z | 0.836          | X5_3                          | submission.csv                                     | transformer_X                  | COMPLETE |                                               |
| 2026-05-18T03:42:28.387Z | 0.835          | X2_3                          | submission.csv                                     | transformer_X                  | COMPLETE |                                               |
| 2026-05-18T02:33:59.740Z | 0.821          | X9_3                          | submission.csv                                     | transformer_X                  | COMPLETE |                                               |
| 2026-05-18T02:33:37.077Z | 0.832          | X4_3                          | submission.csv                                     | transformer_X                  | COMPLETE |                                               |
| 2026-05-18T02:32:15.843Z | 0.832          | X14_3                         | submission.csv                                     | transformer_X                  | COMPLETE |                                               |
| 2026-05-18T02:31:32.663Z | 0.835          | X1_3                          | submission.csv                                     | transformer_X                  | COMPLETE |                                               |
| 2026-05-17T14:49:30.203Z | 0.835          | X7_3                          | submission.csv                                     | transformer_X                  | COMPLETE |                                               |
| 2026-05-17T14:48:52.927Z | 0.819          | X10_3                         | submission.csv                                     | transformer_X                  | COMPLETE |                                               |
| 2026-05-17T14:48:37.190Z | 0.835          | X3_3                          | submission.csv                                     | transformer_X                  | COMPLETE |                                               |
| 2026-05-17T14:47:40.293Z | 0.837          | X13_3                         | submission.csv                                     | transformer_X                  | COMPLETE |                                               |
| 2026-05-17T06:24:53.983Z | 0.811          |                               | rf_geometric_submission.csv                        | tabular_metadata               | COMPLETE |                                               |
| 2026-05-17T05:05:44.597Z | 0.815          | H1_2                          | submission.csv                                     | transformer_notebook_sweep     | COMPLETE |                                               |
| 2026-05-17T02:44:20.530Z | 0.804          | P2_2                          | submission.csv                                     | transformer_notebook_sweep     | COMPLETE |                                               |
| 2026-05-17T02:43:42.650Z | 0.803          | P1_2                          | submission.csv                                     | transformer_notebook_sweep     | COMPLETE |                                               |
| 2026-05-17T02:41:32.217Z | 0.799          | H2_2                          | submission.csv                                     | transformer_notebook_sweep     | COMPLETE |                                               |
| 2026-05-17T02:41:14.163Z | 0.834          | T4_2                          | submission.csv                                     | transformer_notebook_sweep     | COMPLETE |                                               |
| 2026-05-17T02:40:27.390Z | 0.792          | T2_2                          | submission.csv                                     | transformer_notebook_sweep     | COMPLETE |                                               |
| 2026-05-17T02:40:14.277Z | 0.836          | T1_2                          | submission.csv                                     | transformer_notebook_sweep     | COMPLETE |                                               |
| 2026-05-17T02:36:04.060Z | 0.834          | N2_2                          | submission.csv                                     | transformer_notebook_sweep     | COMPLETE |                                               |
| 2026-05-17T02:35:49.830Z | 0.793          | N1_2                          | submission.csv                                     | transformer_notebook_sweep     | COMPLETE |                                               |
| 2026-05-17T02:15:52.893Z | 0.775          | E1                            | submission.csv                                     | transformer_v0_single_sequence | COMPLETE |                                               |
| 2026-05-16T15:42:34.690Z | 0.798          | 2_N0                          | submission.csv                                     | transformer_notebook_sweep     | COMPLETE |                                               |
| 2026-05-16T15:35:06.763Z | 0.773          | D3                            | submission.csv                                     | transformer_v0_single_sequence | COMPLETE |                                               |
| 2026-05-16T15:34:52.570Z | 0.779          | D2                            | submission.csv                                     | transformer_v0_single_sequence | COMPLETE |                                               |
| 2026-05-16T15:34:38.390Z | 0.780          | D1                            | submission.csv                                     | transformer_v0_single_sequence | COMPLETE |                                               |
| 2026-05-16T15:34:22.387Z | 0.772          | C5                            | submission.csv                                     | transformer_v0_single_sequence | COMPLETE |                                               |
| 2026-05-16T15:33:59.917Z | 0.769          | C4                            | submission.csv                                     | transformer_v0_single_sequence | COMPLETE |                                               |
| 2026-05-16T15:33:46.027Z | 0.768          | C2                            | submission.csv                                     | transformer_v0_single_sequence | COMPLETE |                                               |
| 2026-05-16T10:45:00.553Z | 0.804          | A4                            | submission.csv                                     | transformer_v0_single_sequence | COMPLETE |                                               |
| 2026-05-16T10:43:43.397Z | 0.802          | A3                            | submission.csv                                     | transformer_v0_single_sequence | COMPLETE |                                               |
| 2026-05-16T10:42:33.197Z | 0.803          | A2                            | submission.csv                                     | transformer_v0_single_sequence | COMPLETE |                                               |
| 2026-05-16T10:35:07.820Z | 0.802          | A1                            | submission.csv                                     | transformer_v0_single_sequence | COMPLETE |                                               |
| 2026-05-16T07:04:39.397Z | 0.810          |                               | submission_transformer_meta.csv                    | transformer_v0_single_sequence | COMPLETE |                                               |
| 2026-05-16T04:46:50.267Z | 0.662          | logistic regression ++        | logistic_regression_20000_features_and_char_wb.csv | tfidf_linear                   | COMPLETE |                                               |
| 2026-05-14T14:24:20.093Z | 0.534          |                               | dummy.csv                                          | dummy                          | COMPLETE |                                               |
