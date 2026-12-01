# Guide to `results/tables/`

Every file here is written directly by the notebook. None is hand-edited. Confusion
matrices are emitted only after an assertion that row marginals equal the observed class
supports, which makes an internally inconsistent matrix impossible.

File names follow the numbering of the working draft and no longer match the numbering of
the submitted manuscript. The middle column below is the authoritative mapping. Manuscript
sections are cited in the IEEE style used in the paper: `IV-D1` is Section IV, subsection
D, sub-subsection 1.

## Tables reproduced in the manuscript

| File | Manuscript | Contents |
|---|---|---|
| `table1_dataset_composition.csv` | **Table II** | Class counts and percentages after cleaning (n = 150,000) |
| `table3_performance_protocolA.csv` | **Table IV**, seed-42 rows | Headline metrics for five classifiers under the random stratified split |
| `table3b_cn2.csv` | **Table IV**, CN2 row | CN2 rule induction, run separately on a 25,000-flow subsample |
| `table3_multiseed.csv` | **Table IV**, five-seed rows | Mean ± SD over seeds 42, 7, 2024, 1337, 31415 |
| `table3c_multiseed_raw.csv` | **Table IV** (source) | Per-seed values behind the five-seed rows |
| `table4_perclass_XGBoost.csv` | **Table V** | Per-class precision, recall, F1 and support for the best model |
| `table4c_perclass_error_floor.csv` | **Table VI** | Class contention in ambiguous groups and recall under the accuracy-optimal rule |
| `table5_protocol_and_leakage_comparison.csv` | **Table VII** | All protocols and ablations in one table |
| `table6b_leakage_multiseed.csv` | **Table VIII** | The timestamp ablation across three seeds — the paper's principal measurement |
| `table6b_leakage_multiseed_raw.csv` | **Table VIII** (source) | Per-seed values behind it |
| `table9_topk_ablation.csv` | **Table IX** | Performance and cost as a function of the number of attributes |
| `table10_calibration.csv` | **Table X** | Brier score, expected calibration error and log-loss |
| `table12b_adversarial_robustness_relative.csv` | **Table XI** | Perturbation as a relative inflation of each flow's own values |
| `table11_computational_profile.csv` | **Table XII** | Single-flow latency, batch sweep, model size, training time |

Tables I and III of the manuscript have no CSV counterpart: Table I summarises the prior
literature and Table III lists model hyperparameters.

## Tables cited in the text but not reproduced as manuscript tables

| File | Manuscript | Contents |
|---|---|---|
| `table2_dropped_features.csv` | §III-D | The 17 excluded attributes with the reason for each: leakage, zero variance, or exact duplicate |
| `table4b_label_ambiguity.csv` | §IV-C | Count of identical feature vectors carrying contradictory labels |
| `table4d_perclass_wilson_ci.csv` | §IV-B | Wilson 95% intervals on per-class recall |
| `table5b_contention_exchange_rate.csv` | §IV-C | False positives incurred per instance recovered, per class |
| `table5c_timestamp_leakage.csv` | §IV-D1 | Single-seed timestamp ablation |
| `table5b_unseen_attack_detection.csv` | §IV-D3 | Protocol C, binary, attack families absent from training |
| `table6c_protocolC_multiseed.csv` | §IV-D3 | Protocol C across three seeds |
| `table6c_protocolC_multiseed_raw.csv` | §IV-D3 | Per-seed values behind it |
| `table6_statistical_tests.csv` | §IV-E | McNemar's test against the best model, Holm-corrected |
| `table7_5x2cv_ttest.csv` | §IV-E | 5×2cv paired *t*-test between algorithm pairs, Holm-corrected |
| `table8_feature_importance.csv` | §IV-F | Impurity, mutual information and permutation importance with stated units |
| `table8b_importance_validation_ranked.csv` | §IV-G | The validation-derived ranking that drives the subset ablation |
| `table7b_subset_multiseed.csv` | §IV-G | Ten attributes against sixty-two across three seeds; reported in the text as +0.0129 ± 0.0041 macro-F1 |
| `table7b_subset_multiseed_raw.csv` | §IV-G | Per-seed values behind it |
| `confusion_*_protocolA.csv` | §IV-B, Fig. 2 | Per-model confusion matrices, rows = actual, columns = predicted, with support and per-class recall and precision margins |
| `confusion_*_protocolB.csv` | §IV-D2 | The same under the within-class temporal split |

## Retained but not reported

| File | Why it is here |
|---|---|
| `table12_adversarial_robustness.csv`, `table12_adversarial_robustness_sd_units.csv` | Perturbation scaled by the global standard deviation of each attribute. Not defensible on heavy-tailed attributes — 0.05 SD exceeds the median flow's value many times over — and it gives qualitatively different conclusions from the relative parameterisation. Retained so the discrepancy noted in §IV-I can be checked rather than taken on trust. |
| `confusion_CN2_protocolA.csv` | Duplicate of `confusion_CN2_Rule_Induction_protocolA.csv` under the earlier model label. |
