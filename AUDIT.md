# Repository audit

Reviewed source commit f616b1f504730a6a3d9a8ab09ae4bfd4db105232 and the supplied archive (matching README and file inventory).

| Finding | Correction |
|---|---|
| VADER scores used as predictors of labels derived from VADER | Text-only supervised model using mapped source annotations |
| Hard-coded example accuracy chart and preferred accuracy ranges | Actual computed metrics and majority baseline |
| Original sentiment labels discarded | Preserve original emotions and explicitly map supported labels |
| Repeated texts and expanded dataset uncertainty | Separate datasets, deduplicate exact text before splitting, report quality |
| Malformed timestamps | Coerce and count invalid dates; exclude from time aggregation |
| No reproducible setup or tests | Requirements, CLI, regression tests and run instructions |

## Initial execution

Original dataset: 732 raw rows, 709 retained post records, 706 distinct normalized texts, 351 unmapped retained emotions, zero invalid retained timestamps. Majority baseline macro F1 approximately 0.267; logistic regression macro F1 approximately 0.552.

Expanded dataset: 10,000 raw rows, 6,205 retained post records, 4,095 distinct normalized texts, 5,496 invalid retained timestamps, 3,060 unmapped retained emotions. Logistic regression macro F1 approximately 0.980; this is not trustworthy as independent generalization evidence because expansion provenance and near-duplicate overlap are unknown.

Both analyses ran successfully; automated tests cover duplicate removal, invalid timestamps, temporal counts and actual-dataset model evaluation.
