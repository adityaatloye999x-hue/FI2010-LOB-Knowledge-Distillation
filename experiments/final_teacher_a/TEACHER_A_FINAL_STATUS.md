# Final Teacher A Optimization Status

**Status:** complete. The approved seeds 42, 123, and 2026 finished on the Colab Tesla T4. Persistent run status lists all three seeds as completed, and each seed folder has best, final, and latest checkpoints plus training history, validation outputs, classification report, confusion matrix, class distribution, and training curves.

**Drive run:** `/content/drive/MyDrive/FI2010_Research_ColabSource_93c26cfc/experiments/results/final_teacher_a_optimization_colab_20261215T050816Z`

## Three-seed results

Standard deviations below are population SDs (`ddof=0`). Validation loss is from each selected best checkpoint. Durations are the saved per-seed training durations.

| Seed | Best epoch / epochs | Validation macro-F1 | Accuracy | Weighted F1 | Validation loss | Training duration | Best checkpoint |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 42 | 4 / 9 | 0.410597 | 0.585611 | 0.526212 | 1.033350 | 4,414.44 s (1:13:34) | `seed_42/best_checkpoint.pt` |
| 123 | 8 / 13 | **0.426873** | 0.587007 | 0.537238 | 0.951551 | 6,436.39 s (1:47:16) | `seed_123/best_checkpoint.pt` |
| 2026 | 4 / 9 | 0.421350 | **0.606357** | **0.539719** | 0.978345 | 4,443.68 s (1:14:04) | `seed_2026/best_checkpoint.pt` |
| **Mean ± population SD** |  | **0.419607 ± 0.006758** | **0.592992 ± 0.009468** | **0.534390 ± 0.005870** | **0.987749 ± 0.034050** | **5,098.17 ± 946.34 s** |  |

## Class-wise validation performance

| Seed | Class | Precision | Recall | F1 |
| ---: | --- | ---: | ---: | ---: |
| 42 | Down | 0.401611 | 0.348651 | 0.373262 |
| 42 | Stationary | 0.624325 | 0.852828 | 0.720902 |
| 42 | Up | 0.620347 | 0.077399 | 0.137627 |
| 123 | Down | 0.393613 | 0.316017 | 0.350573 |
| 123 | Stationary | 0.627891 | 0.847717 | 0.721430 |
| 123 | Up | 0.560217 | 0.128173 | 0.208617 |
| 2026 | Down | 0.470621 | 0.285381 | 0.355307 |
| 2026 | Stationary | 0.624283 | 0.902112 | 0.737913 |
| 2026 | Up | 0.645030 | 0.098452 | 0.170830 |
| Mean ± population SD | Down | 0.421948 ± 0.034571 | 0.316683 ± 0.025834 | 0.359714 ± 0.009773 |
| Mean ± population SD | Stationary | 0.625500 ± 0.001691 | 0.867552 ± 0.024526 | 0.726748 ± 0.007897 |
| Mean ± population SD | Up | 0.608531 ± 0.035619 | 0.101342 ± 0.020829 | 0.172358 ± 0.029001 |

Confusion matrices use actual classes as rows and predicted classes as columns, in `Down, Stationary, Up` order.

- Seed 42: `[[250, 2610, 370], [106, 7510, 1190], [47, 1909, 1047]]`
- Seed 123: `[[414, 2473, 343], [222, 7465, 1119], [103, 1951, 949]]`
- Seed 2026: `[[318, 2682, 230], [128, 7944, 734], [47, 2099, 857]]`

## Stability and limitations

- Stationary precision is very stable (0.6243–0.6279), and stationary F1 ranges from 0.7209 to 0.7379. The models favor Stationary: it is 58.6% of validation labels but 79.0%, 80.0%, and 84.6% of predictions for seeds 123, 42, and 2026 respectively. Up recall remains low at 0.0774–0.1282; Up is predicted for only 2.7%–4.9% of validation samples despite being 21.5% of labels.
- Saved train-minus-validation macro-F1 gaps at the selected epochs are 0.033456 (seed 42), 0.164530 (seed 123), and 0.044849 (seed 2026). Seed 123 shows the clearest overfitting gap; its best validation checkpoint is still selected by the approved validation macro-F1 rule.
- This is validation performance on one shared exploratory partition (61,780 training and 15,039 validation sequences). Candidate segment boundaries are inferred and are not verified stock/day boundaries. Target row 145 was used, but its prediction-horizon mapping is unresolved. These results do not establish day-aware validation or test-set performance.
- CF2 test data was not accessed; the parent run status, each seed metric record, and the freeze manifest record `cf2_test_data_accessed: false`.

## Frozen Teacher A

Selected **seed 123, epoch 8** because its validation macro-F1 (0.426873) is the highest among the three approved seeds. Its validation loss is also the lowest (0.951551). This selection is based only on the approved validation criterion and should be interpreted in light of the shared exploratory split and class bias.

Frozen Drive directory:

`/content/drive/MyDrive/FI2010_Research_ColabSource_93c26cfc/experiments/results/final_teacher_a_optimization_colab_20261215T050816Z/frozen_teacher_a_seed123_epoch8`

It contains `teacher_a_best_checkpoint.pt`, `architecture_config.json`, `training_config.json`, the full `configuration.json`, `seed_metrics.json`, `classification_report.json`, and `freeze_manifest.json`. The frozen checkpoint SHA-256 is `97494e7c65fc3205b8b887ce86f6936262aa9ecd660673fe8aa0450d9cce659e`, and it matches the source checkpoint. Dataset SHA-256: `a00007ead37685a33349d3914ed3f652bc5ccc6706aa46677795643825445805`. Trainer source SHA-256: `93c26cfc8eb3e696a4d5a6317c2730e157c04b493f19eb5e9bd666695a6d945e`.

Per-seed `training_history.csv` and `training_curves.png`, `seed_comparison.json`, `metrics_summary.csv`, and `final_report.md` remain in the existing run directory. Completed seed 42 and 123 artifacts were reused without overwrite. Seed 2026's checkpoint and history files advanced in place as training resumed; its original partial state was not deleted.

## Recovery note and next step

The saved seed 2026 checkpoint was at epoch 3. The original trainer skipped completed seeds 42 and 123, then failed because loading the checkpoint with `map_location="cuda"` moved a CPU RNG byte tensor to CUDA. A runtime-only adapter copied the saved RNG byte tensors back to CPU before the unchanged trainer restored them. Seed 2026 then resumed at epoch 4 and stopped at epoch 9 under the approved early-stopping rule. No trainer source, architecture, hyperparameter, or data split was changed. Temporary unsaved Colab edits were discarded by reloading the saved notebook; the local corrected notebook remains intact.

**Next step:** review and approve this frozen Teacher A. Before Student training, define and record distillation temperature and ground-truth/teacher-loss weight; then verify the frozen checkpoint hash and generate teacher logits for the training partition only. Keep the validation split unchanged and CF2 test data untouched until final evaluation. No Student training was started.
