# First FI-2010 Knowledge-Distilled Student

Status: **completed**

## Scope and controls

The frozen Teacher A is seed 123, epoch 8. Student training used only the CF2 training matrix and the exact audited Teacher A train/validation endpoints. Validation labels were used for evaluation and checkpoint selection only; they were not passed to the training loss. CF2 test data was not accessed.
The target source row is 145, but its horizon mapping remains unresolved. Candidate segment starts are inferred and are not verified stock/day boundaries. The validation partition remains exploratory and is not day-aware validation.

## Architecture and size

Teacher A: existing CNN-LSTM, 369,699 parameters. Student: compact CNN-LSTM with channels (16, 32), one 64-unit LSTM layer, and 59,923 parameters.
Parameter ratio (Student/Teacher): 0.1621; parameter reduction: 83.8%. Model weight bytes are measured from float32 parameter tensors; serialized checkpoint sizes are recorded in `model_sizes.json`.

## Validation comparison

| Metric | Teacher A | Student | Student − Teacher |
| --- | ---: | ---: | ---: |
| Accuracy | 0.586941 | 0.408139 | -0.178802 |
| Macro-F1 | 0.426841 | 0.338484 | -0.088357 |
| Weighted F1 | 0.537181 | 0.406072 | -0.131109 |
| Up recall | 0.128173 | 0.074923 | -0.053251 |
| Stationary recall | 0.847604 | 0.415285 | -0.432319 |
| Down recall | 0.316017 | 0.745588 | +0.429570 |
| Parameter count | 369,699 | 59,923 | -309,776 |

Macro-F1 retention relative to Teacher A: **79.3%**.

## Distillation and run artifacts

Temperature T=4.0; alpha=0.8. The implementation uses `KLDivLoss(log_softmax(student/T), softmax(teacher/T), reduction='batchmean')`, multiplied by `(1-alpha) * T^2`, plus `alpha * CrossEntropyLoss(student, training_labels)`. Teacher inference is in eval mode under inference mode, and the Teacher state is checked bitwise before and after training.
Best epoch: 19; epochs completed: 24; training duration: 329.73 s. Best checkpoint: `LOCAL_PROJECT_PATH (private path omitted)`.
See `configuration.json`, `training_history.csv`, `validation_outputs.npz`, `classification_report.json`, `confusion_matrix.csv`, `student_metrics.json`, `teacher_metrics.json`, `comparison.json`, and `model_sizes.json` for traceable results.

No inference speedup is claimed; ONNX and C++ benchmarking are out of scope for this experiment.
