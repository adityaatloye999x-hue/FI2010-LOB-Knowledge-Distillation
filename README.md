# FI-2010 Limit Order Book Research

This repository contains a reproducible research pipeline for comparing prediction quality of a DeepLOB-style Teacher and compact Students on FI-2010, with knowledge distillation and model-only latency work planned as separate stages. Model inference latency is not equivalent to full trading-system latency.

## Verified research status

- **Teacher A:** the approved three-seed optimization completed on Colab T4. The selected checkpoint is seed 123, epoch 8, with validation macro-F1 0.426873, accuracy 0.587007, and weighted F1 0.537238. The three-seed mean validation macro-F1 was 0.419607 (population SD 0.006758). See [`experiments/final_teacher_a/TEACHER_A_FINAL_STATUS.md`](experiments/final_teacher_a/TEACHER_A_FINAL_STATUS.md).
- **Student S1:** completed using T=4, alpha=0.5, seed 42, and the saved Teacher A. The Student has 59,923 parameters (Teacher: 369,699), best validation macro-F1 0.350448, accuracy 0.417381, weighted F1 0.418062, and best epoch 11. See [`STUDENT_DISTILLATION_REPORT.md`](experiments/results/first_student_distillation/run_20261221T075601.178670Z/STUDENT_DISTILLATION_REPORT.md).
- **Controlled Student ablation:** S0-S4 are complete with seed 42; S1 was reused without retraining. All five conditions retain 59,923 Student parameters. The best validation macro-F1 is S3 (T=4, alpha=0.2): 0.385609 at epoch 14, accuracy 0.464526, weighted F1 0.463360. It improves macro-F1 by 0.035586 over supervised S0 and retains 90.33% of Teacher A's macro-F1. These are single-seed exploratory findings, not statistically robust estimates. See [`STUDENT_ABLATION_REPORT.md`](experiments/results/student_ablation/STUDENT_ABLATION_REPORT.md) and the comparison plots in the same folder.
- **ONNX deployment preparation:** Teacher A, S3 and supervised S0 were exported as FP32 opset-17 ONNX with dynamic batch-1 support. All graphs passed the ONNX checker and full exploratory validation equivalence checks; each achieved 100% class agreement and identical validation macro-F1/accuracy. No latency measurements have been made. See [`ONNX_DEPLOYMENT_REPORT.md`](experiments/deployment/ONNX_DEPLOYMENT_REPORT.md).
- **Baselines and loader:** the FI-2010 loader, explicit-segment chronological sequence API, tabular baseline pipeline, configuration, and tests are implemented. Baseline experiments have not been executed as part of this status.

The saved Teacher, Student, and S0 evaluation above is validation-only. CF2 test data has not been used by the Teacher and Student experiments. Do not interpret exploratory validation as official-test performance.

## Models and locked Student setup

Teacher A is the existing CNN-LSTM with 369,699 parameters. Student A uses the compact CNN-LSTM with convolution channels (16, 32), one 64-unit LSTM layer, and 59,923 parameters. The Student consumes 100 time steps and 40 input features. Its supervised and KD experiments share seed 42, the audited endpoint partition, AdamW (learning rate 0.0003, weight decay 0.0005), batch size 256, maximum 30 epochs, early-stopping patience 5, and chronological window order.

The completed S1 loss uses `alpha * CE + (1-alpha) * T^2 * KL`, with unweighted cross-entropy, T=4, alpha=0.5, and no scheduler. S0-S4 vary only the requested distillation settings. The frozen Teacher hash and cached training-logit endpoint/hash alignment were verified. Runtime records are saved per experiment; S0 used cuDNN disabled, S2-S4 used its enabled default, and the existing S1 run did not persist its environment. This runtime difference is documented as a comparison limitation.

## Dataset and research limitations

The source matrix has 149 rows: 144 input-feature rows and five target rows. Each column is one observation. Raw labels 1, 2, and 3 are encoded as 0, 1, and 2. The audited train matrix has 77,909 observations and SHA-256 `a00007ead37685a33349d3914ed3f652bc5ccc6706aa46677795643825445805`.

For Teacher A and Student work, target source row 145 was used; its mapping to a named prediction horizon is unresolved. The exploratory validation partition uses inferred candidate segment starts, not verified stock/day boundaries. No day-aware validation claim is made. Validation was used for checkpoint selection; no threshold tuning is performed. The Student ablation is a single-seed comparison and cannot support statistically robust claims. The supplied ZScore statistics provenance and exact feature ordering remain research metadata to document carefully.

## Reproducibility and artifact policy

See [`docs/reproducibility.md`](docs/reproducibility.md) for source hashes, saved settings, run commands, and artifact checks. Dataset files, virtual environments, caches, checkpoints, predictions, and temporary downloads are local-only and ignored by Git. Small source, configuration, metrics, and reports may be committed. Do not add CF2 test data, raw datasets, credentials, or incomplete checkpoints.

## Project layout

```text
baseline_pipeline/                Tabular baseline implementation
configs/                          Baseline configuration
docs/                             Dataset and reproducibility notes
experiments/final_teacher_a/      Teacher trainer and Colab notebook
experiments/results/first_student_distillation/
                                  Student trainer and completed S1 report
experiments/results/student_ablation/
                                  Resumable ablation runner and live local artifacts
experiments/deployment/            Teacher and Student ONNX exports and verification
scripts/                          Experiment entry points and GPU utilities
tests/                            Loader and baseline tests
```

## Next milestones

1. Review the frozen S3 Student and ONNX equivalence results, including the cuDNN runtime difference and unresolved validation partition and horizon limitations.
2. Proceed to C++ model-only inference benchmarks with recorded runtime, compiler, provider and batch settings.
3. Keep model inference latency distinct from feature preparation, data movement and complete trading-system latency.

