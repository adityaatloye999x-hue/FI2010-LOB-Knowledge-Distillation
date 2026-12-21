# FI-2010 Controlled Student Ablation

## Results

All results use one seed (42) and the same existing exploratory validation partition. These are single-seed exploratory findings, not statistically robust estimates.

| ID | T | Alpha | Parameters | Best epoch | Macro-F1 | Accuracy | Weighted F1 | Val CE | Duration (s) | Teacher macro-F1 retained | Macro-F1 vs S0 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| S0 | — | 1.0 | 59,923 | 13 | 0.350023 | 0.425893 | 0.422950 | 1.276073 | 26836.16 | 0.8200 | +0.000000 |
| S1 | 4.0 | 0.5 | 59,923 | 11 | 0.350448 | 0.417381 | 0.418062 | 1.143489 | 234.61 | 0.8210 | +0.000425 |
| S2 | 2.0 | 0.5 | 59,923 | 10 | 0.354225 | 0.417115 | 0.420305 | 1.150959 | 209.83 | 0.8298 | +0.004202 |
| S3 | 4.0 | 0.2 | 59,923 | 14 | 0.385609 | 0.464526 | 0.463360 | 1.067632 | 265.53 | 0.9033 | +0.035586 |
| S4 | 4.0 | 0.8 | 59,923 | 19 | 0.338484 | 0.408139 | 0.406072 | 1.181991 | 329.73 | 0.7929 | -0.011539 |

## Class-wise validation metrics

Precision, recall, and F1 (class order Up, Stationary, Down):

- **S0**: Up P/R/F1=0.5607/0.0830/0.1446; Stationary P/R/F1=0.6649/0.4647/0.5471; Down P/R/F1=0.2432/0.6810/0.3585
- **S1**: Up P/R/F1=0.5076/0.0926/0.1566; Stationary P/R/F1=0.6908/0.4342/0.5333; Down P/R/F1=0.2416/0.7173/0.3615
- **S2**: Up P/R/F1=0.4487/0.1056/0.1709; Stationary P/R/F1=0.6870/0.4349/0.5326; Down P/R/F1=0.2415/0.7000/0.3591
- **S3**: Up P/R/F1=0.5400/0.1149/0.1894; Stationary P/R/F1=0.6788/0.5293/0.5948; Down P/R/F1=0.2611/0.6507/0.3726
- **S4**: Up P/R/F1=0.6302/0.0749/0.1339; Stationary P/R/F1=0.7012/0.4153/0.5216; Down P/R/F1=0.2372/0.7456/0.3599

## Selection

The highest validation macro-F1 is **S3** (0.385609, epoch 14). This is a provisional single-seed checkpoint candidate; it does not establish generalization across seeds.

## Stationary prediction share

Shares below are computed directly from each saved validation confusion matrix:

- **S0**: predicted Stationary 40.92%; actual Stationary 58.55%.
- **S1**: predicted Stationary 36.81%; actual Stationary 58.55%.
- **S2**: predicted Stationary 37.07%; actual Stationary 58.55%.
- **S3**: predicted Stationary 45.66%; actual Stationary 58.55%.
- **S4**: predicted Stationary 34.68%; actual Stationary 58.55%.

## Overfitting signal

Training-minus-validation macro-F1 gaps at each selected epoch are descriptive only:

- **S0**: +0.1789 training-minus-validation macro-F1 at its selected epoch.
- **S1**: +0.0834 training-minus-validation macro-F1 at its selected epoch.
- **S2**: +0.0668 training-minus-validation macro-F1 at its selected epoch.
- **S3**: +0.0335 training-minus-validation macro-F1 at its selected epoch.
- **S4**: +0.2035 training-minus-validation macro-F1 at its selected epoch.

## Runtime environment

S0 used the local NVIDIA RTX 4060 Laptop GPU with PyTorch 2.14.1+cu130, CUDA 13.0, and cuDNN disabled. S2-S4 used the same GPU and software stack with cuDNN enabled by the runtime default. The completed S1 run did not persist its hardware/software environment, so it cannot be verified retrospectively. This backend difference is a runtime deviation; the Student architecture, seed, partition, optimizer, learning rate, batch size, loss convention, and selection procedure stayed fixed.

## Controls and limitations

- S1 reuses the existing completed T=4, alpha=0.5 run and is not retrained. S0 uses alpha=1 and the transformed trainer makes no Teacher forward calls; it retains Teacher file hash checks and reads cached validation labels/metrics only for alignment/reporting.
- KD variants use the same frozen Teacher checkpoint, architecture, seed, preprocessing, endpoint split, optimizer and training schedule as the completed Student. Student parameter count remains 59,923.
- The saved trainer uses unweighted cross-entropy and no scheduler. Those are the actual inherited settings; no class weights or scheduler were introduced because that would confound the requested alpha/temperature ablation.
- CF2 test data is not accessed. Target row 145 horizon mapping is unresolved. Candidate segment boundaries are inferred and not verified stock/day boundaries; validation is exploratory and not day-aware.
- A single seed cannot support statistically robust claims. No threshold tuning, ONNX export, C++ benchmarking, or latency claim is included.

## Artifacts

The per-experiment directories contain checkpoints, histories, validation logits/probabilities/predictions, confusion matrices, classification reports, metrics, and configurations. Aggregate plots are `macro_f1_comparison.png`, `accuracy_comparison.png`, `per_class_recall_comparison.png`, and `training_curves_comparison.png`.
