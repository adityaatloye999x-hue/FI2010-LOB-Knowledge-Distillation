# FI-2010 Limit Order Book Research

This repository records an exploratory research pipeline comparing prediction quality and model-only inference latency for a DeepLOB-style Teacher and compact Students on FI-2010. Neural inference latency is not full trading-system latency.

## Verified research status

- **Teacher A:** the approved three-seed run completed on a Colab Tesla T4. Seed 123, epoch 8 was selected by validation macro-F1 (0.426873; accuracy 0.587007; weighted F1 0.537238). Across seeds 42, 123, and 2026, mean macro-F1 was 0.419607 (population SD 0.006758). Details: [`TEACHER_A_FINAL_STATUS.md`](experiments/final_teacher_a/TEACHER_A_FINAL_STATUS.md).
- **Student ablation:** S0 supervised and S1–S4 distillation settings are complete on the same exploratory validation partition and seed 42. S3 (T=4, alpha=0.2) had the highest Student validation macro-F1 (0.385609), versus 0.350023 for S0. This is a single-seed exploratory result, not statistical evidence. Details: [`STUDENT_ABLATION_REPORT.md`](experiments/results/student_ablation/STUDENT_ABLATION_REPORT.md).
- **ONNX deployment:** Teacher A, S3, and S0 were exported as FP32 ONNX models and checked against PyTorch outputs on the validation set. See the [deployment report](experiments/deployment/ONNX_DEPLOYMENT_REPORT.md) and [equivalence report](experiments/deployment/ONNX_NUMERICAL_EQUIVALENCE.md).
- **Native CPU inference:** the C++ ONNX Runtime engine passed batch-1 parity checks and completed five independent benchmark repetitions per model (1,000 warmups and 10,000 measured inferences per repetition). S3 mean latency was 3,325.2 µs versus Teacher A's 12,796.6 µs (3.85× speedup; 74.0% lower mean latency). The benchmark is CPU-only; no CUDA execution provider was available. See [`LATENCY_BENCHMARK_REPORT.md`](experiments/deployment/native/results/LATENCY_BENCHMARK_REPORT.md).

## Models and experiment setup

Teacher A has 369,699 parameters. Student A has 59,923 parameters and uses a compact CNN-LSTM (convolution channels 16 and 32, one 64-unit LSTM layer). The Student input uses sequence length 100 and 40 features. The controlled ablation shares seed 42, the audited endpoint partition, AdamW settings, and training budget; S0 bypasses Teacher inference, while KD uses the frozen Teacher and `alpha * CE + (1-alpha) * T^2 * KL`. The saved ablation report documents runtime differences and settings.

## Data attribution and limitations

The project uses the FI-2010 NoAuction, ZScore, CF_2 training source. The dataset record identifies FI-2010 as [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); attribution and source details are recorded in [`docs/dataset_notes.md`](docs/dataset_notes.md). The source matrix has 144 feature rows and five target rows; labels 1/2/3 map to Up/Stationary/Down. The audited training file hash is recorded in the experiment configuration and documentation.

Target source row 145 was used, but its mapping to a named horizon in the released file serialization remains unresolved. The exploratory validation partition uses inferred candidate segment starts, not verified stock/day boundaries; no day-aware validation claim is made. Validation determined checkpoint selection. The student comparison uses one seed. No CF2 test data was accessed for these reported experiments. The supplied ZScore statistics provenance and exact feature-index ordering remain unresolved.

## Reproducibility and artifact policy

See [`docs/reproducibility.md`](docs/reproducibility.md) for source hashes, configurations, environment notes, and run commands. Raw datasets, credentials, local environments, caches, build products, and the ONNX Runtime SDK are excluded from Git. The small exported ONNX models and benchmark results are tracked; the SDK and native binaries are not.

## Project layout

```text
baseline_pipeline/                 Baseline implementation
configs/                           Baseline configuration
docs/                              Dataset attribution and reproducibility notes
experiments/final_teacher_a/       Teacher trainer, notebook, and results report
experiments/results/               Student distillation and ablation reports
experiments/deployment/            ONNX exports, verification, and deployment reports
experiments/deployment/native/     C++ engine, benchmark scripts, and CPU results
tests/                             Loader and baseline tests
```

## Remaining milestones

1. Resolve row-to-horizon and feature-index semantics from authoritative sources before making those claims.
2. Validate the exploratory findings with an appropriate independent or day-aware protocol once reliable boundaries are available.
3. Consider additional seeds and an ONNX Runtime CUDA benchmark when a compatible provider is available.
4. Treat end-to-end preprocessing and system latency as separate future measurements; do not infer exchange-grade performance from model-only timing.
