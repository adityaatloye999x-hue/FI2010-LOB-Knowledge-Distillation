# FI-2010 ONNX Deployment Preparation Report

## Selected artifacts

The highest validation macro-F1 among the completed distilled Students is S3 (seed 42, T=4, alpha=0.2, best epoch 14). Its saved macro-F1 is 0.385609 versus 0.350023 for supervised S0, a gain of 0.035586 (10.17% relative to S0). S0 remains an independent supervised reference. The distilled S3 best checkpoint was copied into `frozen_student_s3/`; its SHA-256 matches the source checkpoint, as recorded in `frozen_student_s3/freeze_manifest.json`.

## Export results

All models were exported in FP32 at ONNX opset 17 with a dynamic batch dimension. Input is `float32 (batch, 100, 40)`. Output is raw `float32 (batch, 3)` logits in class order **Up, Stationary, Down**. Models were in evaluation mode and exported under inference mode. Each graph passed `onnx.checker.check_model`.

| Model | Checkpoint | Parameters | ONNX bytes | ONNX SHA-256 | Saved validation macro-F1 / accuracy |
|---|---|---:|---:|---|---|
| Teacher A seed 123 epoch 8 | `teacher_a_best_checkpoint.pt` | 369,699 | 1,488,372 | `46fad82e8f2d71ff1e97a583fab2fa354c54471a4e50a988dbe5bc4faccf4db8` | 0.426873 / 0.587007 |
| S3 distilled, epoch 14 | `frozen_student_s3/student_s3_best.pt` | 59,923 | 246,904 | `75c083dd60ef815578607ccccb9301a996000ea9c4a1d819460b53c67c6142ad` | 0.385609 / 0.464526 |
| S0 supervised, epoch 13 | `S0/best_checkpoint.pt` | 59,923 | 246,904 | `e3c41b1b108a2b2f9f729ecafe65364cebad2951b8244cc0bcbe73259201d175` | 0.350023 / 0.425893 |

Exact source checkpoint hashes, ONNX hashes, byte sizes and tensor signatures are in `export_manifest.json`.

## Numerical equivalence

Tolerances were fixed before comparison: logits `atol=1e-4, rtol=1e-4`; softmax probabilities `atol=1e-5, rtol=1e-5`. PyTorch CPU and ONNX Runtime 1.32.0 CPUExecutionProvider processed the same 15,039 reconstructed validation windows for each model.

| Model | Max / mean absolute logit error | Max / mean absolute probability error | Class agreement | Macro-F1 PyTorch / ONNX | Accuracy PyTorch / ONNX | Batch 1 |
|---|---:|---:|---:|---:|---:|---|
| Teacher A | 6.4373e-06 / 2.9878e-07 | 1.4007e-06 / 7.7573e-08 | 100% | 0.426873 / 0.426873 | 0.587007 / 0.587007 | Pass |
| S3 distilled | 2.0117e-06 / 2.0599e-07 | 7.1526e-07 / 5.7893e-08 | 100% | 0.385609 / 0.385609 | 0.464526 / 0.464526 | Pass |
| S0 supervised | 7.8678e-06 / 3.0891e-07 | 2.4140e-06 / 6.4094e-08 | 100% | 0.350023 / 0.350023 | 0.425893 / 0.425893 | Pass |

Every model met both numerical tolerances, and PyTorch and ONNX predicted the same class for every validation window. The separate one-window runtime call returned `(1, 3)` logits for each graph. Machine-readable details are in `equivalence_report.json`; `ONNX_NUMERICAL_EQUIVALENCE.md` summarizes the same results.

## Export compatibility note

The legacy TorchScript ONNX exporter could not resolve `AdaptiveAvgPool1d(10 -> 5)` symbolically. The export script therefore replaces that pool only in a deep-copied export model with `AvgPool1d(kernel_size=2, stride=2)`. For a fixed ten-level input, these operations compute the same five non-overlapping pairwise averages. Before export, the script compares logits from the original checkpoint-loaded model and the export copy on a deterministic batch of two and asserts equality within absolute tolerance 1e-7. Full validation equivalence then passed. Checkpoints and training architectures were not changed.

## Reproducibility and C++ prerequisites

Run from the repository root with the project venv:

```powershell
.venv_teacher_a_cuda\Scripts\python.exe experiments\deployment\export_models.py
.venv_teacher_a_cuda\Scripts\python.exe experiments\deployment\verify_equivalence.py
```

This environment uses Python 3.14.3, PyTorch 2.14.1+cu130, NumPy 2.5.4, ONNX 1.24.0, and ONNX Runtime 1.32.0. The export and equivalence executions used CPU for model forward passes and ONNX Runtime's CPU provider. PyTorch, CUDA and NumPy were not upgraded for this work. The required `onnx` and `onnxruntime` packages were installed from official PyPI; no `onnxscript` package was needed because the legacy exporter was explicitly selected (`dynamo=False`).

For native C++ inference, use the ONNX Runtime C/C++ distribution matching operating system, architecture, compiler ABI and execution provider. The target needs the ONNX Runtime C++ headers and library, a C++17 compiler, and a loader path for `onnxruntime.dll` on Windows or `libonnxruntime.so` on Linux. CUDA inference requires a CUDA-enabled ONNX Runtime package compatible with the installed CUDA/cuDNN runtime. Record provider, runtime version, compiler, thread configuration, precision and batch size when benchmarking. **No latency measurements or latency improvements are claimed in this report.**

## Research limits

- This is a single-seed exploratory validation comparison. The partition uses inferred candidate segments, not verified stock/day boundaries.
- Target source row 145 was used; its named prediction horizon remains unresolved.
- The supplied CF2 training file was SHA-256 verified against `a00007ead37685a33349d3914ed3f652bc5ccc6706aa46677795643825445805`. CF2 test data was not accessed.
- No threshold tuning, model retraining or model optimization was performed.
- The validation window saved in `benchmark_inputs/validation_window_batch1.csv` is for subsequent reproducible batch-1 inference checks; it is not a latency result.

## Artifacts

- `models/`: the three ONNX graphs.
- `frozen_student_s3/`: selected S3 checkpoint, configuration, metrics, run status and provenance hashes.
- `export_models.py`: checkpoint-validated export implementation.
- `verify_equivalence.py`: validation reconstruction, numerical checks and batch-1 smoke check.
- `export_manifest.json`, `equivalence_report.json`: machine-readable export and verification records.
- `benchmark_inputs/`: one reproducible validation input and its label metadata.
