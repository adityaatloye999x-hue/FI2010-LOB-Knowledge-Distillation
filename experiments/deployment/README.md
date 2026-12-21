# ONNX deployment preparation

This directory contains exports of the approved Teacher A, S3 distilled Student, and S0 supervised Student. No model is trained or retuned by these tools.

## Recreate exports and verify

From the repository root, using an environment with the repository's PyTorch and scikit-learn dependencies:

```powershell
python -m pip install onnx onnxruntime
python experiments/deployment/export_models.py
python experiments/deployment/verify_equivalence.py
```

The export is FP32 ONNX opset 17. Input is `(batch, 100, 40)` and logits output is `(batch, 3)` in class order `Up, Stationary, Down`. The batch dimension is dynamic, including batch size one. The verifier uses only the existing CF2 training file and its exploratory validation partition, after checking the training-file SHA-256 and frozen endpoint indices.

## Native C++ ONNX Runtime prerequisites

For a later C++ inference executable, install the ONNX Runtime C/C++ package matching the target operating system, architecture, compiler ABI, and execution provider. The program needs the ONNX Runtime C++ headers and library, a C++17 compiler, and a runtime loader path that can find the matching shared library (`onnxruntime.dll` on Windows, `libonnxruntime.so` on Linux). CPU inference uses the CPU execution provider. CUDA inference requires a CUDA-enabled ONNX Runtime build whose CUDA/cuDNN versions match the installed driver/runtime. Record provider, library version, compiler, precision, thread count, and batch size in any later benchmark. No C++ latency results are claimed here.

## Integrity and limitations

The selected Student is S3 (seed 42, T=4, alpha=0.2, best epoch 14) by saved validation macro-F1. S0 remains the supervised reference. The existing target source row 145 has unresolved horizon semantics; candidate validation segments are inferred and are not verified stock/day boundaries. The evaluation is exploratory and single-seed. CF2 test data is not accessed.
