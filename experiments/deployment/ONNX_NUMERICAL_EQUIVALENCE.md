# ONNX Numerical Equivalence

Tolerances were fixed before model comparison: logits `atol=1e-4, rtol=1e-4`; probabilities `atol=1e-5, rtol=1e-5`. PyTorch CPU and ONNX Runtime CPU were run on identical reconstructed validation windows.

| Model | Logits max abs | Logits mean abs | Prob max abs | Prediction agreement | Macro-F1 PyTorch / ONNX | Accuracy PyTorch / ONNX | Result |
|---|---:|---:|---:|---:|---:|---:|---|
| teacher_a_seed123_epoch8 | 6.44e-06 | 2.99e-07 | 1.4e-06 | 1.000000 | 0.426873 / 0.426873 | 0.587007 / 0.587007 | PASS |
| student_s3_distilled | 2.01e-06 | 2.06e-07 | 7.15e-07 | 1.000000 | 0.385609 / 0.385609 | 0.464526 / 0.464526 | PASS |
| student_s0_supervised | 7.87e-06 | 3.09e-07 | 2.41e-06 | 1.000000 | 0.350023 / 0.350023 | 0.425893 / 0.425893 | PASS |

The validation protocol is exploratory and not verified stock/day-aware. The row-145 horizon mapping remains unresolved. CF2 test data was not accessed.
