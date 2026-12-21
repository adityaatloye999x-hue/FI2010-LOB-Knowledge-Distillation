# Reproducibility record

This document records the controls verified for the completed Teacher A and Student S1 runs and the active single-seed Student ablation. Detailed per-seed and per-class Teacher A metrics are in `experiments/final_teacher_a/TEACHER_A_FINAL_STATUS.md`; S1 metrics are in the completed run's `STUDENT_DISTILLATION_REPORT.md` and JSON/CSV sidecars.

## Data and split identity

- Input used by the current Teacher/Student work: FI-2010 NoAuction, ZScore, CF_2 training matrix only, with 77,909 observations and 149 rows.
- Training matrix SHA-256: `a00007ead37685a33349d3914ed3f652bc5ccc6706aa46677795643825445805`.
- Target source row: 145; the target-horizon mapping is unresolved.
- Sequence length: 100; model input features: 40.
- Frozen exploratory split sizes: 61,780 training endpoints and 15,039 validation endpoints.
- Frozen split indices SHA-256: `b5c17a3938ce8cecbb5237630f3bfed46bbefab385185acecdc8e96b1377b05e`.
- Candidate segment starts are inferred and are not verified stock/day boundaries. The split must not be described as day-aware.
- CF2 test data is not used by these runs.

## Frozen Teacher identity

- Selected Teacher: seed 123, epoch 8; 369,699 parameters.
- Teacher validation macro-F1: 0.426873; accuracy: 0.587007; weighted F1: 0.537238.
- Frozen Teacher checkpoint SHA-256: `97494e7c65fc3205b8b887ce86f6936262aa9ecd660673fe8aa0450d9cce659e`.
- Student code verifies this checkpoint identity. KD runs also verify cached training-logit alignment against endpoint order, the split hash, and the Teacher hash, and perform a direct logits equivalence probe.

## Student architecture and experiment controls

The Student is a 59,923-parameter compact CNN-LSTM: convolution channels (16, 32), kernel size 3, pooled LOB levels 5, one 64-unit LSTM layer, and dropout 0.3. Its configuration and source are saved with S1.

| Setting | Saved value |
|---|---:|
| Seed | 42 |
| Sequence length / input features | 100 / 40 |
| Optimizer | AdamW |
| Learning rate / weight decay | 0.0003 / 0.0005 |
| Batch size | 256 |
| Maximum epochs / early stopping patience | 30 / 5 |
| Window order | Chronological; no shuffle |
| Cross-entropy | Unweighted |
| Scheduler | None |
| Loss | `alpha * CE + (1-alpha) * T^2 * KL` |

The completed S1 values are T=4 and alpha=0.5. The planned ablations are S0 (alpha=1, no Teacher forward pass), S2 (T=2, alpha=0.5), S3 (T=4, alpha=0.2), and S4 (T=4, alpha=0.8). Completed S1 is reused. The ablation runner should not train a completed ID twice and should resume only from a valid matching latest checkpoint.

The saved trainer uses cuDNN disabled for its local CUDA runtime workaround. This is an execution setting and does not change the approved model or optimization configuration. Environment metadata must be read from each run configuration rather than inferred from this document.

## Verified outputs

- S1: best validation macro-F1 0.350448, accuracy 0.417381, weighted F1 0.418062; best epoch 11; 16 epochs completed; recorded training duration 234.61 seconds.
- Teacher A: three approved seeds (42, 123, 2026) completed; validation macro-F1 mean 0.419607 with population SD 0.006758. Full metrics are in the Teacher A status report.
- S0: still in progress on the local RTX 4060. Its first two saved epoch durations were 2,331.71 and 1,205.58 seconds. These are partial observations and not final S0 performance. S2-S4 and the aggregate ablation report remain pending until saved completion is verified.

## Execution and artifact handling

From the repository root, the local resumable ablation runner is:

```powershell
python experiments/results/student_ablation/student_ablation_runner.py
```

Use the existing CUDA environment and inspect `experiments/results/student_ablation/ablation_manifest.json` before any manual recovery. Per-run configurations record data/split/Teacher hashes and device information. Checkpoint files and generated arrays are excluded from Git. Preserve run directories and never overwrite an existing completed run.

Only the CF2 training file is permitted as model input in the current Teacher/Student stage. Do not tune prediction thresholds on validation, claim resolved horizon semantics or verified day boundaries, or treat the single-seed Student ablation as statistically robust. No ONNX export, C++ benchmark, or full system-latency claim is included in the current stage.
