#!/usr/bin/env python3
"""Compare PyTorch and ONNX Runtime on the saved exploratory validation split."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from sklearn.metrics import accuracy_score, f1_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
os.environ.setdefault("ABLATION_TEMPERATURE", "4.0")
os.environ.setdefault("ABLATION_ALPHA", "0.2")

from experiments.exploratory_deeplob.data import load_and_prepare  # noqa: E402
from export_models import OUT, S0_DIR, FROZEN_S3_DIR, TEACHER_DIR, load_student, load_teacher  # noqa: E402

torch.set_num_threads(1)

TRAIN_FILE = ROOT / "kaggle_upload/dataset/Train_Dst_NoAuction_ZScore_CF_2.txt"
EXPECTED_SHA = "a00007ead37685a33349d3914ed3f652bc5ccc6706aa46677795643825445805"
SPLIT_FILE = ROOT / "experiments/results/final_teacher_a_optimization_colab_20261215T050816Z/frozen_split_indices.npz"
TOLERANCES = {"logits_atol": 1e-4, "logits_rtol": 1e-4, "probabilities_atol": 1e-5, "probabilities_rtol": 1e-5}
CLASS_ORDER = ["Up", "Stationary", "Down"]


def validation_arrays() -> tuple[np.ndarray, np.ndarray]:
    split_config = json.loads((TEACHER_DIR / "configuration.json").read_text(encoding="utf-8"))["split"]
    prepared = load_and_prepare(
        TRAIN_FILE,
        candidate_segment_starts=split_config["candidate_segment_starts_zero_based"],
        target_row=145,
        sequence_length=100,
        validation_fraction=split_config["validation_fraction_per_candidate_segment"],
        expected_sha256=EXPECTED_SHA,
        expected_observations=77909,
    )
    with np.load(SPLIT_FILE, allow_pickle=False) as split:
        if not np.array_equal(prepared.validation.endpoints, split["validation_endpoints"]):
            raise ValueError("Rebuilt validation endpoints do not match frozen Teacher split")
    x = np.stack([prepared.validation[i][0].numpy() for i in range(len(prepared.validation))])
    y = np.asarray([prepared.validation[i][1].item() for i in range(len(prepared.validation))], dtype=np.int64)
    return x, y


def evaluate_one(name: str, model: torch.nn.Module, onnx_path: Path, x: np.ndarray, y: np.ndarray, recorded: dict) -> dict:
    session_options = ort.SessionOptions()
    session_options.intra_op_num_threads = 1
    session_options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(onnx_path), sess_options=session_options, providers=["CPUExecutionProvider"])
    pt_parts, ort_parts = [], []
    model.eval().requires_grad_(False)
    with torch.inference_mode():
        for start in range(0, len(x), 256):
            batch = torch.from_numpy(x[start:start + 256])
            pt_parts.append(model(batch).cpu().numpy())
            ort_parts.append(session.run(["logits"], {"input": batch.numpy()})[0])
    pt_logits = np.concatenate(pt_parts)
    ort_logits = np.concatenate(ort_parts)
    pt_probs = torch.softmax(torch.from_numpy(pt_logits), dim=1).numpy()
    ort_probs = torch.softmax(torch.from_numpy(ort_logits), dim=1).numpy()
    pt_pred, ort_pred = pt_logits.argmax(axis=1), ort_logits.argmax(axis=1)
    logits_close = np.allclose(pt_logits, ort_logits, atol=TOLERANCES["logits_atol"], rtol=TOLERANCES["logits_rtol"])
    probs_close = np.allclose(pt_probs, ort_probs, atol=TOLERANCES["probabilities_atol"], rtol=TOLERANCES["probabilities_rtol"])
    # Explicit dynamic-batch-1 smoke check, separate from the full validation comparison.
    single = session.run(["logits"], {"input": x[:1]})[0]
    if single.shape != (1, 3):
        raise ValueError(f"batch-1 output has unexpected shape: {single.shape}")
    result = {
        "model_id": name,
        "validation_n": int(y.size),
        "tolerances": TOLERANCES,
        "logits_allclose": bool(logits_close),
        "probabilities_allclose": bool(probs_close),
        "maximum_absolute_logit_error": float(np.max(np.abs(pt_logits - ort_logits))),
        "mean_absolute_logit_error": float(np.mean(np.abs(pt_logits - ort_logits))),
        "maximum_absolute_probability_error": float(np.max(np.abs(pt_probs - ort_probs))),
        "mean_absolute_probability_error": float(np.mean(np.abs(pt_probs - ort_probs))),
        "prediction_agreement": float(np.mean(pt_pred == ort_pred)),
        "pytorch_macro_f1": float(f1_score(y, pt_pred, average="macro", labels=[0, 1, 2], zero_division=0)),
        "onnx_macro_f1": float(f1_score(y, ort_pred, average="macro", labels=[0, 1, 2], zero_division=0)),
        "pytorch_accuracy": float(accuracy_score(y, pt_pred)),
        "onnx_accuracy": float(accuracy_score(y, ort_pred)),
        "saved_validation_macro_f1": float(recorded.get("macro_f1", recorded.get("best_validation_macro_f1"))),
        "saved_validation_accuracy": float(recorded.get("accuracy", recorded.get("validation_accuracy"))),
        "batch_1_supported": True,
    }
    result["passed"] = bool(logits_close and probs_close and np.array_equal(pt_pred, ort_pred)
                            and abs(result["pytorch_macro_f1"] - result["onnx_macro_f1"]) < 1e-12
                            and abs(result["pytorch_accuracy"] - result["onnx_accuracy"]) < 1e-12)
    if not result["passed"]:
        raise RuntimeError(f"Numerical equivalence failed for {name}: {result}")
    return result


def main() -> None:
    x, y = validation_arrays()
    input_dir = OUT / "benchmark_inputs"
    input_dir.mkdir(parents=True, exist_ok=True)
    np.savetxt(input_dir / "validation_window_batch1.csv", x[0], delimiter=",", fmt="%.9g")
    (input_dir / "validation_window_batch1.json").write_text(json.dumps({
        "shape": [1, 100, 40], "label": int(y[0]), "class": CLASS_ORDER[int(y[0])],
        "source": "first window from the existing exploratory validation partition; CF2 training file only",
        "cf2_test_data_accessed": False,
    }, indent=2) + "\n", encoding="utf-8")
    specs = []
    teacher, _ = load_teacher()
    specs.append(("teacher_a_seed123_epoch8", teacher, TEACHER_DIR / "seed_metrics.json"))
    for name, folder, alpha in (("student_s3_distilled", FROZEN_S3_DIR, 0.2), ("student_s0_supervised", S0_DIR, 1.0)):
        model, _ = load_student(folder, alpha)
        specs.append((name, model, folder / "student_metrics.json"))
    results = []
    for name, model, metrics_path in specs:
        model_metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        result = evaluate_one(name, model, OUT / "models" / f"{name}.onnx", x, y, model_metrics)
        results.append(result)
        print(json.dumps(result, indent=2), flush=True)
    report = {
        "cf2_test_data_accessed": False,
        "validation_partition": "existing exploratory endpoint split; candidate segments are not verified stock/day boundaries",
        "target_source_row": 145,
        "target_horizon_mapping": "unresolved",
        "backend": "PyTorch CPU vs ONNX Runtime CPUExecutionProvider",
        "tolerances_predeclared": TOLERANCES,
        "models": results,
    }
    (OUT / "equivalence_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    lines = [
        "# ONNX Numerical Equivalence", "",
        "Tolerances were fixed before model comparison: logits `atol=1e-4, rtol=1e-4`; probabilities `atol=1e-5, rtol=1e-5`. PyTorch CPU and ONNX Runtime CPU were run on identical reconstructed validation windows.",
        "", "| Model | Logits max abs | Logits mean abs | Prob max abs | Prediction agreement | Macro-F1 PyTorch / ONNX | Accuracy PyTorch / ONNX | Result |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in results:
        lines.append(f"| {r['model_id']} | {r['maximum_absolute_logit_error']:.3g} | {r['mean_absolute_logit_error']:.3g} | {r['maximum_absolute_probability_error']:.3g} | {r['prediction_agreement']:.6f} | {r['pytorch_macro_f1']:.6f} / {r['onnx_macro_f1']:.6f} | {r['pytorch_accuracy']:.6f} / {r['onnx_accuracy']:.6f} | {'PASS' if r['passed'] else 'FAIL'} |")
    lines += ["", "The validation protocol is exploratory and not verified stock/day-aware. The row-145 horizon mapping remains unresolved. CF2 test data was not accessed.", ""]
    (OUT / "ONNX_NUMERICAL_EQUIVALENCE.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
