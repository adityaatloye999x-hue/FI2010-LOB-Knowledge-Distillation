#!/usr/bin/env python3
"""Generate batch-1 Python ONNX Runtime logits for the C++ parity check."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).resolve().parents[3]
DEPLOY = ROOT / "experiments/deployment"
INPUT_PATH = DEPLOY / "benchmark_inputs/validation_window_batch1.csv"
MODEL_IDS = (
    "teacher_a_seed123_epoch8",
    "student_s3_distilled",
    "student_s0_supervised",
)


def main() -> None:
    x = np.loadtxt(INPUT_PATH, delimiter=",", dtype=np.float32).reshape(1, 100, 40)
    output_dir = DEPLOY / "native/results/python_reference"
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    for model_id in MODEL_IDS:
        model_path = DEPLOY / "models" / f"{model_id}.onnx"
        session = ort.InferenceSession(str(model_path), sess_options=options, providers=["CPUExecutionProvider"])
        output = session.run(["logits"], {"input": x})[0]
        if output.shape != (1, 3):
            raise RuntimeError(f"{model_id}: unexpected logits shape {output.shape}")
        logits = output[0].astype(np.float64)
        expected_path = output_dir / f"{model_id}_logits.csv"
        with expected_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([format(float(v), ".17g") for v in logits])
        rows.append({"model_id": model_id, "logits": logits.tolist(), "predicted_class_index": int(logits.argmax()),
                     "python_onnxruntime_version": ort.__version__, "provider": "CPUExecutionProvider",
                     "input_shape": [1, 100, 40], "reference_file": expected_path.name})
    (output_dir / "reference_manifest.json").write_text(json.dumps({
        "runtime_version": ort.__version__, "provider": "CPUExecutionProvider", "models": rows,
        "input_path": "experiments/deployment/benchmark_inputs/validation_window_batch1.csv",
    }, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
