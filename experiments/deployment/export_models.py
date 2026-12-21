#!/usr/bin/env python3
"""Export the approved Teacher A, distilled S3, and supervised S0 to FP32 ONNX.

Run from the repository root with the project Python environment. No model is
trained here. Export inputs have shape (batch, 100, 40); the batch axis is
dynamic and supports batch size one.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("ABLATION_TEMPERATURE", "4.0")
os.environ.setdefault("ABLATION_ALPHA", "0.2")

from experiments.exploratory_deeplob.model import TeacherA, TeacherAConfig  # noqa: E402
from experiments.results.student_ablation.S3.student_training_source import (  # noqa: E402
    StudentA,
    StudentConfig,
)

TEACHER_DIR = ROOT / "experiments/results/final_teacher_a_optimization_colab_20261215T050816Z/frozen_teacher_a_seed123_epoch8"
S0_DIR = ROOT / "experiments/results/student_ablation/S0"
S3_DIR = ROOT / "experiments/results/student_ablation/S3"
OUT = ROOT / "experiments/deployment"
FROZEN_S3_DIR = OUT / "frozen_student_s3"
CLASS_ORDER = ["Up", "Stationary", "Down"]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_teacher() -> tuple[torch.nn.Module, Path]:
    cfg_path = TEACHER_DIR / "architecture_config.json"
    checkpoint = TEACHER_DIR / "teacher_a_best_checkpoint.pt"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    config = TeacherAConfig(
        cnn_channels=tuple(cfg["cnn_channels"]), cnn_kernel_size=cfg["cnn_kernel_size"],
        pooled_lob_levels=cfg["pooled_lob_levels"], lstm_hidden_size=cfg["lstm_hidden_size"],
        lstm_layers=cfg["lstm_layers"], dropout=cfg["dropout"], num_classes=cfg["num_classes"],
        input_features=cfg["input_features"],
    )
    model = TeacherA(config)
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if int(payload.get("seed", -1)) != 123 or int(payload.get("epoch", -1)) != 8:
        raise ValueError("Teacher checkpoint is not the approved seed-123 epoch-8 checkpoint")
    model.load_state_dict(payload["model_state_dict"], strict=True)
    if sum(p.numel() for p in model.parameters()) != 369699:
        raise ValueError("Teacher parameter count differs from the verified architecture")
    return model.eval().requires_grad_(False), checkpoint


def load_student(folder: Path, expected_alpha: float) -> tuple[torch.nn.Module, Path]:
    config_json = json.loads((folder / "configuration.json").read_text(encoding="utf-8"))
    arch = config_json["student_architecture"]
    distill = config_json["distillation"]
    if float(distill["alpha"]) != expected_alpha:
        raise ValueError(f"Unexpected alpha in {folder}: {distill['alpha']}")
    if expected_alpha < 1 and float(distill["temperature"]) != 4.0:
        raise ValueError("S3 temperature differs from approved T=4")
    config = StudentConfig(
        cnn_channels=tuple(arch["cnn_channels"]), cnn_kernel_size=arch["cnn_kernel_size"],
        pooled_lob_levels=arch["pooled_lob_levels"], lstm_hidden_size=arch["lstm_hidden_size"],
        lstm_layers=arch["lstm_layers"], dropout=arch["dropout"],
        input_features=arch["input_features"], sequence_length=arch["sequence_length"],
        num_classes=arch["num_classes"],
    )
    checkpoint = folder / ("student_s3_best.pt" if folder == FROZEN_S3_DIR else "best_checkpoint.pt")
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if int(payload.get("epoch", -1)) != int(json.loads((folder / "experiment_status.json").read_text())["best_epoch"]):
        raise ValueError(f"Best checkpoint epoch does not match saved run status: {folder}")
    model = StudentA(config)
    model.load_state_dict(payload["student_state_dict"], strict=True)
    if sum(p.numel() for p in model.parameters()) != 59923:
        raise ValueError("Student parameter count differs from the verified architecture")
    return model.eval().requires_grad_(False), checkpoint


def export_one(name: str, model: torch.nn.Module, checkpoint: Path, metrics_file: Path) -> dict:
    target = OUT / "models" / f"{name}.onnx"
    target.parent.mkdir(parents=True, exist_ok=True)
    example = torch.zeros((1, 100, 40), dtype=torch.float32)
    # AdaptiveAvgPool1d(10 -> 5) has fixed, non-overlapping two-level bins.
    # The legacy exporter cannot resolve its symbolic output size. Replace it
    # only in the export copy with the exactly equivalent AvgPool1d(2, 2).
    export_model = copy.deepcopy(model).eval().requires_grad_(False)
    export_model.level_pool = torch.nn.AvgPool1d(kernel_size=2, stride=2)
    probe = torch.linspace(-2.0, 2.0, steps=2 * 100 * 40, dtype=torch.float32).reshape(2, 100, 40)
    with torch.inference_mode():
        original_logits = model(probe)
        rewritten_logits = export_model(probe)
    torch.testing.assert_close(rewritten_logits, original_logits, rtol=0.0, atol=1e-7)
    with torch.inference_mode():
        torch.onnx.export(
            export_model, example, str(target), export_params=True, opset_version=17,
            do_constant_folding=True, input_names=["input"], output_names=["logits"],
            dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
            dynamo=False,
        )
    import onnx
    graph = onnx.load(str(target))
    onnx.checker.check_model(graph)
    metrics = json.loads(metrics_file.read_text(encoding="utf-8"))
    return {
        "model_id": name,
        "onnx_path": str(target.relative_to(ROOT)),
        "onnx_sha256": sha256(target),
        "onnx_file_bytes": target.stat().st_size,
        "checkpoint_path": str(checkpoint.relative_to(ROOT)),
        "checkpoint_sha256": sha256(checkpoint),
        "parameters": int(sum(p.numel() for p in model.parameters())),
        "input": {"name": "input", "dtype": "float32", "shape": ["batch", 100, 40]},
        "output": {"name": "logits", "dtype": "float32", "shape": ["batch", 3]},
        "class_order": CLASS_ORDER,
        "validation_metrics": {
            "macro_f1": metrics.get("macro_f1", metrics.get("best_validation_macro_f1")),
            "accuracy": metrics.get("accuracy", metrics.get("validation_accuracy")),
        },
        "export": {"opset": 17, "dynamic_batch": True, "model_mode": "eval", "gradient_mode": "inference_mode",
                   "compatibility_rewrite": "export copy replaces AdaptiveAvgPool1d(10->5) with equivalent AvgPool1d(kernel=2,stride=2); probe logits asserted equal within 1e-7"},
        "onnx_checker": "passed",
    }


def main() -> None:
    global OUT
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    OUT = args.output.resolve()
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    model, checkpoint = load_teacher()
    rows.append(export_one("teacher_a_seed123_epoch8", model, checkpoint, TEACHER_DIR / "seed_metrics.json"))
    for name, folder, alpha in (("student_s3_distilled", FROZEN_S3_DIR, 0.2), ("student_s0_supervised", S0_DIR, 1.0)):
        model, checkpoint = load_student(folder, alpha)
        rows.append(export_one(name, model, checkpoint, folder / "student_metrics.json"))
    report = {
        "format": "ONNX", "opset": 17, "precision": "FP32", "cf2_test_data_accessed": False,
        "models": rows,
    }
    (OUT / "export_manifest.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
