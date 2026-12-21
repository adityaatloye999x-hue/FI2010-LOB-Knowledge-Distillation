"""First controlled FI-2010 Teacher A to Student knowledge-distillation run.

The script consumes only CF2 training data and the frozen, selected Teacher A
checkpoint. It reuses the exact audited Teacher A train/validation endpoints.
Run from the project root (Colab Drive mount or local project) with CUDA.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import shutil
import sys
import time
from dataclasses import asdict, dataclass, fields
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import classification_report
from torch import nn
from torch.utils.data import DataLoader


CLASS_ORDER = ("Up", "Stationary", "Down")
TEACHER_RUN_NAME = "final_teacher_a_optimization_colab_20261215T050816Z"
FROZEN_TEACHER_NAME = "frozen_teacher_a_seed123_epoch8"
EXPECTED_DATA_SHA256 = "a00007ead37685a33349d3914ed3f652bc5ccc6706aa46677795643825445805"
EXPECTED_TEACHER_CHECKPOINT_SHA256 = "97494e7c65fc3205b8b887ce86f6936262aa9ecd660673fe8aa0450d9cce659e"
EXPECTED_TEACHER_TRAINER_SHA256 = "93c26cfc8eb3e696a4d5a6317c2730e157c04b493f19eb5e9bd666695a6d945e"


@dataclass(frozen=True)
class StudentConfig:
    cnn_channels: tuple[int, int] = (16, 32)
    cnn_kernel_size: int = 3
    pooled_lob_levels: int = 5
    lstm_hidden_size: int = 64
    lstm_layers: int = 1
    dropout: float = 0.3
    input_features: int = 40
    sequence_length: int = 100
    num_classes: int = 3


@dataclass(frozen=True)
class DistillationConfig:
    temperature: float = float(os.environ["ABLATION_TEMPERATURE"])
    alpha: float = float(os.environ["ABLATION_ALPHA"])
    optimizer: str = "AdamW"
    learning_rate: float = 0.0003
    weight_decay: float = 0.0005
    batch_size: int = 256
    seed: int = 42
    maximum_epochs: int = 30
    early_stopping_patience: int = 5
    early_stopping_min_delta: float = 0.0001
    scheduler: str = "none"
    training_window_order: str = "chronological; DataLoader shuffle=False"
    ground_truth_loss: str = "unweighted CrossEntropyLoss on training labels only"
    distillation_loss: str = "KLDivLoss(log_softmax(student/T), softmax(teacher/T), reduction=batchmean)"


class StudentA(nn.Module):
    """Smaller Teacher-compatible CNN-LSTM with the same input/output API."""

    def __init__(self, config: StudentConfig) -> None:
        super().__init__()
        if config.input_features != 40 or config.sequence_length != 100 or config.num_classes != 3:
            raise ValueError("StudentA requires 100x40 input and three classes")
        c1, c2 = config.cnn_channels
        k = config.cnn_kernel_size
        self.config = config
        self.lob_cnn = nn.Sequential(
            nn.Conv1d(4, c1, kernel_size=k, padding=k // 2),
            nn.BatchNorm1d(c1),
            nn.GELU(),
            nn.Conv1d(c1, c2, kernel_size=k, padding=k // 2),
            nn.BatchNorm1d(c2),
            nn.GELU(),
        )
        self.level_pool = nn.AdaptiveAvgPool1d(config.pooled_lob_levels)
        self.temporal_lstm = nn.LSTM(
            input_size=c2 * config.pooled_lob_levels,
            hidden_size=config.lstm_hidden_size,
            num_layers=config.lstm_layers,
            batch_first=True,
            dropout=0.0,
        )
        self.classifier = nn.Sequential(
            nn.Dropout(config.dropout),
            nn.Linear(config.lstm_hidden_size, config.num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3 or tuple(x.shape[1:]) != (100, 40):
            raise ValueError(f"Expected (batch, 100, 40), got {tuple(x.shape)}")
        batch, steps, _ = x.shape
        lob = x.reshape(batch, steps, 10, 4).reshape(batch * steps, 10, 4).transpose(1, 2)
        spatial = self.level_pool(self.lob_cnn(lob)).flatten(start_dim=1)
        temporal = spatial.reshape(batch, steps, -1)
        output, _ = self.temporal_lstm(temporal)
        return self.classifier(output[:, -1, :])


def find_project_root() -> Path:
    for candidate in Path(__file__).resolve().parents:
        if (candidate / "loader.py").is_file() and (candidate / "experiments/exploratory_deeplob/model.py").is_file():
            return candidate
    raise RuntimeError(f"Could not locate FI2010 project root from {__file__}")


PROJECT_ROOT = find_project_root()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.exploratory_deeplob.data import load_and_prepare  # noqa: E402
from experiments.exploratory_deeplob.evaluation import classification_metrics  # noqa: E402
from experiments.exploratory_deeplob.model import TeacherA, TeacherAConfig  # noqa: E402


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def capture_rng_state() -> dict[str, Any]:
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda_all": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }


def restore_rng_state(state: dict[str, Any]) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch_cpu"].detach().to(device="cpu", dtype=torch.uint8))
    if torch.cuda.is_available() and state.get("torch_cuda_all"):
        torch.cuda.set_rng_state_all([
            item.detach().to(device="cpu", dtype=torch.uint8) for item in state["torch_cuda_all"]
        ])


def load_teacher_context() -> dict[str, Any]:
    teacher_run = PROJECT_ROOT / "experiments/results" / TEACHER_RUN_NAME
    frozen_dir = teacher_run / FROZEN_TEACHER_NAME
    required = (
        "teacher_a_best_checkpoint.pt", "architecture_config.json", "training_config.json",
        "configuration.json", "seed_metrics.json", "freeze_manifest.json",
    )
    missing = [name for name in required if not (frozen_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Frozen Teacher A directory is incomplete: {missing}")

    freeze_manifest = json.loads((frozen_dir / "freeze_manifest.json").read_text(encoding="utf-8"))
    architecture = json.loads((frozen_dir / "architecture_config.json").read_text(encoding="utf-8"))
    training_config = json.loads((frozen_dir / "training_config.json").read_text(encoding="utf-8"))
    full_config = json.loads((frozen_dir / "configuration.json").read_text(encoding="utf-8"))
    teacher_metrics = json.loads((frozen_dir / "seed_metrics.json").read_text(encoding="utf-8"))

    if freeze_manifest.get("status") != "frozen" or freeze_manifest.get("selected_seed") != 123:
        raise ValueError("Frozen Teacher A manifest does not identify the approved seed 123 checkpoint")
    if freeze_manifest.get("best_epoch") != 8:
        raise ValueError("Frozen Teacher A manifest does not identify epoch 8")
    if freeze_manifest.get("cf2_test_data_accessed") is not False:
        raise ValueError("Frozen Teacher A manifest does not verify test-data isolation")
    if freeze_manifest.get("dataset_sha256") != EXPECTED_DATA_SHA256:
        raise ValueError("Frozen Teacher A manifest dataset SHA-256 mismatch")
    if freeze_manifest.get("trainer_source_sha256") != EXPECTED_TEACHER_TRAINER_SHA256:
        raise ValueError("Frozen Teacher A trainer source hash mismatch")

    checkpoint_path = frozen_dir / "teacher_a_best_checkpoint.pt"
    checkpoint_hash = sha256_file(checkpoint_path)
    if checkpoint_hash != EXPECTED_TEACHER_CHECKPOINT_SHA256 or checkpoint_hash != freeze_manifest.get("checkpoint_sha256"):
        raise ValueError("Frozen Teacher A checkpoint hash mismatch")
    if architecture != full_config.get("model"):
        raise ValueError("Frozen architecture_config.json differs from configuration.json model section")
    if int(full_config.get("seed", -1)) != 123 or full_config.get("data", {}).get("target_row_source_number") != 145:
        raise ValueError("Frozen Teacher A configuration has the wrong seed or target row")
    if full_config.get("data", {}).get("target_horizon_mapping_status") != "unresolved":
        raise ValueError("Teacher horizon metadata unexpectedly differs from the audited unresolved state")

    data_path = Path(full_config["data"]["path"])
    if not data_path.is_file():
        candidates = [
            PROJECT_ROOT / "kaggle_upload/dataset/Train_Dst_NoAuction_ZScore_CF_2.txt",
            PROJECT_ROOT / "data/raw/Train_Dst_NoAuction_ZScore_CF_2.txt",
        ]
        matching = [candidate for candidate in candidates
                    if candidate.is_file() and sha256_file(candidate) == EXPECTED_DATA_SHA256]
        if len(matching) != 1:
            raise FileNotFoundError("Could not find exactly one local training matrix matching the approved SHA-256")
        data_path = matching[0]
    split_config = full_config["split"]
    if not data_path.is_file():
        raise FileNotFoundError(f"CF2 training-only matrix is missing: {data_path}")
    data_hash = sha256_file(data_path)
    if data_hash != EXPECTED_DATA_SHA256 or data_hash != full_config["data"]["sha256"]:
        raise ValueError("CF2 training-only matrix SHA-256 mismatch")

    split_path = teacher_run / "frozen_split_indices.npz"
    if not split_path.is_file():
        raise FileNotFoundError(f"Audited Teacher A split endpoint file is missing: {split_path}")
    prepared = load_and_prepare(
        data_path,
        candidate_segment_starts=split_config["candidate_segment_starts_zero_based"],
        target_row=int(full_config["data"]["target_row_source_number"]),
        sequence_length=int(split_config["sequence_length"]),
        validation_fraction=float(split_config["validation_fraction_per_candidate_segment"]),
        expected_sha256=EXPECTED_DATA_SHA256,
        expected_observations=int(full_config["data"]["observations"]),
    )
    if len(prepared.train) != int(split_config["train_sequences"]):
        raise ValueError("Rebuilt training sequence count differs from Teacher A split")
    if len(prepared.validation) != int(split_config["validation_sequences"]):
        raise ValueError("Rebuilt validation sequence count differs from Teacher A split")
    with np.load(split_path, allow_pickle=False) as split:
        if not np.array_equal(prepared.train.endpoints, split["train_endpoints"]):
            raise ValueError("Rebuilt training endpoints differ from frozen Teacher A endpoints")
        if not np.array_equal(prepared.validation.endpoints, split["validation_endpoints"]):
            raise ValueError("Rebuilt validation endpoints differ from frozen Teacher A endpoints")

    return {
        "teacher_run": teacher_run,
        "frozen_dir": frozen_dir,
        "checkpoint_path": checkpoint_path,
        "checkpoint_hash": checkpoint_hash,
        "freeze_manifest": freeze_manifest,
        "architecture": architecture,
        "training_config": training_config,
        "full_config": full_config,
        "teacher_metrics": teacher_metrics,
        "data_path": data_path,
        "data_hash": data_hash,
        "split_path": split_path,
        "prepared": prepared,
    }


def metric_bundle(labels: np.ndarray, logits: np.ndarray) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    predictions = np.asarray(logits).argmax(axis=1).astype(np.int64)
    report = classification_metrics(labels, predictions)
    report["cross_entropy_loss"] = float(
        F.cross_entropy(torch.from_numpy(np.asarray(logits, dtype=np.float32)),
                        torch.from_numpy(np.asarray(labels, dtype=np.int64))).item()
    )
    probabilities = torch.softmax(torch.from_numpy(np.asarray(logits, dtype=np.float32)), dim=1).numpy()
    return report, predictions, probabilities


@torch.inference_mode()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[dict[str, Any], np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    labels_all: list[np.ndarray] = []
    logits_all: list[np.ndarray] = []
    loss_total = 0.0
    count = 0
    for x, y in loader:
        logits = model(x.to(device, non_blocking=False))
        if logits.shape != (len(y), 3) or not torch.isfinite(logits).all():
            raise RuntimeError("Evaluation produced invalid Student/Teacher logits")
        loss_total += float(F.cross_entropy(logits, y.to(device), reduction="sum").item())
        count += int(y.numel())
        labels_all.append(y.numpy())
        logits_all.append(logits.cpu().numpy().astype(np.float32))
    labels = np.concatenate(labels_all)
    logits_array = np.concatenate(logits_all)
    metrics, predictions, probabilities = metric_bundle(labels, logits_array)
    metrics["cross_entropy_loss"] = loss_total / count
    return metrics, labels, logits_array, probabilities


def model_state_hash(model: nn.Module) -> str:
    digest = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        digest.update(name.encode("utf-8"))
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def write_history(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    fields = list(rows[0])
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def save_plot(path: Path, history: list[dict[str, Any]]) -> None:
    epochs = [row["epoch"] for row in history]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(epochs, [row["train_total_loss"] for row in history], label="train total")
    axes[0].plot(epochs, [row["validation_loss"] for row in history], label="validation CE")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[1].plot(epochs, [row["train_macro_f1"] for row in history], label="train")
    axes[1].plot(epochs, [row["validation_macro_f1"] for row in history], label="validation")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Macro-F1")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def build_report(run_dir: Path, teacher: dict[str, Any], student: dict[str, Any], comparison: dict[str, Any], config: dict[str, Any]) -> None:
    lines = [
        "# First FI-2010 Knowledge-Distilled Student", "",
        f"Status: **{config['status']}**", "",
        "## Scope and controls", "",
        "The frozen Teacher A is seed 123, epoch 8. Student training used only the CF2 training matrix and the exact audited Teacher A train/validation endpoints. Validation labels were used for evaluation and checkpoint selection only; they were not passed to the training loss. CF2 test data was not accessed.",
        "The target source row is 145, but its horizon mapping remains unresolved. Candidate segment starts are inferred and are not verified stock/day boundaries. The validation partition remains exploratory and is not day-aware validation.", "",
        "## Architecture and size", "",
        f"Teacher A: existing CNN-LSTM, {teacher['parameter_count']:,} parameters. Student: compact CNN-LSTM with channels {config['student_architecture']['cnn_channels']}, one {config['student_architecture']['lstm_hidden_size']}-unit LSTM layer, and {student['parameter_count']:,} parameters.",
        f"Parameter ratio (Student/Teacher): {comparison['student_teacher_parameter_ratio']:.4f}; parameter reduction: {comparison['parameter_reduction_fraction']:.1%}. Model weight bytes are measured from float32 parameter tensors; serialized checkpoint sizes are recorded in `model_sizes.json`.", "",
        "## Validation comparison", "",
        "| Metric | Teacher A | Student | Student − Teacher |",
        "| --- | ---: | ---: | ---: |",
    ]
    for key, label in (("accuracy", "Accuracy"), ("macro_f1", "Macro-F1"), ("weighted_f1", "Weighted F1")):
        lines.append(f"| {label} | {teacher[key]:.6f} | {student[key]:.6f} | {student[key]-teacher[key]:+.6f} |")
    for class_name in CLASS_ORDER:
        key = f"{class_name.lower()}_recall"
        lines.append(f"| {class_name} recall | {teacher['per_class'][class_name]['recall']:.6f} | {student['per_class'][class_name]['recall']:.6f} | {student['per_class'][class_name]['recall']-teacher['per_class'][class_name]['recall']:+.6f} |")
    lines += [
        f"| Parameter count | {teacher['parameter_count']:,} | {student['parameter_count']:,} | {student['parameter_count']-teacher['parameter_count']:+,} |",
        "", f"Macro-F1 retention relative to Teacher A: **{comparison['macro_f1_retention']:.1%}**.", "",
        "## Distillation and run artifacts", "",
        f"Temperature T={config['distillation']['temperature']}; alpha={config['distillation']['alpha']}. The implementation uses `KLDivLoss(log_softmax(student/T), softmax(teacher/T), reduction='batchmean')`, multiplied by `(1-alpha) * T^2`, plus `alpha * CrossEntropyLoss(student, training_labels)`. Teacher inference is in eval mode under inference mode, and the Teacher state is checked bitwise before and after training.",
        f"Best epoch: {student['best_epoch']}; epochs completed: {student['epochs_completed']}; training duration: {student['training_seconds']:.2f} s. Best checkpoint: `{run_dir / 'best_checkpoint.pt'}`.",
        "See `configuration.json`, `training_history.csv`, `validation_outputs.npz`, `classification_report.json`, `confusion_matrix.csv`, `student_metrics.json`, `teacher_metrics.json`, `comparison.json`, and `model_sizes.json` for traceable results.", "",
        "No inference speedup is claimed; ONNX and C++ benchmarking are out of scope for this experiment.",
    ]
    (run_dir / "STUDENT_DISTILLATION_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(run_dir_arg: str | None = None) -> Path:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; the distillation run refuses CPU fallback")
    device = torch.device("cuda")
    set_seed(42)
    teacher_context = load_teacher_context()
    prepared = teacher_context["prepared"]
    teacher_run = teacher_context["teacher_run"]
    frozen_dir = teacher_context["frozen_dir"]
    full_config = teacher_context["full_config"]

    student_config = StudentConfig()
    distill_config = DistillationConfig()
    results_root = PROJECT_ROOT / "experiments/results/first_student_distillation"
    if run_dir_arg:
        run_dir = Path(run_dir_arg).resolve()
        if run_dir.exists():
            if not run_dir.is_dir():
                raise NotADirectoryError(run_dir)
            status_file = run_dir / "experiment_status.json"
            latest = run_dir / "latest_checkpoint.pt"
            if status_file.is_file() and json.loads(status_file.read_text(encoding="utf-8")).get("status") == "completed":
                raise FileExistsError(f"Refusing to reuse a completed Student run: {run_dir}")
            if not latest.is_file():
                if any(run_dir.iterdir()):
                    raise RuntimeError(f"Existing Student run directory has artifacts but no resumable checkpoint: {run_dir}")
                raise RuntimeError(f"Existing Student run directory is empty; choose a new unique run directory: {run_dir}")
        else:
            run_dir.mkdir(parents=True, exist_ok=False)
    else:
        results_root.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
        run_dir = results_root / f"run_{stamp}"
        run_dir.mkdir(parents=False, exist_ok=False)

    teacher_arch_path = frozen_dir / "architecture_config.json"
    teacher_model_source = PROJECT_ROOT / "experiments/exploratory_deeplob/model.py"
    teacher_data_source = PROJECT_ROOT / "experiments/exploratory_deeplob/data.py"
    teacher_trainer_source = PROJECT_ROOT / "experiments/final_teacher_a/train_final.py"
    source_hashes = {
        "student_training_source_sha256": sha256_file(Path(__file__).resolve()),
        "teacher_checkpoint_sha256": teacher_context["checkpoint_hash"],
        "teacher_architecture_file_sha256": sha256_file(teacher_arch_path),
        "teacher_model_source_sha256": sha256_file(teacher_model_source),
        "teacher_data_source_sha256": sha256_file(teacher_data_source),
        "teacher_trainer_source_sha256": sha256_file(teacher_trainer_source),
        "dataset_sha256": teacher_context["data_hash"],
        "frozen_split_indices_sha256": sha256_file(teacher_context["split_path"]),
    }
    if source_hashes["teacher_trainer_source_sha256"] != EXPECTED_TEACHER_TRAINER_SHA256:
        raise ValueError("Teacher trainer source hash differs from the frozen provenance")

    full_run_config = {
        "experiment": "First controlled FI-2010 Teacher A to Student distillation",
        "status": "initializing",
        "teacher_frozen_directory": str(frozen_dir),
        "teacher_architecture": teacher_context["architecture"],
        "student_architecture": asdict(student_config),
        "distillation": asdict(distill_config),
        "class_order": list(CLASS_ORDER),
        "input_layout": "(batch, 100, 40); ten LOB levels, four features per level",
        "feature_order": "per level: ask_price, ask_volume, bid_price, bid_volume; levels 1 through 10",
        "preprocessing": "Existing Teacher A data loader and ZScore values; first 40 features; no new learned preprocessing",
        "data": {
            "path": str(teacher_context["data_path"]), "sha256": teacher_context["data_hash"],
            "observations": 77909, "file_rows": 149, "target_row_source_number": 145,
            "target_horizon_mapping_verified": False, "cf2_test_data_accessed": False,
        },
        "partition": {
            "teacher_run": str(teacher_run), "split_indices_file": str(teacher_context["split_path"]),
            "candidate_segment_starts_zero_based": full_config["split"]["candidate_segment_starts_zero_based"],
            "candidate_segment_status": full_config["split"]["candidate_segment_status"],
            "validation_fraction_per_candidate_segment": full_config["split"]["validation_fraction_per_candidate_segment"],
            "endpoint_purge_steps": full_config["split"]["endpoint_purge_steps"],
            "train_sequences": len(prepared.train), "validation_sequences": len(prepared.validation),
            "train_endpoints_exact_match": True, "validation_endpoints_exact_match": True,
            "validation_labels_used_for_training_loss": False,
        },
        "source_hashes": source_hashes,
        "teacher_checkpoint_path": str(teacher_context["checkpoint_path"]),
    }
    config_path = run_dir / "configuration.json"
    if config_path.exists():
        saved = json.loads(config_path.read_text(encoding="utf-8"))
        for key in ("teacher_architecture", "student_architecture", "distillation", "class_order", "source_hashes", "data", "partition"):
            saved_value = json.dumps(saved.get(key), sort_keys=True)
            current_value = json.dumps(full_run_config.get(key), sort_keys=True)
            if saved_value != current_value:
                raise RuntimeError(f"Existing run configuration differs in {key}; refusing resume")
    else:
        write_json(config_path, full_run_config)
        shutil.copy2(Path(__file__).resolve(), run_dir / "student_training_source.py")

    teacher_config_fields = {item.name for item in fields(TeacherAConfig)}
    architecture_data = {
        key: value for key, value in teacher_context["architecture"].items()
        if key in teacher_config_fields
    }
    architecture_data["cnn_channels"] = tuple(architecture_data["cnn_channels"])
    teacher_config = TeacherAConfig(**architecture_data)
    teacher = TeacherA(teacher_config).to(device)
    payload = torch.load(teacher_context["checkpoint_path"], map_location="cpu", weights_only=False)
    if "model_state_dict" not in payload:
        raise ValueError("Frozen Teacher checkpoint has no model_state_dict")
    teacher.load_state_dict(payload["model_state_dict"], strict=True)
    teacher.eval()
    for parameter in teacher.parameters():
        parameter.requires_grad_(False)
    teacher_params = sum(parameter.numel() for parameter in teacher.parameters())
    if teacher_params != int(teacher_context["architecture"]["expected_trainable_parameters"]):
        raise ValueError(f"Teacher parameter count mismatch: got {teacher_params}")
    teacher_hash_before = model_state_hash(teacher)

    student = StudentA(student_config).to(device)
    student_params = sum(parameter.numel() for parameter in student.parameters() if parameter.requires_grad)
    if not student_params < teacher_params * 0.5:
        raise ValueError(f"Student is not substantially smaller: {student_params}/{teacher_params} parameters")

    train_loader = DataLoader(prepared.train, batch_size=distill_config.batch_size, shuffle=False,
                              num_workers=0, pin_memory=False, drop_last=False)
    val_loader = DataLoader(prepared.validation, batch_size=distill_config.batch_size, shuffle=False,
                            num_workers=0, pin_memory=False, drop_last=False)
    teacher_training_logits = None
    if distill_config.alpha < 1.0:
        cache_path = PROJECT_ROOT / "experiments/results/student_ablation/teacher_training_logits.npz"
        expected_endpoints = prepared.train.endpoints.astype(np.int64, copy=True)
        split_hash = sha256_file(teacher_context["split_path"])
        if cache_path.is_file():
            with np.load(cache_path, allow_pickle=False) as cache:
                if str(cache["teacher_checkpoint_sha256"].item()) != teacher_context["checkpoint_hash"]:
                    raise RuntimeError("Teacher logit cache checkpoint hash mismatch")
                if str(cache["split_indices_sha256"].item()) != split_hash:
                    raise RuntimeError("Teacher logit cache split hash mismatch")
                if not np.array_equal(cache["endpoints"], expected_endpoints):
                    raise RuntimeError("Teacher logit cache training endpoint alignment mismatch")
                teacher_training_logits = cache["logits"].astype(np.float32, copy=True)
        else:
            cached_parts = []
            with torch.inference_mode():
                for cache_x, _ in train_loader:
                    cache_logits = teacher(cache_x.to(device)).cpu().numpy().astype(np.float32)
                    if cache_logits.shape != (len(cache_x), 3) or not np.isfinite(cache_logits).all():
                        raise RuntimeError("Invalid Teacher logits while building training cache")
                    cached_parts.append(cache_logits)
            teacher_training_logits = np.concatenate(cached_parts, axis=0)
            if teacher_training_logits.shape != (len(prepared.train), 3):
                raise RuntimeError("Teacher cache length differs from training examples")
            temporary_cache = cache_path.with_name(cache_path.name + ".partial.npz")
            if temporary_cache.exists():
                raise RuntimeError("Partial Teacher cache exists; preserve it and inspect before retry")
            np.savez_compressed(temporary_cache, endpoints=expected_endpoints, logits=teacher_training_logits,
                                teacher_checkpoint_sha256=np.asarray(teacher_context["checkpoint_hash"]),
                                split_indices_sha256=np.asarray(split_hash))
            if cache_path.exists():
                raise RuntimeError("Teacher cache appeared during initialization; refusing overwrite")
            temporary_cache.replace(cache_path)
        if teacher_training_logits.shape != (len(prepared.train), 3) or not np.isfinite(teacher_training_logits).all():
            raise RuntimeError("Teacher training cache has invalid dimensions or values")
        probe_x, _ = next(iter(train_loader))
        with torch.inference_mode():
            direct_probe = teacher(probe_x.to(device)).cpu().numpy()
        if not np.allclose(direct_probe, teacher_training_logits[:len(probe_x)], rtol=1e-6, atol=1e-6):
            raise RuntimeError("Cached Teacher logits fail direct numerical equivalence check")

    sample_x, sample_y = next(iter(train_loader))
    with torch.inference_mode():
        student_probe = student(sample_x[:2].to(device))
        if distill_config.alpha < 1.0:
            teacher_probe = teacher(sample_x[:2].to(device))
            if teacher_probe.shape != student_probe.shape or not torch.isfinite(teacher_probe).all():
                raise RuntimeError("Teacher/Student logit compatibility failed")
    if student_probe.shape != (2, 3) or not torch.isfinite(student_probe).all():
        raise RuntimeError("Student produced invalid probe logits")
    del sample_x, sample_y, student_probe
    if distill_config.alpha < 1.0:
        del teacher_probe

    if distill_config.alpha < 1.0:
        teacher_metrics, validation_labels, teacher_logits, teacher_probs = evaluate(teacher, val_loader, device)
        teacher_metrics["parameter_count"] = int(teacher_params)
        teacher_metrics["checkpoint_sha256"] = teacher_context["checkpoint_hash"]
        np.savez_compressed(run_dir / "teacher_validation_outputs.npz", labels=validation_labels,
                            endpoints=prepared.validation.endpoints, logits=teacher_logits,
                            probabilities=teacher_probs, predictions=teacher_logits.argmax(axis=1).astype(np.int64))
        write_json(run_dir / "teacher_metrics.json", teacher_metrics)
    else:
        cache_dir = PROJECT_ROOT / "experiments/results/first_student_distillation/run_20261221T075601.178670Z"
        with np.load(cache_dir / "teacher_validation_outputs.npz", allow_pickle=False) as cached:
            validation_labels = cached["labels"].copy()
            teacher_logits = cached["logits"].astype(np.float32, copy=True)
            teacher_probs = cached["probabilities"].astype(np.float32, copy=True)
            if teacher_logits.shape != (len(validation_labels), 3) or not np.isfinite(teacher_logits).all():
                raise RuntimeError("Cached Teacher validation logits are invalid")
            if teacher_probs.shape != teacher_logits.shape or not np.isfinite(teacher_probs).all():
                raise RuntimeError("Cached Teacher validation probabilities are invalid")
            if not np.array_equal(cached["endpoints"], prepared.validation.endpoints):
                raise RuntimeError("Cached Teacher validation endpoints do not align")
        teacher_metrics = dict(teacher_context["teacher_metrics"])
        teacher_metrics.setdefault("accuracy", teacher_metrics.get("validation_accuracy"))
        teacher_metrics.setdefault("macro_f1", teacher_metrics.get("best_validation_macro_f1"))
        teacher_metrics.setdefault("cross_entropy_loss", teacher_metrics.get("validation_loss_at_selected_checkpoint"))
        if any(teacher_metrics.get(key) is None for key in ("accuracy", "macro_f1", "weighted_f1", "per_class")):
            raise RuntimeError("Frozen Teacher metrics are missing fields needed for the comparison")
        teacher_metrics["parameter_count"] = int(teacher_params)

    optimizer = torch.optim.AdamW(student.parameters(), lr=distill_config.learning_rate,
                                  weight_decay=distill_config.weight_decay)
    criterion = nn.CrossEntropyLoss()
    start_epoch, best_epoch, best_f1, stale = 1, 0, -1.0, 0
    history: list[dict[str, Any]] = []
    latest_path = run_dir / "latest_checkpoint.pt"
    if latest_path.is_file():
        resume = torch.load(latest_path, map_location="cpu", weights_only=False)
        if resume.get("teacher_checkpoint_sha256") != teacher_context["checkpoint_hash"]:
            raise RuntimeError("Latest Student checkpoint Teacher hash mismatch; refusing resume")
        student.load_state_dict(resume["student_state_dict"], strict=True)
        optimizer.load_state_dict(resume["optimizer_state_dict"])
        history = resume["history"]
        best_epoch = int(resume["best_epoch"])
        best_f1 = float(resume["best_validation_macro_f1"])
        stale = int(resume["stale_epochs"])
        start_epoch = int(resume["epoch"]) + 1
        restore_rng_state(resume["rng_state"])
        print(f"Resuming Student from epoch {start_epoch}; latest completed epoch={resume['epoch']}", flush=True)

    write_json(run_dir / "experiment_status.json", {
        "status": "training", "seed": distill_config.seed,
        "starting_epoch": start_epoch, "teacher_hash": teacher_context["checkpoint_hash"],
        "cf2_test_data_accessed": False,
    })
    elapsed_before = float(resume.get("elapsed_training_seconds", 0.0)) if latest_path.is_file() else 0.0
    best_path = run_dir / "best_checkpoint.pt"
    training_started = time.perf_counter()

    epoch_range = (range(start_epoch, distill_config.maximum_epochs + 1)
                   if stale < distill_config.early_stopping_patience else ())
    for epoch in epoch_range:
        epoch_started = time.perf_counter()
        student.train()
        train_labels: list[np.ndarray] = []
        train_predictions: list[np.ndarray] = []
        ce_total = kd_total = total_loss = 0.0
        train_count = 0
        train_cache_cursor = 0
        for x, labels in train_loader:
            x_device = x.to(device, non_blocking=False)
            y_device = labels.to(device, non_blocking=False)
            teacher_batch_logits = None
            if distill_config.alpha < 1.0:
                with torch.inference_mode():
                    cache_start = train_cache_cursor
                train_cache_cursor += len(labels)
                teacher_batch_logits = torch.from_numpy(teacher_training_logits[cache_start:train_cache_cursor]).to(device)
                if teacher_batch_logits.shape != (len(labels), 3):
                    raise RuntimeError("Cached Teacher batch does not align with current training batch")
            optimizer.zero_grad(set_to_none=True)
            student_batch_logits = student(x_device)
            if student_batch_logits.shape != (len(labels), 3) or not torch.isfinite(student_batch_logits).all():
                raise RuntimeError("Invalid Student logits during training")
            ce_loss = criterion(student_batch_logits, y_device)
            if teacher_batch_logits is None:
                kd_loss = student_batch_logits.new_zeros(())
            else:
                if teacher_batch_logits.shape != student_batch_logits.shape or not torch.isfinite(teacher_batch_logits).all():
                    raise RuntimeError("Teacher/Student batch logits are not aligned")
                kd_loss = F.kl_div(F.log_softmax(student_batch_logits / distill_config.temperature, dim=1),
                                   F.softmax(teacher_batch_logits / distill_config.temperature, dim=1),
                                   reduction="batchmean")
            loss = (
                distill_config.alpha * ce_loss
                + (1.0 - distill_config.alpha) * (distill_config.temperature ** 2) * kd_loss
            )
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite distillation loss at epoch {epoch}")
            loss.backward()
            optimizer.step()
            total_loss += float(loss.detach().item()) * len(labels)
            ce_total += float(ce_loss.detach().item()) * len(labels)
            kd_total += float(kd_loss.detach().item()) * len(labels)
            train_count += len(labels)
            train_labels.append(labels.numpy())
            train_predictions.append(student_batch_logits.detach().argmax(1).cpu().numpy())

        if distill_config.alpha < 1.0 and train_cache_cursor != len(prepared.train):
            raise RuntimeError("Teacher cache was not consumed exactly once in chronological order")
        train_y = np.concatenate(train_labels)
        train_pred = np.concatenate(train_predictions)
        train_metrics = classification_metrics(train_y, train_pred)
        student_validation_metrics, val_labels, student_val_logits, student_val_probs = evaluate(student, val_loader, device)
        if not np.array_equal(val_labels, validation_labels):
            raise RuntimeError("Student and Teacher validation examples/labels differ")
        epoch_seconds = time.perf_counter() - epoch_started
        row = {
            "epoch": epoch,
            "train_total_loss": total_loss / train_count,
            "train_cross_entropy": ce_total / train_count,
            "train_kl_batchmean": kd_total / train_count,
            "train_macro_f1": train_metrics["macro_f1"],
            "validation_loss": student_validation_metrics["cross_entropy_loss"],
            "validation_accuracy": student_validation_metrics["accuracy"],
            "validation_macro_f1": student_validation_metrics["macro_f1"],
            "validation_weighted_f1": student_validation_metrics["weighted_f1"],
            "learning_rate": float(optimizer.param_groups[0]["lr"]),
            "epoch_seconds": epoch_seconds,
        }
        history.append(row)
        write_history(run_dir / "training_history.csv", history)
        improved = row["validation_macro_f1"] > best_f1 + distill_config.early_stopping_min_delta
        if improved:
            best_f1 = float(row["validation_macro_f1"])
            best_epoch = epoch
            stale = 0
            torch.save({
                "student_state_dict": student.state_dict(), "student_config": asdict(student_config),
                "distillation_config": asdict(distill_config), "epoch": epoch,
                "validation_macro_f1": best_f1, "validation_loss": row["validation_loss"],
                "teacher_checkpoint_sha256": teacher_context["checkpoint_hash"],
                "class_order": list(CLASS_ORDER),
            }, best_path)
        else:
            stale += 1
        torch.save({
            "student_state_dict": student.state_dict(), "optimizer_state_dict": optimizer.state_dict(),
            "epoch": epoch, "history": history, "best_epoch": best_epoch,
            "best_validation_macro_f1": best_f1, "stale_epochs": stale,
            "elapsed_training_seconds": elapsed_before + time.perf_counter() - training_started,
            "rng_state": capture_rng_state(), "teacher_checkpoint_sha256": teacher_context["checkpoint_hash"],
            "student_config": asdict(student_config), "distillation_config": asdict(distill_config),
        }, latest_path)
        print(
            f"epoch={epoch}/{distill_config.maximum_epochs} train_loss={row['train_total_loss']:.6f} "
            f"train_f1={row['train_macro_f1']:.6f} val_loss={row['validation_loss']:.6f} "
            f"val_f1={row['validation_macro_f1']:.6f} epoch_sec={epoch_seconds:.1f}", flush=True,
        )
        write_json(run_dir / "experiment_status.json", {
            "status": "training", "seed": distill_config.seed, "current_epoch": epoch,
            "best_epoch": best_epoch, "best_validation_macro_f1": best_f1,
            "cf2_test_data_accessed": False,
        })
        if stale >= distill_config.early_stopping_patience:
            print(f"Early stopping at epoch {epoch}; best epoch={best_epoch}", flush=True)
            break

    if not best_path.is_file():
        raise RuntimeError("Student training produced no best checkpoint")
    best_payload = torch.load(best_path, map_location="cpu", weights_only=False)
    student.load_state_dict(best_payload["student_state_dict"], strict=True)
    student_metrics, final_labels, final_logits, final_probs = evaluate(student, val_loader, device)
    final_predictions = final_logits.argmax(axis=1).astype(np.int64)
    if not np.array_equal(final_labels, validation_labels):
        raise RuntimeError("Final Student validation ordering differs from the Teacher")
    final_checkpoint_path = run_dir / "final_checkpoint.pt"
    final_checkpoint_payload = {
        "student_state_dict": student.state_dict(), "epoch": history[-1]["epoch"],
        "best_epoch": best_epoch, "best_validation_macro_f1": best_f1,
        "teacher_checkpoint_sha256": teacher_context["checkpoint_hash"],
    }
    if final_checkpoint_path.is_file():
        existing_final = torch.load(final_checkpoint_path, map_location="cpu", weights_only=False)
        existing_state = existing_final.get("student_state_dict", {})
        current_state = final_checkpoint_payload["student_state_dict"]
        if (existing_final.get("best_epoch") != best_epoch
                or existing_final.get("teacher_checkpoint_sha256") != teacher_context["checkpoint_hash"]
                or existing_state.keys() != current_state.keys()
                or any(not torch.equal(existing_state[name], current_state[name].detach().cpu()) for name in current_state)):
            raise RuntimeError("Existing final checkpoint differs from the verified best checkpoint; refusing overwrite")
    else:
        torch.save(final_checkpoint_payload, final_checkpoint_path)

    if teacher is not None:
        teacher_hash_after = model_state_hash(teacher)
        if teacher_hash_after != teacher_hash_before:
            raise RuntimeError("Frozen Teacher parameters changed during Student training")
        if any(parameter.grad is not None for parameter in teacher.parameters()):
            raise RuntimeError("Frozen Teacher unexpectedly received gradients")
        if sha256_file(teacher_context["checkpoint_path"]) != teacher_context["checkpoint_hash"]:
            raise RuntimeError("Frozen Teacher checkpoint hash changed during Student training")
    elif sha256_file(teacher_context["checkpoint_path"]) != teacher_context["checkpoint_hash"]:
        raise RuntimeError("Frozen Teacher checkpoint hash changed during supervised Student training")

    student_metrics.update({
        "seed": distill_config.seed, "best_epoch": best_epoch,
        "epochs_completed": len(history),
        "training_seconds": elapsed_before + time.perf_counter() - training_started,
        "parameter_count": int(student_params),
        "trainable_weight_bytes_fp32": int(student_params * 4),
        "teacher_parameter_count": int(teacher_params),
        "class_order": list(CLASS_ORDER),
        "teacher_checkpoint_sha256": teacher_context["checkpoint_hash"],
        "cf2_test_data_accessed": False,
    })
    teacher_metrics.update({
        "parameter_count": int(teacher_params),
        "trainable_weight_bytes_fp32": int(teacher_params * 4),
        "cf2_test_data_accessed": False,
    })
    comparison = {
        "teacher": teacher_metrics,
        "student": student_metrics,
        "differences_student_minus_teacher": {
            key: float(student_metrics[key] - teacher_metrics[key])
            for key in ("accuracy", "macro_f1", "weighted_f1")
        },
        "class_recall_differences_student_minus_teacher": {
            name: float(student_metrics["per_class"][name]["recall"] - teacher_metrics["per_class"][name]["recall"])
            for name in CLASS_ORDER
        },
        "student_teacher_parameter_ratio": float(student_params / teacher_params),
        "parameter_reduction_fraction": float(1.0 - student_params / teacher_params),
        "student_teacher_model_weight_size_ratio": float((student_params * 4) / (teacher_params * 4)),
        "macro_f1_retention": float(student_metrics["macro_f1"] / teacher_metrics["macro_f1"]),
        "validation_examples_identical": bool(np.array_equal(final_labels, validation_labels)),
        "validation_endpoints_identical": True,
        "cf2_test_data_accessed": False,
    }
    write_json(run_dir / "student_metrics.json", student_metrics)
    write_json(run_dir / "teacher_metrics.json", teacher_metrics)
    write_json(run_dir / "comparison.json", comparison)
    write_json(run_dir / "classification_report.json", classification_report(
        final_labels, final_predictions, labels=[0, 1, 2], target_names=list(CLASS_ORDER),
        output_dict=True, zero_division=0,
    ))
    np.savetxt(run_dir / "confusion_matrix.csv", np.asarray(student_metrics["confusion_matrix"], dtype=np.int64),
               fmt="%d", delimiter=",")
    np.savez_compressed(
        run_dir / "validation_outputs.npz",
        labels=final_labels,
        endpoints=prepared.validation.endpoints,
        teacher_logits=teacher_logits,
        teacher_probabilities=teacher_probs,
        teacher_predictions=teacher_logits.argmax(axis=1).astype(np.int64),
        student_logits=final_logits,
        student_probabilities=final_probs,
        student_predictions=final_predictions,
    )
    sizes = {
        "teacher_parameter_count": int(teacher_params),
        "student_parameter_count": int(student_params),
        "teacher_float32_weight_bytes": int(teacher_params * 4),
        "student_float32_weight_bytes": int(student_params * 4),
        "student_teacher_parameter_ratio": float(student_params / teacher_params),
        "student_teacher_float32_weight_ratio": float((student_params * 4) / (teacher_params * 4)),
        "teacher_frozen_checkpoint_file_bytes": int(teacher_context["checkpoint_path"].stat().st_size),
        "student_best_checkpoint_file_bytes": int(best_path.stat().st_size),
        "student_final_checkpoint_file_bytes": int((run_dir / "final_checkpoint.pt").stat().st_size),
    }
    write_json(run_dir / "model_sizes.json", sizes)
    save_plot(run_dir / "training_curves.png", history)
    full_run_config["status"] = "completed"
    full_run_config["student_parameter_count"] = int(student_params)
    full_run_config["teacher_parameter_count"] = int(teacher_params)
    full_run_config["student_weight_bytes_fp32"] = int(student_params * 4)
    write_json(config_path, full_run_config)
    student_report_bundle = dict(student_metrics)
    build_report(run_dir, teacher_metrics, student_report_bundle, comparison, full_run_config)
    write_json(run_dir / "experiment_status.json", {
        "status": "completed", "seed": distill_config.seed,
        "best_epoch": best_epoch, "epochs_completed": len(history),
        "best_validation_macro_f1": best_f1,
        "training_seconds": student_metrics["training_seconds"],
        "teacher_unchanged": True, "teacher_received_gradients": False,
        "cf2_test_data_accessed": False,
    })
    print(f"STUDENT_RUN_DIR={run_dir}", flush=True)
    print(f"TEACHER parameters={teacher_params}, STUDENT parameters={student_params}", flush=True)
    print(f"Student best epoch={best_epoch}, validation macro-F1={student_metrics['macro_f1']:.6f}", flush=True)
    return run_dir


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", default=os.environ.get("FI2010_STUDENT_RUN_DIR"))
    args = parser.parse_args()
    run(args.run_dir)


if __name__ == "__main__":
    main()
