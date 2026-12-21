"""Controlled three-seed exploratory Teacher A optimization on audited CF2 split."""

from __future__ import annotations

import csv
import ctypes
import gc
import hashlib
import json
import os
import random
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import classification_report, confusion_matrix
from torch import nn
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.exploratory_deeplob.data import load_and_prepare  # noqa: E402
from experiments.exploratory_deeplob.evaluation import CLASS_NAMES, classification_metrics  # noqa: E402
from experiments.exploratory_deeplob.model import TeacherA, TeacherAConfig, count_parameters  # noqa: E402

BASE_RUN = PROJECT_ROOT / "experiments/results/teacher_a_local_aggressive_weighted_20261212T185144.541455Z"
_KAGGLE_ENV = Path("/kaggle/working").is_dir() and Path("/kaggle/input").is_dir()
_REMOTE_GPU_ENV = _KAGGLE_ENV or os.environ.get("FI2010_COLAB_PREFLIGHT_OK") == "1"
_DEFAULT_RESULTS_ROOT = (Path("/kaggle/working/final_teacher_a_optimization") if _KAGGLE_ENV
                         else PROJECT_ROOT / "experiments/results")
RESULTS_ROOT = Path(os.environ.get("FI2010_RESULTS_ROOT", str(_DEFAULT_RESULTS_ROOT)))
_LOCAL_TRAIN_DATA = PROJECT_ROOT / "Extracteed/BenchmarkDatasets/NoAuction/1.NoAuction_Zscore/NoAuction_Zscore_Training/Train_Dst_NoAuction_ZScore_CF_2.txt"
_KAGGLE_TRAIN_DATA = Path(os.environ.get(
    "FI2010_TRAIN_PATH",
    "/kaggle/input/fi2010-noauction-zscore-cf2-train/Train_Dst_NoAuction_ZScore_CF_2.txt",
))
DATA_PATH = Path(os.environ.get(
    "FI2010_TRAIN_PATH", str(_KAGGLE_TRAIN_DATA if _KAGGLE_ENV else _LOCAL_TRAIN_DATA)
))
SEEDS = (42, 123, 2026)
CLASS_NAMES_LOCAL = ("Up", "Stationary", "Down")
GRAD_CLIP_NORM = 1.0
RESOURCE_MIN_RAM = 1024**3
RESOURCE_MIN_COMMIT = 256 * 1024**2
RESOURCE_MIN_GPU_FREE = 1024**3
RESOURCE_GUARD_RETRIES = 2
RESOURCE_GUARD_RETRY_DELAY_SECONDS = 15


class TeeStream:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, value):
        for stream in self.streams:
            stream.write(value)
            stream.flush()
        return len(value)

    def flush(self):
        for stream in self.streams:
            stream.flush()


def sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while block := f.read(chunk_size):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def atomic_torch_save(obj: Any, path: Path) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, temp)
    os.replace(temp, path)


class MEMORYSTATUSEX(ctypes.Structure):
    _fields_ = [
        ("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
        ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
        ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
        ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
        ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
    ]


def windows_memory() -> dict[str, int | None]:
    try:
        if os.name != "nt":
            values: dict[str, int] = {}
            with Path("/proc/meminfo").open(encoding="ascii") as stream:
                for line in stream:
                    key, raw = line.split(":", 1)
                    fields = raw.split()
                    if fields and fields[0].isdigit():
                        values[key] = int(fields[0]) * 1024
            avail_ram = values.get("MemAvailable")
            commit_limit = values.get("CommitLimit")
            committed = values.get("Committed_AS")
            return {
                "ram_total_bytes": values.get("MemTotal"),
                "ram_available_bytes": avail_ram,
                "commit_total_bytes": commit_limit,
                "commit_available_bytes": (max(0, commit_limit - committed)
                                            if commit_limit is not None and committed is not None else None),
            }
        status = MEMORYSTATUSEX()
        status.dwLength = ctypes.sizeof(status)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            raise OSError("GlobalMemoryStatusEx returned false")
        return {
            "ram_total_bytes": int(status.ullTotalPhys),
            "ram_available_bytes": int(status.ullAvailPhys),
            "commit_total_bytes": int(status.ullTotalPageFile),
            "commit_available_bytes": int(status.ullAvailPageFile),
        }
    except Exception:
        return {"ram_total_bytes": None, "ram_available_bytes": None,
                "commit_total_bytes": None, "commit_available_bytes": None}


def gpu_memory() -> dict[str, int | None]:
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.free,memory.used,utilization.gpu",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, check=True, timeout=10,
        )
        free_mib, used_mib, utilization = [int(x.strip()) for x in result.stdout.splitlines()[0].split(",")]
        return {"gpu_free_bytes": free_mib * 1024**2, "gpu_used_bytes": used_mib * 1024**2,
                "gpu_utilization_pct": utilization}
    except Exception:
        return {"gpu_free_bytes": None, "gpu_used_bytes": None, "gpu_utilization_pct": None}


def resource_snapshot() -> dict[str, Any]:
    return {**windows_memory(), **gpu_memory(),
            "gpu_allocated_bytes": int(torch.cuda.memory_allocated()) if torch.cuda.is_available() else None,
            "gpu_reserved_bytes": int(torch.cuda.memory_reserved()) if torch.cuda.is_available() else None}


def resource_guard(snapshot: dict[str, Any], *, retries: int = RESOURCE_GUARD_RETRIES) -> None:
    """Keep hard resource limits, but avoid stopping on one transient sample."""
    current = snapshot
    for attempt in range(retries + 1):
        ram = current.get("ram_available_bytes")
        commit = current.get("commit_available_bytes")
        gpu_free = current.get("gpu_free_bytes")
        failures = []
        if ram is not None and ram < RESOURCE_MIN_RAM:
            failures.append(f"available RAM {ram} < {RESOURCE_MIN_RAM}")
        if commit is not None and commit < RESOURCE_MIN_COMMIT:
            failures.append(f"available commit {commit} < {RESOURCE_MIN_COMMIT}")
        if gpu_free is not None and gpu_free < RESOURCE_MIN_GPU_FREE:
            failures.append(f"free GPU memory {gpu_free} < {RESOURCE_MIN_GPU_FREE}")
        if not failures:
            return
        if attempt < retries:
            time.sleep(RESOURCE_GUARD_RETRY_DELAY_SECONDS)
            current = resource_snapshot()
    raise RuntimeError("Resource guard tripped after rechecks: " + "; ".join(failures))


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
    torch.set_rng_state(state["torch_cpu"])
    if torch.cuda.is_available() and state.get("torch_cuda_all"):
        torch.cuda.set_rng_state_all(state["torch_cuda_all"])


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.enabled = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def read_base_config() -> tuple[dict[str, Any], dict[str, Any]]:
    config = json.loads((BASE_RUN / "configuration.json").read_text(encoding="utf-8"))
    metadata = json.loads((BASE_RUN / "data_provenance.json").read_text(encoding="utf-8"))
    if not BASE_RUN.is_dir():
        raise FileNotFoundError(f"Audited base run missing: {BASE_RUN}")
    return config, metadata


def make_experiment_config(base: dict[str, Any], seed: int) -> dict[str, Any]:
    return {
        "experiment": "Final controlled exploratory Teacher A optimization",
        "experiment_scope": "exploratory CF2 training/validation partition; not a verified stock/day-aware benchmark",
        "seed": seed,
        "data": {
            "path": str(DATA_PATH.resolve()), "sha256": base["dataset_sha256"],
            "observations": 77909, "file_rows": 149, "model_features": 40,
            "target_row_source_number": 145, "target_horizon": None,
            "target_horizon_mapping_status": "unresolved",
            "cf2_test_data_accessed": False,
        },
        "split": {
            "candidate_segment_starts_zero_based": base["candidate_segment_starts_zero_based"],
            "candidate_segment_status": "inferred_candidates_not_verified_stock_day_boundaries",
            "validation_fraction_per_candidate_segment": 0.2,
            "sequence_length": 100, "endpoint_purge_steps": 10,
            "train_sequences": 61780, "validation_sequences": 15039,
            "same_frozen_indices_for_all_seeds": True,
        },
        "data_loader": {
            "workers": 0, "pin_memory": False,
            "cuda_transfer_non_blocking": False,
            "memory_note": "single-process loading with pageable CPU batches; releases batch references after each update",
        },
        "model": {
            "architecture": "existing TeacherA CNN-LSTM; source is imported unchanged",
            "cnn_channels": [32, 64], "cnn_kernel_size": 3, "pooled_lob_levels": 5,
            "lstm_hidden_size": 128, "lstm_layers": 2, "dropout": 0.3,
            "input_features": 40, "sequence_length": 100, "num_classes": 3,
            "expected_trainable_parameters": 369699,
        },
        "training": {
            "optimizer": "AdamW", "learning_rate": 0.0003, "weight_decay": 0.0005,
            "batch_size": 256, "maximum_epochs": 30, "device": "cuda",
            "cudnn_enabled": False, "shuffle_training_windows": False,
            "loss": "weighted CrossEntropyLoss; sqrt inverse-frequency class weights from training labels only",
            "validation_loss": "unweighted CrossEntropyLoss",
            "class_weight_formula": "raw_c=sqrt(N/(K*n_c)); weights=raw/mean(raw)",
            "gradient_clipping": {"method": "global L2 norm", "max_norm": GRAD_CLIP_NORM},
            "scheduler": {"type": "ReduceLROnPlateau", "monitor": "validation_loss", "mode": "min",
                          "factor": 0.5, "patience": 2, "threshold": 0.0001,
                          "threshold_mode": "rel", "min_lr": 0.000001},
            "early_stopping": {"monitor": "validation_macro_f1", "patience": 5,
                               "min_delta": 0.0001},
            "checkpoint_selection": "highest validation macro-F1; validation loss is secondary diagnostic",
        },
        "resource_guard": {"minimum_available_ram_bytes": RESOURCE_MIN_RAM,
                           "minimum_commit_available_bytes": RESOURCE_MIN_COMMIT,
                           "minimum_free_gpu_bytes": RESOURCE_MIN_GPU_FREE,
                           "rechecks": RESOURCE_GUARD_RETRIES,
                           "recheck_interval_seconds": RESOURCE_GUARD_RETRY_DELAY_SECONDS,
                           "action": "stop after saving the latest epoch checkpoint if limits remain exceeded across two 15-second rechecks"},
    }


def audit_split_and_weights(parent_dir: Path, base_config: dict[str, Any], base_meta: dict[str, Any]):
    if not DATA_PATH.is_file():
        raise FileNotFoundError(f"CF2 training file not found: {DATA_PATH}")
    actual_hash = sha256_file(DATA_PATH)
    if actual_hash != base_config["dataset_sha256"]:
        raise ValueError(f"CF2 training SHA-256 mismatch: {actual_hash}")
    if base_config["target_row_source_number"] != 145 or base_config["sequence_length"] != 100:
        raise ValueError("Audited target row or sequence length differs from requested experiment")
    prepared = load_and_prepare(
        DATA_PATH,
        candidate_segment_starts=base_config["candidate_segment_starts_zero_based"],
        target_row=base_config["target_row_source_number"],
        sequence_length=base_config["sequence_length"],
        validation_fraction=base_config["train_validation_split"]["validation_fraction_per_segment"],
        expected_sha256=base_config["dataset_sha256"], expected_observations=77909,
    )
    if len(prepared.train) != base_config["train_validation_split"]["train_sequences"]:
        raise ValueError("Reused train sequence count differs from audited experiment")
    if len(prepared.validation) != base_config["train_validation_split"]["validation_sequences"]:
        raise ValueError("Reused validation sequence count differs from audited experiment")
    if prepared.metadata["all_candidate_segments_reported"] != base_meta["all_candidate_segments_reported"]:
        raise ValueError("Reconstructed raw split ranges differ from the saved provenance")
    old_npz_path = BASE_RUN / "validation_predictions.npz"
    if not old_npz_path.is_file():
        raise FileNotFoundError("Saved validation predictions are required to verify existing endpoints")
    with np.load(old_npz_path) as old:
        if not np.array_equal(prepared.validation.endpoints, old["endpoints"]):
            raise ValueError("Validation endpoints differ from the saved prior experiment")
    train_labels = prepared.train.y[prepared.train.endpoints, prepared.train.target_index]
    counts = np.bincount(train_labels, minlength=3).astype(np.int64)
    if counts.tolist() != [11951, 38243, 11586]:
        raise ValueError(f"Training-only label counts changed: {counts.tolist()}")
    n = float(counts.sum())
    raw_weights = np.sqrt(n / (3.0 * counts.astype(np.float64)))
    weights64 = raw_weights / raw_weights.mean()
    weights32 = weights64.astype(np.float32)
    split_file = parent_dir / "frozen_split_indices.npz"
    np.savez_compressed(
        split_file,
        train_endpoints=prepared.train.endpoints,
        validation_endpoints=prepared.validation.endpoints,
        candidate_segment_starts=np.asarray(base_config["candidate_segment_starts_zero_based"], dtype=np.int64),
    )
    audit = {
        "dataset_sha256": actual_hash,
        "train_observations": 77909,
        "train_sequences": len(prepared.train), "validation_sequences": len(prepared.validation),
        "target_row_source_number": 145, "target_horizon_mapping_verified": False,
        "validation_endpoints_exact_match_saved_prior_outputs": True,
        "raw_ranges_exact_match_saved_provenance": True,
        "train_endpoint_array_saved_here": str(split_file.resolve()),
        "segment_status": prepared.metadata["candidate_segment_status"],
        "sequence_length": 100, "endpoint_purge_steps": 10,
        "class_counts_from_training_labels_only": {
            CLASS_NAMES_LOCAL[i]: int(counts[i]) for i in range(3)
        },
        "mild_weight_formula": "sqrt(N/(K*n_c)), normalized to arithmetic mean one",
        "mild_class_weights_float32": weights32.tolist(),
        "mild_class_weights_float64": weights64.tolist(),
        "cf2_test_data_accessed": False,
    }
    write_json(parent_dir / "partition_and_weight_audit.json", audit)
    return prepared, torch.tensor(weights32, device="cuda", dtype=torch.float32), audit


def build_loaders(prepared, batch_size: int):
    train_loader = DataLoader(prepared.train, batch_size=batch_size, shuffle=False,
                              num_workers=0, pin_memory=False, drop_last=False)
    val_loader = DataLoader(prepared.validation, batch_size=batch_size, shuffle=False,
                            num_workers=0, pin_memory=False, drop_last=False)
    return train_loader, val_loader


def smoke_test(parent_dir: Path, train_loader: DataLoader, val_loader: DataLoader,
               class_weights: torch.Tensor) -> dict[str, Any]:
    set_seed(42)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; CPU fallback is prohibited")
    if not _REMOTE_GPU_ENV and "RTX 4060" not in torch.cuda.get_device_name(0):
        raise RuntimeError(f"Unexpected CUDA device: {torch.cuda.get_device_name(0)}")
    model = TeacherA(TeacherAConfig(dropout=0.3)).cuda()
    if count_parameters(model) != 369699:
        raise RuntimeError(f"Teacher A parameter count mismatch: {count_parameters(model)}")
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0003, weight_decay=0.0005)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    x, y = next(iter(train_loader))
    if tuple(x.shape[1:]) != (100, 40):
        raise ValueError(f"Smoke train input shape mismatch: {tuple(x.shape)}")
    x, y = x.cuda(), y.cuda()
    optimizer.zero_grad(set_to_none=True)
    logits = model(x)
    loss = criterion(logits, y)
    if logits.shape != (x.shape[0], 3) or not torch.isfinite(loss):
        raise RuntimeError("Smoke forward/loss produced invalid values")
    loss.backward()
    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP_NORM)
    if not torch.isfinite(grad_norm):
        raise RuntimeError("Smoke backward produced non-finite gradient norm")
    optimizer.step()
    vx, vy = next(iter(val_loader))
    with torch.inference_mode():
        v_logits = model(vx.cuda(non_blocking=True))
        v_probs = torch.softmax(v_logits, dim=1)
    if v_logits.shape != (vy.shape[0], 3) or not torch.allclose(
        v_probs.sum(dim=1), torch.ones(vy.shape[0], device="cuda"), atol=1e-5
    ):
        raise RuntimeError("Smoke validation output/probability check failed")
    ckpt_path = parent_dir / "smoke_test_checkpoint.pt"
    atomic_torch_save({"model_state_dict": model.state_dict()}, ckpt_path)
    reloaded = TeacherA(TeacherAConfig(dropout=0.3)).cuda()
    reloaded.load_state_dict(torch.load(ckpt_path, map_location="cuda", weights_only=False)["model_state_dict"], strict=True)
    model.eval()
    reloaded.eval()
    with torch.no_grad():
        original_logits = model(vx.cuda(non_blocking=True))
        reload_logits = reloaded(vx.cuda(non_blocking=True))
    max_diff = float((reload_logits - original_logits).abs().max().item())
    if max_diff != 0.0:
        raise RuntimeError(f"Smoke checkpoint reload logits differ: max_abs={max_diff}")
    result = {
        "status": "passed", "device": torch.cuda.get_device_name(0),
        "cudnn_enabled": torch.backends.cudnn.enabled,
        "input_shape": list(x.shape), "output_shape": list(logits.shape),
        "train_weighted_loss": float(loss.detach().item()), "gradient_norm_before_clip": float(grad_norm.item()),
        "checkpoint_reload_max_abs_logit_difference": max_diff,
        "parameter_count": count_parameters(model), "gpu_peak_allocated_bytes": int(torch.cuda.max_memory_allocated()),
        "cf2_test_data_accessed": False,
    }
    write_json(parent_dir / "smoke_test.json", result)
    return result


@torch.inference_mode()
def validation_pass(model: nn.Module, loader: DataLoader, criterion: nn.Module, device: torch.device,
                    *, collect_outputs: bool = False):
    model.eval()
    total_loss = 0.0
    count = 0
    y_all, pred_all, logits_all = [], [], []
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        loss = criterion(logits, y)
        total_loss += float(loss.item()) * y.shape[0]
        count += int(y.shape[0])
        y_all.append(y.cpu().numpy())
        pred_all.append(logits.argmax(dim=1).cpu().numpy())
        if collect_outputs:
            logits_all.append(logits.cpu().numpy())
    labels = np.concatenate(y_all)
    preds = np.concatenate(pred_all).astype(np.int64)
    metrics = classification_metrics(labels, preds)
    if collect_outputs:
        logits = np.concatenate(logits_all).astype(np.float32)
        probs = torch.softmax(torch.from_numpy(logits), dim=1).numpy().astype(np.float32)
        return total_loss / count, metrics, labels, logits, probs, preds
    return total_loss / count, metrics


def write_history_csv(history: list[dict[str, Any]], path: Path) -> None:
    fields = ["epoch", "train_weighted_loss", "train_macro_f1", "train_accuracy",
              "validation_unweighted_loss", "validation_macro_f1", "validation_accuracy",
              "learning_rate", "epoch_seconds", "gpu_peak_allocated_bytes",
              "ram_available_bytes", "commit_available_bytes", "gpu_free_bytes", "gpu_utilization_pct"]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows({k: row.get(k) for k in fields} for row in history)


def save_seed_outputs(seed_dir: Path, model: nn.Module, best_epoch: int, best_f1: float,
                      best_loss: float, val_loader: DataLoader, endpoints: np.ndarray,
                      class_weights: torch.Tensor, config: dict[str, Any], history: list[dict[str, Any]],
                      train_loader: DataLoader, total_seconds: float, device: torch.device) -> dict[str, Any]:
    payload = torch.load(seed_dir / "best_checkpoint.pt", map_location=device, weights_only=False)
    model.load_state_dict(payload["model_state_dict"], strict=True)
    val_loss, metrics, labels, logits, probabilities, predictions = validation_pass(
        model, val_loader, nn.CrossEntropyLoss(), device, collect_outputs=True
    )
    np.savez_compressed(seed_dir / "validation_outputs.npz", labels=labels, logits=logits,
                        probabilities=probabilities, predictions=predictions, endpoints=endpoints)
    cm = np.asarray(metrics["confusion_matrix"], dtype=np.int64)
    np.savetxt(seed_dir / "confusion_matrix.csv", cm, fmt="%d", delimiter=",")
    report = classification_report(labels, predictions, labels=[0, 1, 2],
                                   target_names=list(CLASS_NAMES_LOCAL), output_dict=True, zero_division=0)
    write_json(seed_dir / "classification_report.json", report)
    actual_counts = np.bincount(labels, minlength=3)
    predicted_counts = np.bincount(predictions, minlength=3)
    distribution = {
        CLASS_NAMES_LOCAL[i]: {"actual_count": int(actual_counts[i]),
                               "actual_fraction": float(actual_counts[i] / labels.size),
                               "predicted_count": int(predicted_counts[i]),
                               "predicted_fraction": float(predicted_counts[i] / labels.size)}
        for i in range(3)
    }
    write_json(seed_dir / "predicted_class_distribution.json", distribution)
    recalls = {name: metrics["per_class"][name]["recall"] for name in CLASS_NAMES_LOCAL}
    train_rows = [r for r in history if r["epoch"] == best_epoch]
    train_best = train_rows[0] if train_rows else {}
    result = {
        "seed": config["seed"], "status": "completed", "best_epoch": best_epoch,
        "epochs_completed": len(history), "best_validation_macro_f1": float(best_f1),
        "validation_loss_at_selected_checkpoint": float(val_loss),
        "validation_accuracy": metrics["accuracy"], "weighted_f1": metrics["weighted_f1"],
        "per_class": metrics["per_class"], "class_recalls": recalls,
        "confusion_matrix_actual_rows_predicted_columns": cm.tolist(),
        "actual_class_distribution": {k: v["actual_count"] for k, v in distribution.items()},
        "predicted_class_distribution": {k: v["predicted_count"] for k, v in distribution.items()},
        "train_macro_f1_at_best_epoch": train_best.get("train_macro_f1"),
        "train_validation_macro_f1_gap_at_best_epoch": (
            float(train_best["train_macro_f1"] - best_f1) if train_best else None
        ),
        "total_training_seconds": total_seconds,
        "parameter_count": count_parameters(model),
        "class_weights_training_only": class_weights.detach().cpu().tolist(),
        "checkpoint_files": {"best": "best_checkpoint.pt", "final": "final_checkpoint.pt",
                             "latest": "latest_checkpoint.pt"},
        "validation_outputs_file": "validation_outputs.npz",
        "cf2_test_data_accessed": False,
        "segment_status": config["split"]["candidate_segment_status"],
        "target_horizon_mapping_verified": False,
    }
    write_json(seed_dir / "seed_metrics.json", result)
    return result


def train_seed(parent_dir: Path, seed: int, prepared, weights: torch.Tensor,
               base_config: dict[str, Any], base_meta: dict[str, Any],
               train_loader: DataLoader, val_loader: DataLoader) -> dict[str, Any]:
    seed_dir = parent_dir / f"seed_{seed}"
    seed_dir.mkdir(parents=True, exist_ok=True)
    status_path = seed_dir / "run_status.json"
    if status_path.is_file():
        prior_status = json.loads(status_path.read_text(encoding="utf-8"))
        if prior_status.get("status") == "completed":
            metrics_path = seed_dir / "seed_metrics.json"
            required_artifacts = (
                "best_checkpoint.pt", "final_checkpoint.pt", "training_history.csv",
                "validation_outputs.npz", "classification_report.json", "confusion_matrix.csv",
                "configuration.json", "seed_metrics.json",
            )
            missing = [name for name in required_artifacts if not (seed_dir / name).is_file()]
            if missing:
                raise RuntimeError(f"Seed {seed} is marked complete but required artifacts are missing: {missing}")
            print(f"seed={seed} already completed; reusing saved artifacts at {seed_dir}", flush=True)
            return json.loads(metrics_path.read_text(encoding="utf-8"))
    latest_path = seed_dir / "latest_checkpoint.pt"
    existing_entries = list(seed_dir.iterdir())
    if existing_entries and not latest_path.is_file():
        raise RuntimeError(
            f"Seed {seed} has existing files but no resumable latest checkpoint; refusing to restart or overwrite: {seed_dir}"
        )
    is_resume = latest_path.is_file()
    config = make_experiment_config(base_config, seed)
    config["software"] = {"python": sys.version, "torch": torch.__version__,
                          "torch_cuda": torch.version.cuda, "numpy": np.__version__}
    config["hardware"] = {"gpu": torch.cuda.get_device_name(0),
                          "gpu_total_memory_bytes": torch.cuda.get_device_properties(0).total_memory}
    config_path = seed_dir / "configuration.json"
    if is_resume and config_path.is_file():
        prior_config = json.loads(config_path.read_text(encoding="utf-8"))
        immutable_sections = ("seed", "data", "split", "model", "training")
        mismatches = [key for key in immutable_sections if prior_config.get(key) != config.get(key)]
        if mismatches:
            raise RuntimeError(f"Refusing to resume seed {seed}; approved configuration differs in {mismatches}")
    elif is_resume:
        raise RuntimeError(f"Resumable checkpoint exists without its original configuration: {config_path}")
    else:
        write_json(config_path, config)
    write_json(seed_dir / "class_weight_provenance.json", {
        "formula": config["training"]["class_weight_formula"],
        "counts_from_training_labels_only": base_meta["train_sequence_label_distribution"],
        "weights_order_up_stationary_down": weights.detach().cpu().tolist(),
        "training_labels_only": True,
    })
    model_cfg = TeacherAConfig(cnn_channels=(32, 64), cnn_kernel_size=3, pooled_lob_levels=5,
                               lstm_hidden_size=128, lstm_layers=2, dropout=0.3,
                               num_classes=3, input_features=40)
    set_seed(seed)
    model = TeacherA(model_cfg).to("cuda")
    if count_parameters(model) != 369699:
        raise RuntimeError(f"Unexpected parameter count {count_parameters(model)}")
    criterion = nn.CrossEntropyLoss(weight=weights)
    val_criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0003, weight_decay=0.0005)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=2, threshold=1e-4,
        threshold_mode="rel", min_lr=1e-6,
    )
    history: list[dict[str, Any]] = []
    best_f1, best_loss, best_epoch = -1.0, float("inf"), 0
    stale = 0
    start_epoch = 1
    prior_training_seconds = 0.0
    if is_resume:
        resume = torch.load(latest_path, map_location="cuda", weights_only=False)
        if int(resume.get("seed", -1)) != seed or int(resume.get("config", {}).get("seed", -1)) != seed:
            raise RuntimeError(f"Latest checkpoint seed/config mismatch in {latest_path}")
        if resume.get("config", {}).get("data", {}).get("sha256") != base_config["dataset_sha256"]:
            raise RuntimeError(f"Latest checkpoint dataset hash mismatch in {latest_path}")
        if not (seed_dir / "best_checkpoint.pt").is_file() or "rng_state" not in resume:
            raise RuntimeError(f"Latest checkpoint lacks the best model or RNG state required for exact resume: {latest_path}")
        model.load_state_dict(resume["model_state_dict"], strict=True)
        optimizer.load_state_dict(resume["optimizer_state_dict"])
        scheduler.load_state_dict(resume["scheduler_state_dict"])
        history = resume["history"]
        best_epoch = int(resume["best_epoch"])
        best_f1 = float(resume["best_validation_macro_f1"])
        stale = int(resume["stale_epochs"])
        prior_training_seconds = float(resume.get("elapsed_training_seconds", 0.0))
        best_payload = torch.load(seed_dir / "best_checkpoint.pt", map_location="cpu", weights_only=False)
        best_loss = float(best_payload["validation_loss"])
        restore_rng_state(resume["rng_state"])
        start_epoch = int(resume["epoch"]) + 1
        if stale >= 5:
            start_epoch = 31
            print(f"seed={seed} checkpoint already reached early stopping at epoch {resume['epoch']}; finalizing saved state", flush=True)
        print(f"seed={seed} resuming from epoch {start_epoch}; latest completed epoch={resume['epoch']}", flush=True)
    start_time = time.perf_counter()
    write_json(seed_dir / "run_status.json", {"status": "running", "seed": seed,
                                               "current_epoch": start_epoch - 1,
                                               "resumed": is_resume, "cf2_test_data_accessed": False})
    resource_file = seed_dir / "resource_samples.csv"
    if is_resume and resource_file.is_file():
        with resource_file.open(newline="", encoding="utf-8") as stream:
            resource_rows = list(csv.DictReader(stream))
    else:
        resource_rows = []
    device = torch.device("cuda")
    for epoch in range(start_epoch, 31):
        resource_guard(resource_snapshot())
        epoch_start = time.perf_counter()
        model.train()
        sum_loss = 0.0
        n_seen = 0
        train_y, train_pred = [], []
        torch.cuda.reset_peak_memory_stats()
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = criterion(logits, y)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite training loss at seed {seed}, epoch {epoch}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP_NORM)
            optimizer.step()
            n = int(y.shape[0])
            sum_loss += float(loss.detach().item()) * n
            n_seen += n
            train_y.append(y.detach().cpu().numpy())
            train_pred.append(logits.detach().argmax(dim=1).cpu().numpy())
            # Release the last batch and its autograd references immediately.
            del loss, logits, x, y
        if n_seen == 0:
            raise RuntimeError("Training loader is empty")
        train_labels = np.concatenate(train_y)
        train_predictions = np.concatenate(train_pred)
        train_metrics = classification_metrics(train_labels, train_predictions)
        del train_y, train_pred, train_labels, train_predictions
        val_loss, val_metrics = validation_pass(model, val_loader, val_criterion, device)
        lr_used = float(optimizer.param_groups[0]["lr"])
        scheduler.step(val_loss)
        snapshot = resource_snapshot()
        row = {
            "epoch": epoch, "train_weighted_loss": sum_loss / n_seen,
            "train_macro_f1": train_metrics["macro_f1"], "train_accuracy": train_metrics["accuracy"],
            "validation_unweighted_loss": val_loss, "validation_macro_f1": val_metrics["macro_f1"],
            "validation_accuracy": val_metrics["accuracy"], "learning_rate": lr_used,
            "epoch_seconds": time.perf_counter() - epoch_start,
            "gpu_peak_allocated_bytes": int(torch.cuda.max_memory_allocated()),
            "ram_available_bytes": snapshot.get("ram_available_bytes"),
            "commit_available_bytes": snapshot.get("commit_available_bytes"),
            "gpu_free_bytes": snapshot.get("gpu_free_bytes"),
            "gpu_utilization_pct": snapshot.get("gpu_utilization_pct"),
        }
        gc.collect()
        history.append(row)
        write_history_csv(history, seed_dir / "training_history.csv")
        resource_rows.append({"timestamp_utc": datetime.now(timezone.utc).isoformat(), **snapshot,
                              "seed": seed, "epoch": epoch})
        with resource_file.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(resource_rows[0]))
            writer.writeheader(); writer.writerows(resource_rows)
        is_better = val_metrics["macro_f1"] > best_f1 + 1e-12
        if is_better:
            best_f1 = float(val_metrics["macro_f1"])
            best_loss = float(val_loss)
            best_epoch = epoch
            stale = 0
            atomic_torch_save({"model_state_dict": model.state_dict(), "epoch": epoch,
                               "best_validation_macro_f1": best_f1,
                               "validation_loss": best_loss, "seed": seed, "config": config,
                               "class_weights": weights.detach().cpu(),
                               "data_sha256": base_config["dataset_sha256"]},
                              seed_dir / "best_checkpoint.pt")
        else:
            stale += 1
        atomic_torch_save({"model_state_dict": model.state_dict(),
                           "optimizer_state_dict": optimizer.state_dict(),
                           "scheduler_state_dict": scheduler.state_dict(),
                           "epoch": epoch, "best_epoch": best_epoch,
                           "best_validation_macro_f1": best_f1, "best_validation_loss": best_loss,
                           "elapsed_training_seconds": prior_training_seconds + time.perf_counter() - start_time,
                           "stale_epochs": stale,
                           "history": history, "seed": seed, "config": config,
                           "rng_state": capture_rng_state()},
                          seed_dir / "latest_checkpoint.pt")
        write_json(seed_dir / "run_status.json", {"status": "running", "seed": seed,
                                                   "current_epoch": epoch, "best_epoch": best_epoch,
                                                   "best_validation_macro_f1": best_f1,
                                                   "cf2_test_data_accessed": False})
        resource_guard(snapshot)
        print(f"seed={seed} epoch={epoch}/30 train_loss={row['train_weighted_loss']:.6f} "
              f"train_f1={row['train_macro_f1']:.6f} val_loss={val_loss:.6f} "
              f"val_f1={row['validation_macro_f1']:.6f} lr={lr_used:.7g} "
              f"epoch_sec={row['epoch_seconds']:.1f}", flush=True)
        if stale >= 5:
            print(f"seed={seed} early stopping at epoch {epoch}; best epoch={best_epoch}", flush=True)
            break
    total_seconds = prior_training_seconds + time.perf_counter() - start_time
    if not history:
        raise RuntimeError(f"Seed {seed} has no completed epoch to finalize")
    atomic_torch_save({"model_state_dict": model.state_dict(),
                       "optimizer_state_dict": optimizer.state_dict(),
                       "scheduler_state_dict": scheduler.state_dict(),
                       "epoch": history[-1]["epoch"], "seed": seed, "config": config,
                       "rng_state": capture_rng_state()},
                      seed_dir / "final_checkpoint.pt")
    result = save_seed_outputs(seed_dir, model, best_epoch, best_f1, best_loss,
                               val_loader, prepared.validation.endpoints, weights,
                               config, history, train_loader, total_seconds, device)
    write_json(seed_dir / "run_status.json", {"status": "completed", "seed": seed,
                                               "completed_epochs": len(history),
                                               "best_epoch": best_epoch,
                                               "best_validation_macro_f1": best_f1,
                                               "total_training_seconds": total_seconds,
                                               "cf2_test_data_accessed": False})
    return result


def plot_seed_history(seed_dir: Path) -> None:
    with (seed_dir / "training_history.csv").open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    epochs = [int(r["epoch"]) for r in rows]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(epochs, [float(r["train_weighted_loss"]) for r in rows], label="Train weighted loss")
    axes[0].plot(epochs, [float(r["validation_unweighted_loss"]) for r in rows], label="Validation unweighted loss")
    axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Loss"); axes[0].legend(); axes[0].grid(alpha=.25)
    axes[1].plot(epochs, [float(r["train_macro_f1"]) for r in rows], label="Train macro-F1")
    axes[1].plot(epochs, [float(r["validation_macro_f1"]) for r in rows], label="Validation macro-F1")
    axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("Macro-F1"); axes[1].legend(); axes[1].grid(alpha=.25)
    fig.tight_layout(); fig.savefig(seed_dir / "training_curves.png", dpi=160); plt.close(fig)


def historical_comparisons() -> list[dict[str, Any]]:
    return [
        {"name": "Local Teacher A aggressive-weighted", "status": "checkpoint_available",
         "comparability": "same audited partition; local RTX 4060 and cuDNN-disabled runtime; dropout 0.2, lr 0.001, wd 0.0001",
         "seed": 42, "best_epoch": 4, "macro_f1": 0.42290986360212274,
         "accuracy": 0.5586142695657956, "validation_loss": 0.9712458639768251,
         "class_recalls": {"Up": 0.16594427244582044, "Stationary": 0.7836702248466955,
                           "Down": 0.321012321012321},
         "predicted_class_distribution": {"Up": 1168, "Stationary": 10995, "Down": 2876},
         "source": str(BASE_RUN.relative_to(PROJECT_ROOT))},
        {"name": "Recovered Kaggle Teacher A aggressive-weighted", "status": "reproduction_checkpoint_available_locally",
         "comparability": "same audited partition/config family; separate Tesla T4/Python 3.13/PyTorch 2.11 run; not pooled with local runs",
         "seed": 42, "best_epoch": 2, "macro_f1": 0.49572681945911756,
         "accuracy": 0.5697852250814549, "validation_loss": 0.963447274037899,
         "class_recalls": {"Up": 0.29287925696594425, "Stationary": 0.6875993640699523,
                           "Down": 0.5221445221445221},
         "predicted_class_distribution": {"Up": 1661, "Stationary": 8722, "Down": 4656},
         "source": "experiments/results/teacher_a_aggressive_weighted_reproduction_20261204/recovered_outputs/..."},
        {"name": "Historical unweighted Teacher A", "status": "metrics_only_checkpoint_and_detailed_validation_artifacts_unavailable",
         "comparability": "historical reference only; recovered notebook output, not a recovered local checkpoint",
         "seed": 42, "best_epoch": 12, "macro_f1": 0.39347342250565326,
         "accuracy": None, "validation_loss": None, "class_recalls": None,
         "predicted_class_distribution": None,
         "source": "recovered notebook cell output in experiments/results/teacher_a_aggressive_probability_diagnostics/recovered_notebook_sources/..."},
    ]


def write_final_summary(parent_dir: Path, results: list[dict[str, Any]]) -> None:
    vals = np.asarray([r["best_validation_macro_f1"] for r in results], dtype=np.float64)
    summary = {
        "seed_count": len(results), "seeds": [r["seed"] for r in results],
        "macro_f1_mean": float(vals.mean()), "macro_f1_sample_std": float(vals.std(ddof=1)),
        "macro_f1_population_std": float(vals.std(ddof=0)),
        "accuracy_mean": float(np.mean([r["validation_accuracy"] for r in results])),
        "accuracy_sample_std": float(np.std([r["validation_accuracy"] for r in results], ddof=1)),
        "validation_loss_mean": float(np.mean([r["validation_loss_at_selected_checkpoint"] for r in results])),
        "validation_loss_sample_std": float(np.std([r["validation_loss_at_selected_checkpoint"] for r in results], ddof=1)),
        "seed_results": results, "historical_comparisons": historical_comparisons(),
        "cf2_test_data_accessed": False,
        "interpretation": "three independent seed results are summarized; one high seed is not presented as representative",
    }
    write_json(parent_dir / "seed_comparison.json", summary)
    fields = ["experiment", "seed", "status", "best_epoch", "epochs_completed",
              "validation_macro_f1", "validation_accuracy", "validation_loss",
              "Up_recall", "Stationary_recall", "Down_recall",
              "Up_predicted_count", "Stationary_predicted_count", "Down_predicted_count",
              "train_macro_f1_at_best_epoch", "train_validation_macro_f1_gap_at_best_epoch",
              "total_training_seconds"]
    with (parent_dir / "metrics_summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields); writer.writeheader()
        for r in results:
            d = {"experiment": "new_mild_weighted_dropout_0.3", "seed": r["seed"],
                 "status": r["status"], "best_epoch": r["best_epoch"],
                 "epochs_completed": r["epochs_completed"],
                 "validation_macro_f1": r["best_validation_macro_f1"],
                 "validation_accuracy": r["validation_accuracy"],
                 "validation_loss": r["validation_loss_at_selected_checkpoint"],
                 "train_macro_f1_at_best_epoch": r["train_macro_f1_at_best_epoch"],
                 "train_validation_macro_f1_gap_at_best_epoch": r["train_validation_macro_f1_gap_at_best_epoch"],
                 "total_training_seconds": r["total_training_seconds"]}
            for c in CLASS_NAMES_LOCAL:
                d[f"{c}_recall"] = r["class_recalls"][c]
                d[f"{c}_predicted_count"] = r["predicted_class_distribution"][c]
            writer.writerow(d)
        hist = historical_comparisons()
        for r in hist:
            d = {"experiment": r["name"], "seed": r.get("seed"), "status": r["status"],
                 "best_epoch": r.get("best_epoch"), "validation_macro_f1": r.get("macro_f1"),
                 "validation_accuracy": r.get("accuracy"), "validation_loss": r.get("validation_loss")}
            if r.get("class_recalls"):
                for c in CLASS_NAMES_LOCAL: d[f"{c}_recall"] = r["class_recalls"][c]
            if r.get("predicted_class_distribution"):
                for c in CLASS_NAMES_LOCAL: d[f"{c}_predicted_count"] = r["predicted_class_distribution"][c]
            writer.writerow(d)
    best = max(results, key=lambda x: (x["best_validation_macro_f1"], -x["validation_loss_at_selected_checkpoint"]))
    stationary_shares = [r["predicted_class_distribution"]["Stationary"] / 15039 for r in results]
    consistent = all(r["best_validation_macro_f1"] > 0.42290986360212274 for r in results)
    report = [
        "# Final exploratory Teacher A optimization report", "",
        f"Generated UTC: {datetime.now(timezone.utc).isoformat()}", "",
        "## Scope and controls", "",
        "This is an exploratory CF2 training/validation result, not a verified stock/day-aware benchmark. Target row 145 has no verified named horizon. Candidate segment starts remain inferred and are not stock/day boundaries. CF2 test files were not opened.",
        "The existing Teacher A implementation was imported unchanged. All three seeds used the same audited 61,780/15,039 split, sequence length 100, batch size 256, AdamW (lr 0.0003, weight decay 0.0005), dropout 0.3, ReduceLROnPlateau on unweighted validation loss, gradient clipping at norm 1.0, early stopping on validation macro-F1 (patience 5), and a 30-epoch maximum.",
        "Mild class weights use square-root inverse frequency from training labels only, normalized to mean one. The validation loss is unweighted. Full configurations, split endpoints, histories, outputs, and checkpoints are saved in this timestamped directory and its seed subdirectories.", "",
        "## Three-seed results", "",
        f"Validation macro-F1: mean {vals.mean():.4f}, sample SD {vals.std(ddof=1):.4f}; range {vals.min():.4f}–{vals.max():.4f}.",
        f"Accuracy: mean {summary['accuracy_mean']:.4f}, sample SD {summary['accuracy_sample_std']:.4f}.",
        f"Unweighted validation loss: mean {summary['validation_loss_mean']:.4f}, sample SD {summary['validation_loss_sample_std']:.4f}.",
        f"All three seeds exceeded the local aggressive-weighted reference macro-F1 0.4229: {consistent}.",
        f"Stationary prediction share across seeds: {min(stationary_shares):.1%}–{max(stationary_shares):.1%} (historical local aggressive-weighted share 73.1%).", "",
        "| Seed | Best epoch | Val macro-F1 | Accuracy | Val loss | Up recall | Stationary recall | Down recall | Predicted U/S/D | Train–val macro-F1 gap |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|",
    ]
    for r in results:
        rc=r["class_recalls"]; pd=r["predicted_class_distribution"]
        report.append(f"| {r['seed']} | {r['best_epoch']} | {r['best_validation_macro_f1']:.4f} | {r['validation_accuracy']:.4f} | {r['validation_loss_at_selected_checkpoint']:.4f} | {rc['Up']:.4f} | {rc['Stationary']:.4f} | {rc['Down']:.4f} | {pd['Up']}/{pd['Stationary']}/{pd['Down']} | {r['train_validation_macro_f1_gap_at_best_epoch']:.4f} |")
    report += ["", "## Historical comparisons", "",
        "The local aggressive-weighted run is the closest direct historical comparison: it uses the exact same validation endpoints and local RTX 4060/cuDNN-disabled runtime, but differs in dropout (0.2), learning rate (0.001), weight decay (0.0001), and aggressive inverse-frequency weights. Kaggle aggressive-weighted results are reported separately because they ran on a Tesla T4 and a different Python/PyTorch stack. The unweighted result (macro-F1 0.3935, best epoch 12) is a historical notebook metric only; its checkpoint, probabilities, and detailed validation artifacts are unavailable and were not reconstructed.",
        "A higher score from one seed alone is not evidence of a consistent improvement. Interpret changes alongside seed spread, class-wise recall, stationary prediction share, and train/validation gaps. The three new seeds share one exploratory validation partition; this is not independent-day validation.", "",
        "## Overfitting and class behavior", "",
        "See each seed's `training_history.csv` and `training_curves.png` for weighted training loss, unweighted validation loss, macro-F1, learning-rate reductions, and epoch timing. Compare class recalls, confusion matrices, and predicted distributions in `seed_metrics.json`, `classification_report.json`, and `predicted_class_distribution.json`.", "",
        f"## Checkpoint recommendation", "",
        f"Best observed seed checkpoint by validation macro-F1 (validation loss secondary): seed {best['seed']}, epoch {best['best_epoch']}, macro-F1 {best['best_validation_macro_f1']:.4f}. Recommendation is conditional on review of the three-seed stability and per-class behavior; do not interpret a single seed as representative. No student training was started.", "",
        "## Reproducibility artifacts", "",
        "`partition_and_weight_audit.json`, `frozen_split_indices.npz`, `smoke_test.json`, `seed_comparison.json`, `metrics_summary.csv`, and one timestamped subdirectory per seed contain provenance and outputs. Each seed folder has best/final/latest checkpoints, its own configuration, training history, validation logits/probabilities/predictions, confusion matrix, classification report, class distribution, curves, and resource samples.", "",
    ]
    (parent_dir / "final_report.md").write_text("\n".join(report), encoding="utf-8")


def main() -> None:
    base_config, base_meta = read_base_config()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; CPU fallback is prohibited")
    if not _REMOTE_GPU_ENV and "RTX 4060" not in torch.cuda.get_device_name(0):
        raise RuntimeError(f"Unexpected GPU: {torch.cuda.get_device_name(0)}")
    experiment_override = os.environ.get("FI2010_EXPERIMENT_DIR")
    if experiment_override:
        parent_dir = Path(experiment_override)
        parent_dir.mkdir(parents=True, exist_ok=True)
        existing_status = parent_dir / "experiment_status.json"
        if existing_status.is_file():
            prior = json.loads(existing_status.read_text(encoding="utf-8"))
            if prior.get("status") == "completed" and set(prior.get("seeds_completed", [])) == set(SEEDS):
                print(f"All requested seeds already completed; no seeds restarted: {parent_dir}", flush=True)
                return
    else:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
        parent_dir = RESULTS_ROOT / f"final_teacher_a_optimization_{stamp}"
        parent_dir.mkdir(parents=True, exist_ok=False)
    log_stream = (parent_dir / "execution.log").open("a", encoding="utf-8", buffering=1)
    old_stdout, old_stderr = sys.stdout, sys.stderr
    sys.stdout = TeeStream(old_stdout, log_stream)
    sys.stderr = TeeStream(old_stderr, log_stream)
    base_experiment_config = make_experiment_config(base_config, SEEDS[0])
    write_json(parent_dir / "configuration_template.json", base_experiment_config)
    write_json(parent_dir / "seed_42_recovery_decision.json", {
        "previous_run": "experiments/results/final_teacher_a_optimization_20261214T053903.540578Z",
        "previous_seed_42_checkpoint": "seed_42_20261214T053918.284179Z/latest_checkpoint.pt",
        "previous_checkpoint_epoch": 5,
        "previous_checkpoint_contains_model_optimizer_scheduler_epoch_early_stopping_and_history": True,
        "previous_checkpoint_contains_python_numpy_torch_cpu_and_cuda_rng_states": False,
        "exact_continuation_possible": False,
        "action": "start seed 42 afresh at epoch 1 with the original seed and unchanged scientific configuration",
        "historical_best_checkpoint": "seed_42_20261214T053918.284179Z/best_checkpoint.pt (epoch 4; preserved in previous run)",
    })
    write_json(parent_dir / "experiment_status.json", {"status": "audit_in_progress", "created_utc": datetime.now(timezone.utc).isoformat(), "cf2_test_data_accessed": False})
    try:
        prepared, weights, audit = audit_split_and_weights(parent_dir, base_config, base_meta)
        write_json(parent_dir / "partition_and_weight_audit.json", audit)
        train_loader, val_loader = build_loaders(prepared, 256)
        smoke_path = parent_dir / "smoke_test.json"
        if smoke_path.is_file():
            smoke_result = json.loads(smoke_path.read_text(encoding="utf-8"))
            if smoke_result.get("status") != "passed":
                raise RuntimeError("Existing smoke-test record is not passed; refusing to continue")
            print("Reusing the saved passing smoke-test result.", flush=True)
        else:
            smoke_result = smoke_test(parent_dir, train_loader, val_loader, weights)
        write_json(parent_dir / "experiment_status.json", {"status": "smoke_test_passed", "smoke_test": smoke_result, "seeds_completed": [], "cf2_test_data_accessed": False})
        results = []
        for seed in SEEDS:
            result = train_seed(parent_dir, seed, prepared, weights, base_config, base_meta,
                                train_loader, val_loader)
            results.append(result)
            seed_dir = parent_dir / f"seed_{seed}"
            if not (seed_dir / "training_curves.png").is_file():
                plot_seed_history(seed_dir)
            write_json(parent_dir / "experiment_status.json", {"status": "training", "seeds_completed": [r["seed"] for r in results], "current_seed": seed, "cf2_test_data_accessed": False})
        write_final_summary(parent_dir, results)
        write_json(parent_dir / "experiment_status.json", {"status": "completed", "seeds_completed": [r["seed"] for r in results], "completed_utc": datetime.now(timezone.utc).isoformat(), "cf2_test_data_accessed": False})
        print(f"EXPERIMENT_DIR={parent_dir}", flush=True)
    except BaseException as exc:
        write_json(parent_dir / "experiment_status.json", {"status": "failed_or_stopped", "error_type": type(exc).__name__, "error": str(exc), "updated_utc": datetime.now(timezone.utc).isoformat(), "cf2_test_data_accessed": False})
        traceback.print_exc()
        raise
    finally:
        sys.stdout, sys.stderr = old_stdout, old_stderr
        log_stream.close()


if __name__ == "__main__":
    main()
