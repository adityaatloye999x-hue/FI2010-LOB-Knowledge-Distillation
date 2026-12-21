"""Reproducible, validation-selected training for exploratory Teacher A."""

from __future__ import annotations

import csv
import json
import os
import random
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from evaluation import classification_metrics, evaluate_model


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    if torch.backends.cudnn.is_available():
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def _atomic_torch_save(payload: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as tmp:
        tmp_path = Path(tmp.name)
    try:
        torch.save(payload, tmp_path)
        os.replace(tmp_path, path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()


def _atomic_json(payload: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, suffix=".tmp", delete=False) as tmp:
        json.dump(payload, tmp, indent=2, sort_keys=True)
        tmp.write("\n")
        tmp_path = Path(tmp.name)
    os.replace(tmp_path, path)


def save_model_checkpoint(
    model: nn.Module,
    path: str | Path,
    *,
    metadata: dict[str, Any] | None = None,
) -> None:
    _atomic_torch_save({"model_state_dict": model.state_dict(), "metadata": metadata or {}}, Path(path))


def load_model_checkpoint(
    model: nn.Module,
    path: str | Path,
    *,
    map_location: torch.device | str = "cpu",
) -> dict[str, Any]:
    payload = torch.load(Path(path), map_location=map_location, weights_only=False)
    model.load_state_dict(payload["model_state_dict"])
    return dict(payload.get("metadata", {}))


def _write_history(history: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "epoch",
        "train_loss",
        "train_macro_f1",
        "validation_loss",
        "validation_macro_f1",
        "validation_accuracy",
    ]
    with tempfile.NamedTemporaryFile("w", newline="", encoding="utf-8", dir=path.parent, suffix=".tmp", delete=False) as tmp:
        writer = csv.DictWriter(tmp, fieldnames=fields)
        writer.writeheader()
        writer.writerows({field: row[field] for field in fields} for row in history)
        tmp_path = Path(tmp.name)
    os.replace(tmp_path, path)


def _run_status(run_dir: Path, status: str, **details: Any) -> None:
    _atomic_json(
        {"status": status, "updated_utc": datetime.now(timezone.utc).isoformat(), **details},
        run_dir / "run_status.json",
    )


def _epoch_validation(model: nn.Module, loader: DataLoader, device: torch.device, criterion: nn.Module) -> tuple[float, dict[str, Any]]:
    model.eval()
    total_loss = 0.0
    total = 0
    labels: list[np.ndarray] = []
    predictions: list[np.ndarray] = []
    with torch.inference_mode():
        for x, y in loader:
            x = x.to(device)
            y = y.to(device)
            logits = model(x)
            loss = criterion(logits, y)
            total_loss += float(loss.item()) * y.shape[0]
            total += int(y.shape[0])
            labels.append(y.cpu().numpy())
            predictions.append(torch.argmax(logits, dim=1).cpu().numpy())
    if total == 0:
        raise ValueError("Validation loader is empty")
    metrics = classification_metrics(np.concatenate(labels), np.concatenate(predictions))
    return total_loss / total, metrics


def create_run_directory(output_root: str | Path) -> Path:
    root = Path(output_root)
    root.mkdir(parents=True, exist_ok=True)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    run_dir = root / run_id
    run_dir.mkdir(exist_ok=False)
    return run_dir


def train_teacher(
    model: nn.Module,
    train_loader: DataLoader,
    validation_loader: DataLoader,
    *,
    config: dict[str, Any],
    data_metadata: dict[str, Any],
    output_root: str | Path,
    resume_from: str | Path | None = None,
) -> tuple[Path, dict[str, Any]]:
    """Train on candidate-segment training windows; select by validation macro-F1.

    This function accepts no test loader or test labels. It saves a unique run
    directory, best and resumable checkpoints, history, and validation metrics.
    """
    training_cfg = config["training"]
    set_seed(int(training_cfg["seed"]))
    if training_cfg.get("device", "auto") == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(training_cfg["device"])
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")

    if resume_from is None:
        run_dir = create_run_directory(output_root)
        _atomic_json(config, run_dir / "configuration.json")
        _atomic_json(data_metadata, run_dir / "data_metadata.json")
        _atomic_json(
            {
                "training_sequence_labels": data_metadata["train_sequence_label_distribution"],
                "validation_sequence_labels": data_metadata["validation_sequence_label_distribution"],
            },
            run_dir / "class_distributions.json",
        )
        _run_status(run_dir, "running", current_epoch=0)
    else:
        resume_path = Path(resume_from)
        run_dir = resume_path.parent
        if not resume_path.is_file() or not run_dir.is_dir():
            raise FileNotFoundError(f"Resume checkpoint does not exist: {resume_path}")
        config_path = run_dir / "configuration.json"
        metadata_path = run_dir / "data_metadata.json"
        if not config_path.is_file() or not metadata_path.is_file():
            raise ValueError("Resume run has no saved configuration")
        saved_config = json.loads(config_path.read_text(encoding="utf-8"))
        saved_metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if saved_config != config:
            raise ValueError("Resume configuration differs from the saved run configuration")
        if saved_metadata.get("data_sha256") != data_metadata.get("data_sha256"):
            raise ValueError("Resume data hash differs from the saved run data hash")
        _run_status(run_dir, "running", resumed_from=str(resume_path))

    try:
        model.to(device)
        criterion = nn.CrossEntropyLoss()
        optimizer_name = str(training_cfg.get("optimizer", "AdamW")).lower()
        if optimizer_name not in {"adam", "adamw"}:
            raise ValueError("optimizer must be Adam or AdamW")
        optimizer_cls = torch.optim.AdamW if optimizer_name == "adamw" else torch.optim.Adam
        optimizer = optimizer_cls(
            model.parameters(),
            lr=float(training_cfg["learning_rate"]),
            weight_decay=float(training_cfg["weight_decay"]),
        )
        history: list[dict[str, Any]] = []
        start_epoch = 0
        best_macro_f1 = -1.0
        stale_epochs = 0
        if resume_from is not None:
            state = torch.load(Path(resume_from), map_location=device, weights_only=False)
            model.load_state_dict(state["model_state_dict"])
            if "optimizer_state_dict" in state:
                optimizer.load_state_dict(state["optimizer_state_dict"])
            history = list(state.get("history", []))
            start_epoch = int(state.get("epoch", 0))
            best_macro_f1 = float(state.get("best_macro_f1", -1.0))
            stale_epochs = int(state.get("stale_epochs", 0))
    except BaseException as exc:
        _run_status(run_dir, "failed", error_type=type(exc).__name__, error=str(exc))
        raise

    try:
        for epoch in range(start_epoch, int(training_cfg["epochs"])):
            model.train()
            running_loss = 0.0
            seen = 0
            train_labels: list[np.ndarray] = []
            train_predictions: list[np.ndarray] = []
            for x, y in train_loader:
                x = x.to(device)
                y = y.to(device)
                optimizer.zero_grad(set_to_none=True)
                logits = model(x)
                loss = criterion(logits, y)
                loss.backward()
                optimizer.step()
                running_loss += float(loss.item()) * y.shape[0]
                seen += int(y.shape[0])
                train_labels.append(y.detach().cpu().numpy())
                train_predictions.append(torch.argmax(logits.detach(), dim=1).cpu().numpy())
            if seen == 0:
                raise ValueError("Training loader is empty")
            val_loss, val_metrics = _epoch_validation(model, validation_loader, device, criterion)
            train_metrics = classification_metrics(
                np.concatenate(train_labels), np.concatenate(train_predictions)
            )
            row = {
                "epoch": epoch + 1,
                "train_loss": running_loss / seen,
                "train_macro_f1": train_metrics["macro_f1"],
                "validation_loss": val_loss,
                "validation_macro_f1": val_metrics["macro_f1"],
                "validation_accuracy": val_metrics["accuracy"],
            }
            history.append(row)
            _write_history(history, run_dir / "training_history.csv")
            improved = val_metrics["macro_f1"] > best_macro_f1
            if improved:
                best_macro_f1 = val_metrics["macro_f1"]
                stale_epochs = 0
                best_payload = {
                    "model_state_dict": model.state_dict(),
                    "epoch": epoch + 1,
                    "best_macro_f1": best_macro_f1,
                    "config": config,
                    "data_metadata": data_metadata,
                    "selection_metric": "validation_macro_f1",
                }
                _atomic_torch_save(best_payload, run_dir / "best_checkpoint.pt")
            else:
                stale_epochs += 1
            latest_payload = {
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "epoch": epoch + 1,
                "best_macro_f1": best_macro_f1,
                "stale_epochs": stale_epochs,
                "history": history,
                "config": config,
                "data_metadata": data_metadata,
            }
            _atomic_torch_save(latest_payload, run_dir / "latest_checkpoint.pt")
            _run_status(run_dir, "running", current_epoch=epoch + 1, best_validation_macro_f1=best_macro_f1)
            print(
                f"epoch={epoch + 1} train_loss={row['train_loss']:.6f} "
                f"train_macro_f1={row['train_macro_f1']:.6f} "
                f"val_loss={val_loss:.6f} val_macro_f1={val_metrics['macro_f1']:.6f}"
            )
            if stale_epochs >= int(training_cfg["early_stopping_patience"]):
                break

        best_path = run_dir / "best_checkpoint.pt"
        if not best_path.is_file():
            raise RuntimeError("No best validation checkpoint was written")
        load_model_checkpoint(model, best_path, map_location=device)
        final_metrics = evaluate_model(model, validation_loader, device)
        final_metrics.update(
            {
                "selection_metric": "validation_macro_f1",
                "best_checkpoint_epoch": int(torch.load(best_path, map_location="cpu", weights_only=False)["epoch"]),
                "model_parameter_count": sum(p.numel() for p in model.parameters() if p.requires_grad),
                "best_checkpoint_bytes": best_path.stat().st_size,
                "target_row_source_number": data_metadata["target_row_source_number"],
                "candidate_segment_status": data_metadata["candidate_segment_status"],
                "cf2_test_data_accessed": False,
            }
        )
        _atomic_json(final_metrics, run_dir / "validation_metrics.json")
        _run_status(
            run_dir,
            "completed",
            completed_utc=datetime.now(timezone.utc).isoformat(),
            best_checkpoint="best_checkpoint.pt",
            validation_metrics="validation_metrics.json",
        )
        return run_dir, final_metrics
    except BaseException as exc:
        _run_status(run_dir, "failed", error_type=type(exc).__name__, error=str(exc))
        raise
