"""Validation-only metrics for exploratory Teacher A."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support
from torch.utils.data import DataLoader

CLASS_NAMES = ("Up", "Stationary", "Down")


@torch.inference_mode()
def collect_predictions(
    model: torch.nn.Module,
    data_loader: DataLoader,
    device: torch.device | str,
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    labels: list[np.ndarray] = []
    predictions: list[np.ndarray] = []
    for x, y in data_loader:
        logits = model(x.to(device))
        predictions.append(torch.argmax(logits, dim=1).cpu().numpy())
        labels.append(y.cpu().numpy())
    if not labels:
        raise ValueError("Cannot evaluate an empty data loader")
    return np.concatenate(labels), np.concatenate(predictions)


def classification_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    labels = np.asarray(y_true, dtype=np.int64)
    predictions = np.asarray(y_pred, dtype=np.int64)
    if labels.shape != predictions.shape or labels.ndim != 1 or labels.size == 0:
        raise ValueError("y_true and y_pred must be non-empty one-dimensional arrays of equal length")
    p, r, f, support = precision_recall_fscore_support(
        labels, predictions, labels=[0, 1, 2], zero_division=0
    )
    return {
        "accuracy": float(accuracy_score(labels, predictions)),
        "macro_f1": float(f1_score(labels, predictions, labels=[0, 1, 2], average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(labels, predictions, labels=[0, 1, 2], average="weighted", zero_division=0)),
        "per_class": {
            CLASS_NAMES[i]: {
                "precision": float(p[i]),
                "recall": float(r[i]),
                "f1": float(f[i]),
                "support": int(support[i]),
            }
            for i in range(3)
        },
        "confusion_matrix": confusion_matrix(labels, predictions, labels=[0, 1, 2]).tolist(),
        "class_order": list(CLASS_NAMES),
        "n_observations": int(labels.size),
    }


def evaluate_model(
    model: torch.nn.Module,
    data_loader: DataLoader,
    device: torch.device | str,
) -> dict[str, Any]:
    y_true, y_pred = collect_predictions(model, data_loader, device)
    return classification_metrics(y_true, y_pred)
