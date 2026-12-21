"""Fixed-class multiclass metrics and CSV serialization."""

from __future__ import annotations

from typing import Any

import numpy as np

CLASS_IDS = (0, 1, 2)
CLASS_NAMES = {0: "up", 1: "stationary", 2: "down"}


def calculate_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    """Return accuracy, macro/per-class scores, and a fixed 3x3 confusion matrix."""
    try:
        from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
    except ImportError as exc:
        raise RuntimeError("scikit-learn is required to calculate baseline metrics") from exc

    p, r, f, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=CLASS_IDS, average=None, zero_division=0
    )
    macro_p, macro_r, macro_f, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=CLASS_IDS, average="macro", zero_division=0
    )
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(macro_p),
        "macro_recall": float(macro_r),
        "macro_f1": float(macro_f),
        "per_class": {
            CLASS_NAMES[class_id]: {
                "precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i])
            }
            for i, class_id in enumerate(CLASS_IDS)
        },
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=CLASS_IDS).tolist(),
    }
