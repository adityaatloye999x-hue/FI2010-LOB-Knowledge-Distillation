"""Validation-only model selection, final fitting, and majority baseline."""

from __future__ import annotations

import json
from typing import Any, Callable

import numpy as np

from baseline_pipeline.evaluation import calculate_metrics
from baseline_pipeline.models import create_estimator


def majority_class(y: np.ndarray) -> int:
    """Return the most frequent encoded class; ties select the lowest class ID."""
    y = np.asarray(y)
    if y.ndim != 1 or y.size == 0 or not np.isin(y, (0, 1, 2)).all():
        raise ValueError("y must be a non-empty vector of encoded labels 0, 1, or 2")
    return int(np.bincount(y.astype(np.int64), minlength=3).argmax())


def majority_predictions(y_fit: np.ndarray, n_predictions: int) -> tuple[int, np.ndarray]:
    if isinstance(n_predictions, bool) or not isinstance(n_predictions, int) or n_predictions < 0:
        raise ValueError("n_predictions must be a non-negative integer")
    label = majority_class(y_fit)
    return label, np.full(n_predictions, label, dtype=np.int64)


def tune_on_validation(
    model_name: str,
    candidates: list[dict[str, Any]],
    X_fit: np.ndarray,
    y_fit: np.ndarray,
    X_validation: np.ndarray,
    y_validation: np.ndarray,
    seed: int,
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    """Select parameters by validation macro-F1; no CF_2 test argument exists."""
    if not candidates:
        raise ValueError(f"No candidate configurations specified for {model_name}")
    best_params = None
    best_metrics = None
    best_score = float("-inf")
    trials = []
    for params in candidates:
        model = create_estimator(model_name, params, seed)
        model.fit(X_fit, y_fit)
        prediction = model.predict(X_validation)
        metrics = calculate_metrics(y_validation, prediction)
        trials.append({
            "model": model_name,
            "params": json.dumps(params, sort_keys=True),
            "validation_macro_f1": metrics["macro_f1"],
            "validation_accuracy": metrics["accuracy"],
        })
        if metrics["macro_f1"] > best_score:
            best_score, best_params, best_metrics = metrics["macro_f1"], params, metrics
    assert best_params is not None and best_metrics is not None
    return dict(best_params), trials, best_metrics


def select_configurations(
    X_fit: np.ndarray,
    y_fit: np.ndarray,
    X_validation: np.ndarray,
    y_validation: np.ndarray,
    target_rows: list[int],
    candidates_by_model: dict[str, list[dict[str, Any]]],
    seed: int,
    *,
    model_names: tuple[str, ...],
    tune_fn: Callable[..., tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]] | None = None,
) -> tuple[dict[tuple[str, int], dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Tune each target row independently using only the supplied fit/validation arrays."""
    if tune_fn is None:
        tune_fn = tune_on_validation
    selected: dict[tuple[str, int], dict[str, Any]] = {}
    trials_out: list[dict[str, Any]] = []
    validation_out: list[dict[str, Any]] = []
    for row_number in target_rows:
        target_index = row_number - 145
        if target_index not in range(5):
            raise ValueError("target_rows must contain source rows 145 through 149")
        for model_name in model_names:
            best_params, trials, best_metrics = tune_fn(
                model_name,
                candidates_by_model[model_name],
                X_fit,
                y_fit[:, target_index],
                X_validation,
                y_validation[:, target_index],
                seed,
            )
            selected[(model_name, row_number)] = dict(best_params)
            trials_out.extend({"target_row": row_number, **trial} for trial in trials)
            validation_out.append({
                "split": "validation",
                "model": model_name,
                "target_row": row_number,
                **_metric_fields(best_metrics),
            })
    return selected, trials_out, validation_out


def fit_final_estimator(
    model_name: str,
    params: dict[str, Any],
    X_train: np.ndarray,
    y_train: np.ndarray,
    seed: int,
):
    """Refit selected configuration on all official CF_2 training observations."""
    model = create_estimator(model_name, params, seed)
    model.fit(X_train, y_train)
    return model


def _metric_fields(metrics: dict[str, Any]) -> dict[str, Any]:
    fields = {
        "accuracy": metrics["accuracy"],
        "macro_precision": metrics["macro_precision"],
        "macro_recall": metrics["macro_recall"],
        "macro_f1": metrics["macro_f1"],
    }
    for class_name, values in metrics["per_class"].items():
        for name, value in values.items():
            fields[f"{class_name}_{name}"] = value
    return fields
