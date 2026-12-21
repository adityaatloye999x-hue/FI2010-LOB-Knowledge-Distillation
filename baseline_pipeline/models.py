"""Estimator construction and reproducible parameter grids."""

from __future__ import annotations

from copy import deepcopy
from typing import Any


MODEL_NAMES = ("logistic_regression", "random_forest", "lightgbm")


def create_estimator(model_name: str, params: dict[str, Any], seed: int):
    """Build one multiclass estimator, raising a clear error if unavailable."""
    if model_name == "logistic_regression":
        try:
            from sklearn.linear_model import LogisticRegression
        except ImportError as exc:
            raise RuntimeError("scikit-learn is required for Logistic Regression") from exc
        return LogisticRegression(
            solver="lbfgs", max_iter=2000, random_state=seed, **deepcopy(params)
        )
    if model_name == "random_forest":
        try:
            from sklearn.ensemble import RandomForestClassifier
        except ImportError as exc:
            raise RuntimeError("scikit-learn is required for Random Forest") from exc
        return RandomForestClassifier(
            random_state=seed, n_jobs=1, class_weight=None, **deepcopy(params)
        )
    if model_name == "lightgbm":
        try:
            from lightgbm import LGBMClassifier
        except ImportError as exc:
            raise RuntimeError("LightGBM is required for the LightGBM baseline") from exc
        return LGBMClassifier(
            objective="multiclass",
            num_class=3,
            random_state=seed,
            n_jobs=1,
            deterministic=True,
            force_col_wise=True,
            verbosity=-1,
            **deepcopy(params),
        )
    raise ValueError(f"Unknown model name: {model_name}")
