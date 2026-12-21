"""Load and validate one official FI-2010 split file."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from loader import N_FEATURES, N_TARGETS, load_fi2010


def load_dataset_file(path: str | Path, split_name: str) -> tuple[np.ndarray, np.ndarray]:
    """Load a single file as observations x features and observations x targets."""
    X, y = load_fi2010(path)
    if X.ndim != 2 or X.shape[1] != N_FEATURES:
        raise ValueError(f"{split_name} features must have shape (observations, {N_FEATURES})")
    if y.ndim != 2 or y.shape != (X.shape[0], N_TARGETS):
        raise ValueError(f"{split_name} labels must have shape (observations, {N_TARGETS})")
    if not np.isfinite(X).all():
        raise ValueError(f"{split_name} features contain non-finite values")
    if not np.isin(y, (0, 1, 2)).all():
        raise ValueError(f"{split_name} labels must be encoded classes 0, 1, or 2")
    return X, y
