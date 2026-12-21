"""Load FI-2010 matrices and build chronological, boundary-aware sequences.

This module does not assign names to the five target rows. ``target_index`` is
the zero-based row position in the label matrix, not a verified horizon name.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import TypeAlias

import numpy as np

N_FEATURES = 144
N_TARGETS = 5
N_FILE_ROWS = N_FEATURES + N_TARGETS
DEFAULT_SEQUENCE_LENGTH = 100

ArrayPair: TypeAlias = tuple[np.ndarray, np.ndarray]


def load_fi2010(path: str | Path) -> ArrayPair:
    """Load one FI-2010 text matrix as ``X (N, 144)`` and ``y (N, 5)``.

    The input file is expected to contain 149 rows and one observation per
    column. Features are returned as float32; raw target codes 1/2/3 are
    converted to int64 codes 0/1/2. Existing ZScore values and all feature
    rows, including constant-zero rows, are preserved.
    """
    path = Path(path)
    try:
        data = np.loadtxt(path, dtype=np.float32, ndmin=2)
    except (OSError, ValueError) as exc:
        raise ValueError(f"Could not load numeric FI-2010 data from {path}: {exc}") from exc

    if data.ndim != 2 or data.shape[0] != N_FILE_ROWS:
        rows = data.shape[0] if data.ndim >= 1 else 0
        raise ValueError(f"Expected {N_FILE_ROWS} rows, got {rows}")
    if data.shape[1] == 0:
        raise ValueError("FI-2010 file contains no observations")
    if not np.isfinite(data).all():
        raise ValueError("FI-2010 file contains NaN or infinite values")

    X = data[:N_FEATURES, :].T.copy()
    y_raw = data[N_FEATURES:, :].T
    if not np.isin(y_raw, (1, 2, 3)).all():
        invalid = np.unique(y_raw[~np.isin(y_raw, (1, 2, 3))])
        raise ValueError(f"Labels must use raw codes 1, 2, or 3; found {invalid[:10]}")
    y = y_raw.astype(np.int64) - 1
    return X, y


def _validate_sequence_inputs(
    X: np.ndarray,
    y: np.ndarray,
    sequence_length: int,
    target_index: int,
    segment_starts: Sequence[int] | None,
) -> tuple[np.ndarray, np.ndarray, tuple[int, ...]]:
    X = np.asarray(X)
    y = np.asarray(y)

    if X.ndim != 2 or X.shape[1] != N_FEATURES:
        raise ValueError(f"X must have shape (observations, {N_FEATURES}); got {X.shape}")
    if y.ndim != 2 or y.shape[1] != N_TARGETS:
        raise ValueError(f"y must have shape (observations, {N_TARGETS}); got {y.shape}")
    if X.shape[0] != y.shape[0]:
        raise ValueError("X and y must contain the same number of observations")
    if X.shape[0] == 0:
        raise ValueError("X and y must contain at least one observation")
    if not np.issubdtype(X.dtype, np.number) or np.issubdtype(X.dtype, np.complexfloating):
        raise ValueError("X must contain real numeric features")
    if not np.isfinite(X).all():
        raise ValueError("X contains NaN or infinite values")
    if not np.isin(y, (0, 1, 2)).all():
        raise ValueError("y must contain encoded label values 0, 1, or 2")

    if isinstance(sequence_length, (bool, np.bool_)) or not isinstance(
        sequence_length, (int, np.integer)
    ):
        raise ValueError("sequence_length must be a positive integer")
    if sequence_length <= 0:
        raise ValueError("sequence_length must be a positive integer")
    if sequence_length > X.shape[0]:
        raise ValueError("sequence_length cannot exceed the observation count")

    if isinstance(target_index, (bool, np.bool_)) or not isinstance(
        target_index, (int, np.integer)
    ):
        raise ValueError("target_index must be an integer from 0 through 4")
    if not 0 <= target_index < N_TARGETS:
        raise ValueError("target_index must be an integer from 0 through 4")

    if segment_starts is None:
        raise ValueError(
            "segment_starts is required because continuity and stock/day boundaries "
            "have not been verified; pass (0,) only for a confirmed continuous segment"
        )
    try:
        starts = tuple(segment_starts)
    except TypeError as exc:
        raise ValueError("segment_starts must be a sequence of zero-based starts") from exc
    if not starts:
        raise ValueError("segment_starts must include the first observation at index 0")
    if any(isinstance(start, (bool, np.bool_)) or not isinstance(start, (int, np.integer)) for start in starts):
        raise ValueError("segment_starts values must be integers")
    starts = tuple(int(start) for start in starts)
    if starts[0] != 0:
        raise ValueError("segment_starts must begin with 0")
    if any(start < 0 or start >= X.shape[0] for start in starts):
        raise ValueError("segment_starts values must be within the observation range")
    if any(left >= right for left, right in zip(starts, starts[1:])):
        raise ValueError("segment_starts must be strictly increasing with no duplicates")

    return X, y, starts


def make_sequences(
    X: np.ndarray,
    y: np.ndarray,
    sequence_length: int = DEFAULT_SEQUENCE_LENGTH,
    target_index: int = 0,
    *,
    segment_starts: Sequence[int] | None = None,
) -> ArrayPair:
    """Create ordered windows, using the target at each window's final row.

    ``segment_starts`` lists the zero-based first observation of every
    confirmed continuous segment and must begin with 0. A window never spans
    two segments. It is required rather than defaulting to one segment because
    the stock/day boundaries in the supplied samples have not been verified.

    For a confirmed continuous 5,000-observation segment and length 100, the
    result has shapes ``(4901, 100, 144)`` and ``(4901,)``. The feature-window
    result for one segment is a read-only sliding-window view where possible.
    """
    X, y, starts = _validate_sequence_inputs(
        X, y, sequence_length, target_index, segment_starts
    )

    ends = (*starts[1:], X.shape[0])
    X_parts: list[np.ndarray] = []
    y_parts: list[np.ndarray] = []
    for start, end in zip(starts, ends):
        if end - start < sequence_length:
            continue
        windows = np.lib.stride_tricks.sliding_window_view(
            X[start:end], window_shape=sequence_length, axis=0
        ).transpose(0, 2, 1)
        X_parts.append(windows)
        # The first target is aligned to observation start + sequence_length - 1.
        y_parts.append(y[start + sequence_length - 1 : end, target_index])

    if not X_parts:
        return (
            np.empty((0, sequence_length, N_FEATURES), dtype=X.dtype),
            np.empty((0,), dtype=y.dtype),
        )
    if len(X_parts) == 1:
        return X_parts[0], y_parts[0]
    return np.concatenate(X_parts, axis=0), np.concatenate(y_parts, axis=0)


def make_split_sequences(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    sequence_length: int = DEFAULT_SEQUENCE_LENGTH,
    target_index: int = 0,
    *,
    train_segment_starts: Sequence[int] | None = None,
    test_segment_starts: Sequence[int] | None = None,
) -> tuple[ArrayPair, ArrayPair]:
    """Sequence train and test arrays independently; never join their rows."""
    train_sequences = make_sequences(
        X_train,
        y_train,
        sequence_length,
        target_index,
        segment_starts=train_segment_starts,
    )
    test_sequences = make_sequences(
        X_test,
        y_test,
        sequence_length,
        target_index,
        segment_starts=test_segment_starts,
    )
    return train_sequences, test_sequences


def main() -> None:
    """Retain the original sample-loader command-line behavior."""
    X_train, y_train = load_fi2010("FI2010_sample/train_CF2_sample.txt")
    X_test, y_test = load_fi2010("FI2010_sample/test_CF2_sample.txt")

    print("TRAIN")
    print("X:", X_train.shape)
    print("Y:", y_train.shape)
    print("\nTEST")
    print("X:", X_test.shape)
    print("Y:", y_test.shape)
    print("\nFirst observation features:")
    print(X_train[0, :10])
    print("\nFirst observation's five labels:")
    print(y_train[0])
    print("\nLoader validation completed.")


if __name__ == "__main__":
    main()
