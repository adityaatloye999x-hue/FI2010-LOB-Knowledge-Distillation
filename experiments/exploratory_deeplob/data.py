"""FI-2010 data preparation for the exploratory Teacher A experiment.

Candidate segment starts are explicitly inferred coordinates. This module
does not claim they identify stocks or trading days.
"""

from __future__ import annotations

import hashlib
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from torch.utils.data import Dataset

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from loader import load_fi2010  # noqa: E402

FEATURE_COUNT = 40
TARGET_ROW_MIN = 145
TARGET_ROW_MAX = 149
DEFAULT_CANDIDATE_STARTS = (0, 8533, 20973, 31860, 49291)
DEFAULT_CF2_TRAIN_SHA256 = "a00007ead37685a33349d3914ed3f652bc5ccc6706aa46677795643825445805"
CONSERVATIVE_LABEL_PURGE_STEPS = 10


def sha256_file(path: str | Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while chunk := stream.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def _validate_target_row(target_row: int) -> int:
    if isinstance(target_row, bool) or not isinstance(target_row, (int, np.integer)):
        raise ValueError("target_row must be a source row number from 145 through 149")
    if not TARGET_ROW_MIN <= int(target_row) <= TARGET_ROW_MAX:
        raise ValueError("target_row must be a source row number from 145 through 149")
    return int(target_row) - TARGET_ROW_MIN


def validate_segment_starts(starts: Sequence[int], n_observations: int) -> tuple[int, ...]:
    try:
        normalized = tuple(starts)
    except TypeError as exc:
        raise ValueError("candidate segment starts must be a sequence of integers") from exc
    if not normalized or normalized[0] != 0:
        raise ValueError("candidate segment starts must begin with zero")
    if any(isinstance(i, bool) or not isinstance(i, (int, np.integer)) for i in normalized):
        raise ValueError("candidate segment starts must contain integers")
    normalized = tuple(int(i) for i in normalized)
    if any(i < 0 or i >= n_observations for i in normalized):
        raise ValueError("candidate segment starts must lie within the observation range")
    if any(a >= b for a, b in zip(normalized, normalized[1:])):
        raise ValueError("candidate segment starts must be strictly increasing")
    return normalized


def class_distribution(labels: np.ndarray) -> dict[str, int]:
    values, counts = np.unique(np.asarray(labels, dtype=np.int64), return_counts=True)
    distribution = {str(i): 0 for i in range(3)}
    distribution.update({str(int(value)): int(count) for value, count in zip(values, counts)})
    return distribution


def deterministic_segment_subset_indices(
    dataset: "ObservationWindowDataset",
    segment_bounds: Sequence[tuple[int, int]],
    max_sequences: int,
) -> np.ndarray:
    """Choose evenly spaced windows proportionally from each segment.

    Returned dataset indices are unique and sorted, so they retain the original
    chronological ordering. Each window remains backed by its existing segment
    and partition; this function only selects indices, it creates no windows.
    """
    if isinstance(max_sequences, bool) or not isinstance(max_sequences, (int, np.integer)) or max_sequences < 1:
        raise ValueError("max_sequences must be a positive integer")
    if not segment_bounds:
        raise ValueError("segment_bounds cannot be empty")

    buckets = [
        np.flatnonzero((dataset.endpoints >= int(start)) & (dataset.endpoints < int(end)))
        for start, end in segment_bounds
    ]
    nonempty = [i for i, bucket in enumerate(buckets) if bucket.size]
    total = sum(int(bucket.size) for bucket in buckets)
    budget = min(int(max_sequences), total)
    if budget == total:
        return np.arange(total, dtype=np.int64)

    exact_quotas = [budget * int(bucket.size) / total for bucket in buckets]
    quotas = [int(np.floor(quota)) for quota in exact_quotas]
    remainder = budget - sum(quotas)
    priority = sorted(
        nonempty,
        key=lambda i: (-(exact_quotas[i] - quotas[i]), i),
    )
    for i in priority[:remainder]:
        quotas[i] += 1

    selected: list[np.ndarray] = []
    for bucket, quota in zip(buckets, quotas):
        if quota:
            positions = np.linspace(0, bucket.size - 1, num=quota, dtype=np.int64)
            selected.append(bucket[positions])
    indices = np.sort(np.concatenate(selected)) if selected else np.empty(0, dtype=np.int64)
    if indices.size != budget or np.unique(indices).size != indices.size:
        raise RuntimeError("deterministic subset selection produced an invalid index set")
    return indices


class ObservationWindowDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """Lazy chronological windows backed by a partition's raw observations."""

    def __init__(
        self,
        X: np.ndarray,
        y: np.ndarray,
        ranges: Sequence[tuple[int, int]],
        sequence_length: int,
        target_index: int,
        purge_steps: int,
    ) -> None:
        self.X = np.asarray(X, dtype=np.float32)
        self.y = np.asarray(y, dtype=np.int64)
        self.sequence_length = int(sequence_length)
        self.target_index = int(target_index)
        self.purge_steps = int(purge_steps)
        self.partition_ranges = tuple((int(start), int(end)) for start, end in ranges)
        endpoint_parts: list[np.ndarray] = []
        for start, end in self.partition_ranges:
            # Purge endpoints conservatively because the selected row's exact
            # FI-2010 horizon is unresolved. The input window still ends at end.
            valid_end = end - self.purge_steps
            first_endpoint = start + self.sequence_length - 1
            if valid_end > first_endpoint:
                endpoint_parts.append(np.arange(first_endpoint, valid_end, dtype=np.int64))
        self.endpoints = (
            np.concatenate(endpoint_parts) if endpoint_parts else np.empty((0,), dtype=np.int64)
        )
        self.window_starts = self.endpoints - self.sequence_length + 1

    def __len__(self) -> int:
        return int(self.endpoints.size)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        end = int(self.endpoints[index])
        start = end - self.sequence_length + 1
        window = torch.from_numpy(self.X[start : end + 1])
        label = torch.tensor(self.y[end, self.target_index], dtype=torch.long)
        return window, label


@dataclass(frozen=True)
class PreparedPartitions:
    train: ObservationWindowDataset
    validation: ObservationWindowDataset
    metadata: dict[str, Any]


def prepare_arrays(
    X_144: np.ndarray,
    y_5: np.ndarray,
    *,
    candidate_segment_starts: Sequence[int] = DEFAULT_CANDIDATE_STARTS,
    target_row: int = 145,
    sequence_length: int = 100,
    validation_fraction: float = 0.2,
    segment_status: str = "inferred_candidates_not_verified_stock_day_boundaries",
) -> PreparedPartitions:
    """Split raw observations within candidate segments, then make windows.

    Train and validation raw ranges are disjoint. Validation windows start
    within the validation raw range, so they do not reuse training inputs.
    """
    X_144 = np.asarray(X_144)
    y_5 = np.asarray(y_5)
    if X_144.ndim != 2 or X_144.shape[1] != 144:
        raise ValueError(f"X_144 must have shape (observations, 144); got {X_144.shape}")
    if y_5.shape != (X_144.shape[0], 5):
        raise ValueError(f"y_5 must have shape ({X_144.shape[0]}, 5); got {y_5.shape}")
    if not np.isfinite(X_144).all():
        raise ValueError("features contain NaN or infinite values")
    if not np.isin(y_5, (0, 1, 2)).all():
        raise ValueError("labels must use encoded classes 0, 1, or 2")
    if isinstance(sequence_length, bool) or not isinstance(sequence_length, (int, np.integer)) or sequence_length < 1:
        raise ValueError("sequence_length must be a positive integer")
    if not 0.0 < validation_fraction < 1.0:
        raise ValueError("validation_fraction must be between zero and one")
    target_index = _validate_target_row(target_row)
    starts = validate_segment_starts(candidate_segment_starts, X_144.shape[0])
    ends = (*starts[1:], X_144.shape[0])
    train_ranges: list[tuple[int, int]] = []
    validation_ranges: list[tuple[int, int]] = []
    segment_rows: list[dict[str, Any]] = []

    for segment_number, (start, end) in enumerate(zip(starts, ends), start=1):
        segment_length = end - start
        split = start + int(np.floor(segment_length * (1.0 - validation_fraction)))
        if split <= start or split >= end:
            raise ValueError(f"candidate segment {segment_number} cannot support the requested split")
        train_ranges.append((start, split))
        validation_ranges.append((split, end))
        segment_rows.append(
            {
                "candidate_segment": segment_number,
                "start_inclusive": start,
                "end_exclusive": end,
                "raw_observations": segment_length,
                "train_raw_start": start,
                "train_raw_end_exclusive": split,
                "validation_raw_start": split,
                "validation_raw_end_exclusive": end,
                "train_raw_observations": split - start,
                "validation_raw_observations": end - split,
                "train_purged_tail_observations": min(CONSERVATIVE_LABEL_PURGE_STEPS, split - start),
                "validation_purged_tail_observations": min(CONSERVATIVE_LABEL_PURGE_STEPS, end - split),
                "train_observations_after_endpoint_purge": max(
                    0, split - start - CONSERVATIVE_LABEL_PURGE_STEPS
                ),
                "validation_observations_after_endpoint_purge": max(
                    0, end - split - CONSERVATIVE_LABEL_PURGE_STEPS
                ),
            }
        )

    # First 40 channels are ten consecutive level groups ordered as
    # ask_price, ask_volume, bid_price, bid_volume (level 1 through 10).
    X_40 = np.ascontiguousarray(X_144[:, :FEATURE_COUNT], dtype=np.float32)
    y_5 = np.ascontiguousarray(y_5, dtype=np.int64)
    train = ObservationWindowDataset(
        X_40, y_5, train_ranges, sequence_length, target_index, CONSERVATIVE_LABEL_PURGE_STEPS
    )
    validation = ObservationWindowDataset(
        X_40, y_5, validation_ranges, sequence_length, target_index, CONSERVATIVE_LABEL_PURGE_STEPS
    )

    for row in segment_rows:
        s = row["candidate_segment"] - 1
        row["train_sequences"] = int(
            np.sum((train.endpoints >= train_ranges[s][0]) & (train.endpoints < train_ranges[s][1]))
        )
        row["validation_sequences"] = int(
            np.sum(
                (validation.endpoints >= validation_ranges[s][0])
                & (validation.endpoints < validation_ranges[s][1])
            )
        )
        row["exclusion_reason"] = (
            "none"
            if row["train_sequences"] > 0 and row["validation_sequences"] > 0
            else "partition shorter than sequence length plus 10-step conservative endpoint purge"
        )

    train_labels = y_5[train.endpoints, target_index] if len(train) else np.empty(0, dtype=np.int64)
    val_labels = y_5[validation.endpoints, target_index] if len(validation) else np.empty(0, dtype=np.int64)
    metadata: dict[str, Any] = {
        "input_observations": int(X_144.shape[0]),
        "input_features": 144,
        "model_features": 40,
        "model_feature_order": "per level: ask_price, ask_volume, bid_price, bid_volume; levels 1 through 10",
        "target_row_source_number": int(target_row),
        "target_index_zero_based": int(target_index),
        "target_horizon": None,
        "target_horizon_mapping_status": "unresolved; source row number only",
        "class_encoding": {"0": "Up", "1": "Stationary", "2": "Down"},
        "sequence_length": int(sequence_length),
        "validation_fraction_per_candidate_segment": float(validation_fraction),
        "label_horizon_mapping_status": "unresolved; conservative purge does not verify row-to-horizon mapping",
        "label_purge_policy": {
            "steps": CONSERVATIVE_LABEL_PURGE_STEPS,
            "scope": "all five source label rows use the same positional endpoint exclusion",
            "training_partition_tail": "purged so a future-dependent training label cannot extend into validation observations",
            "candidate_segment_tail": "purged so a future-dependent label cannot extend beyond its candidate segment",
            "assumption": "10 representation steps is a conservative maximum based on the documented set of horizons; exact row mapping remains unresolved",
            "row_to_horizon_mapping_verified": False,
        },
        "candidate_segment_starts_zero_based": list(starts),
        "candidate_segment_status": segment_status,
        "candidate_segment_warning": "inferred candidates; not verified stock/day boundaries or chronology",
        "all_candidate_segments_reported": segment_rows,
        "train_raw_observations": int(sum(end - start for start, end in train_ranges)),
        "validation_raw_observations": int(sum(end - start for start, end in validation_ranges)),
        "train_purged_endpoint_observations": int(
            sum(row["train_purged_tail_observations"] for row in segment_rows)
        ),
        "validation_purged_endpoint_observations": int(
            sum(row["validation_purged_tail_observations"] for row in segment_rows)
        ),
        "train_observations_after_endpoint_purge": int(
            sum(row["train_observations_after_endpoint_purge"] for row in segment_rows)
        ),
        "validation_observations_after_endpoint_purge": int(
            sum(row["validation_observations_after_endpoint_purge"] for row in segment_rows)
        ),
        "train_sequences": int(len(train)),
        "validation_sequences": int(len(validation)),
        "train_sequence_label_distribution": class_distribution(train_labels),
        "validation_sequence_label_distribution": class_distribution(val_labels),
        "train_validation_raw_observation_overlap": False,
        "train_windows_use_validation_observations": False,
        "validation_windows_reuse_training_observations": False,
    }
    return PreparedPartitions(train=train, validation=validation, metadata=metadata)


def load_and_prepare(
    path: str | Path,
    *,
    candidate_segment_starts: Sequence[int] = DEFAULT_CANDIDATE_STARTS,
    target_row: int = 145,
    sequence_length: int = 100,
    validation_fraction: float = 0.2,
    expected_sha256: str | None = DEFAULT_CF2_TRAIN_SHA256,
    expected_observations: int | None = 77909,
) -> PreparedPartitions:
    """Load only a caller-selected file; defaults reference CF_2 training."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"FI-2010 training file not found: {path}")
    source_hash = sha256_file(path)
    if expected_sha256 is not None and source_hash.lower() != expected_sha256.lower():
        raise ValueError(f"SHA-256 mismatch for {path}: expected {expected_sha256}, got {source_hash}")
    X_144, y_5 = load_fi2010(path)
    if expected_observations is not None and X_144.shape[0] != expected_observations:
        raise ValueError(
            f"Expected {expected_observations} CF_2 training observations, got {X_144.shape[0]}"
        )
    prepared = prepare_arrays(
        X_144,
        y_5,
        candidate_segment_starts=candidate_segment_starts,
        target_row=target_row,
        sequence_length=sequence_length,
        validation_fraction=validation_fraction,
    )
    prepared.metadata.update(
        {
            "data_path": str(path.resolve()),
            "data_sha256": source_hash,
            "data_bytes": path.stat().st_size,
            "file_rows": 149,
            "dataset_split_used": "CF_2 training only",
            "cf2_test_data_accessed": False,
        }
    )
    return prepared
