"""Class-distribution and checkpoint metadata helpers."""

from __future__ import annotations

from typing import Any

import numpy as np

from baseline_pipeline.evaluation import CLASS_NAMES


def class_distribution_rows(y: np.ndarray, split_name: str, target_rows: list[int]) -> list[dict[str, Any]]:
    y = np.asarray(y)
    if y.ndim != 2 or y.shape[1] != 5 or not np.isin(y, (0, 1, 2)).all():
        raise ValueError("y must have shape (observations, 5) and encoded classes 0, 1, or 2")
    rows = []
    for row_number in target_rows:
        target = row_number - 145
        if target not in range(5):
            raise ValueError("target_rows must contain source rows 145 through 149")
        counts = np.bincount(y[:, target].astype(np.int64), minlength=3)
        total = int(counts.sum())
        for class_id, count in enumerate(counts):
            rows.append({
                "partition": split_name,
                "target_row": row_number,
                "class_id": class_id,
                "class_name": CLASS_NAMES[class_id],
                "count": int(count),
                "fraction": float(count / total) if total else 0.0,
            })
    return rows


def checkpoint_metadata(
    *,
    model_name: str,
    target_row: int,
    selected_config: dict[str, Any],
    seed: int,
    refit_file_sha256: str,
    package_versions: dict[str, str | None],
) -> dict[str, Any]:
    return {
        "model": model_name,
        "target_row": target_row,
        "target_horizon": "unverified; source row identifier only",
        "selected_configuration": selected_config,
        "random_seed": seed,
        "refit_dataset": "CF_2 training file",
        "refit_file_sha256": refit_file_sha256,
        "package_versions": package_versions,
    }
