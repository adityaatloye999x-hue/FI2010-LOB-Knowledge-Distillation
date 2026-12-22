#!/usr/bin/env python3
"""Rebuild the saved batch-1 benchmark input from CF2 training data only."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
DEPLOY = ROOT / "experiments/deployment"
EXPECTED_SHA = "a00007ead37685a33349d3914ed3f652bc5ccc6706aa46677795643825445805"

from experiments.exploratory_deeplob.data import load_and_prepare  # noqa: E402


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def find_training_file() -> Path:
    candidates = [ROOT / "kaggle_upload/dataset/Train_Dst_NoAuction_ZScore_CF_2.txt",
                  ROOT / "data/raw/Train_Dst_NoAuction_ZScore_CF_2.txt"]
    matches = [p for p in candidates if p.is_file() and sha256(p) == EXPECTED_SHA]
    if len(matches) != 1:
        raise RuntimeError(f"Expected exactly one local CF2 training file with approved SHA, found {len(matches)}")
    return matches[0]


def main() -> None:
    teacher_config = json.loads((ROOT / "experiments/results/final_teacher_a_optimization_colab_20261215T050816Z/frozen_teacher_a_seed123_epoch8/configuration.json").read_text(encoding="utf-8"))
    split = teacher_config["split"]
    prepared = load_and_prepare(
        find_training_file(), candidate_segment_starts=split["candidate_segment_starts_zero_based"],
        target_row=145, sequence_length=100,
        validation_fraction=split["validation_fraction_per_candidate_segment"],
        expected_sha256=EXPECTED_SHA, expected_observations=77909,
    )
    split_path = ROOT / "experiments/results/final_teacher_a_optimization_colab_20261215T050816Z/frozen_split_indices.npz"
    if split_path.is_file():
        with np.load(split_path, allow_pickle=False) as frozen:
            if not np.array_equal(prepared.validation.endpoints, frozen["validation_endpoints"]):
                raise RuntimeError("Reconstructed validation endpoints do not match frozen split")
    elif len(prepared.validation) != int(split["validation_sequences"]):
        raise RuntimeError("Reconstructed validation sequence count differs from saved Teacher configuration")
    window, label = prepared.validation[0]
    input_path = DEPLOY / "benchmark_inputs/validation_window_batch1.csv"
    np.savetxt(input_path, window.numpy(), delimiter=",", fmt="%.9g")
    (input_path.with_suffix(".json")).write_text(json.dumps({
        "shape": [1, 100, 40], "label_index": int(label),
        "class_order": ["Up", "Stationary", "Down"],
        "source": "first window from the saved exploratory validation partition",
        "training_file_sha256": EXPECTED_SHA, "frozen_validation_endpoints_verified": True,
        "cf2_test_data_accessed": False,
    }, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {input_path}; validation label index {int(label)}; CF2 test data not accessed")


if __name__ == "__main__":
    main()
