"""Tune on CF_1, refit on CF_2 training, and evaluate on CF_2 testing."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import signal
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from baseline_pipeline.configuration import resolve_target_rows
from baseline_pipeline.data import load_dataset_file
from baseline_pipeline.evaluation import CLASS_IDS, CLASS_NAMES, calculate_metrics
from baseline_pipeline.models import MODEL_NAMES
from baseline_pipeline.reporting import checkpoint_metadata, class_distribution_rows
from baseline_pipeline.run_state import RunDirectory
from baseline_pipeline.training import (
    fit_final_estimator,
    majority_predictions,
    select_configurations,
)


DEFAULT_CONFIG = ROOT / "configs" / "baselines.json"
DATA_ROOT = ROOT / "Extracteed/BenchmarkDatasets/NoAuction/1.NoAuction_Zscore"
DEFAULT_CF1_TRAIN = DATA_ROOT / "NoAuction_Zscore_Training/Train_Dst_NoAuction_ZScore_CF_1.txt"
DEFAULT_CF1_TEST = DATA_ROOT / "NoAuction_Zscore_Testing/Test_Dst_NoAuction_ZScore_CF_1.txt"
DEFAULT_CF2_TRAIN = DATA_ROOT / "NoAuction_Zscore_Training/Train_Dst_NoAuction_ZScore_CF_2.txt"
DEFAULT_CF2_TEST = DATA_ROOT / "NoAuction_Zscore_Testing/Test_Dst_NoAuction_ZScore_CF_2.txt"
METRIC_FIELDS = [
    "split", "model", "target_row", "accuracy", "macro_precision", "macro_recall", "macro_f1",
    "up_precision", "up_recall", "up_f1", "stationary_precision", "stationary_recall",
    "stationary_f1", "down_precision", "down_recall", "down_f1",
]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cf1-train", type=Path, default=DEFAULT_CF1_TRAIN)
    parser.add_argument("--cf1-validation", type=Path, default=DEFAULT_CF1_TEST)
    parser.add_argument("--cf2-train", type=Path, default=DEFAULT_CF2_TRAIN)
    parser.add_argument("--cf2-test", type=Path, default=DEFAULT_CF2_TEST)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output-root", type=Path, default=ROOT / "results" / "baselines")
    parser.add_argument("--target-rows", type=int, nargs="+", default=None)
    parser.add_argument("--seed", type=int, default=None)
    return parser.parse_args(argv)


def package_versions() -> dict[str, str | None]:
    from importlib.metadata import PackageNotFoundError, version

    result: dict[str, str | None] = {"python": platform.python_version()}
    for package in ("numpy", "scikit-learn", "lightgbm", "joblib"):
        try:
            result[package] = version(package)
        except PackageNotFoundError:
            result[package] = None
    return result


def missing_dependencies() -> list[str]:
    from importlib.util import find_spec

    return [
        package for package, module in (
            ("numpy", "numpy"),
            ("scikit-learn", "sklearn"),
            ("lightgbm", "lightgbm"),
            ("joblib", "joblib"),
        ) if find_spec(module) is None
    ]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _metric_row(split: str, model: str, target_row: int, metrics: dict[str, Any]) -> dict[str, Any]:
    row: dict[str, Any] = {
        "split": split,
        "model": model,
        "target_row": target_row,
        "accuracy": metrics["accuracy"],
        "macro_precision": metrics["macro_precision"],
        "macro_recall": metrics["macro_recall"],
        "macro_f1": metrics["macro_f1"],
    }
    for class_name, values in metrics["per_class"].items():
        for metric_name, value in values.items():
            row[f"{class_name}_{metric_name}"] = value
    return row


def _run(args: argparse.Namespace) -> int:
    config = json.loads(args.config.read_text(encoding="utf-8"))
    target_rows = resolve_target_rows(config, args.target_rows)
    seed = int(config["seed"] if args.seed is None else args.seed)
    paths = {
        "cf1_train": args.cf1_train,
        "cf1_validation": args.cf1_validation,
        "cf2_train": args.cf2_train,
        "cf2_test": args.cf2_test,
    }
    missing_paths = [str(path) for path in paths.values() if not path.is_file()]
    if missing_paths:
        raise SystemExit("Required CF files not found:\n" + "\n".join(missing_paths))
    missing = missing_dependencies()
    if missing:
        raise SystemExit(
            "Missing baseline dependencies: " + ", ".join(missing)
            + ". Install them in an approved project environment before experiments."
        )

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    run = RunDirectory(args.output_root, run_id)
    run_dir = run.start()  # exclusive create: an existing run directory is never overwritten
    try:
        # Only CF_1 arrays are loaded while model selection is in progress.
        X_cf1_fit, y_cf1_fit = load_dataset_file(paths["cf1_train"], "CF_1 training")
        X_cf1_val, y_cf1_val = load_dataset_file(paths["cf1_validation"], "CF_1 validation")

        versions = package_versions()
        file_metadata = {
            name: {
                "path": str(path.resolve()),
                "bytes": path.stat().st_size,
                "sha256": sha256_file(path) if name.startswith("cf1_") else None,
            }
            for name, path in paths.items()
        }
        run_config = {
            "run_id": run_id,
            "seed": seed,
            "target_rows": target_rows,
            "target_horizon_mapping": "unverified; source label rows only",
            "class_ids": {str(k): CLASS_NAMES[k] for k in CLASS_IDS},
            "feature_count": int(X_cf1_fit.shape[1]),
            "fold_protocol": {
                "selection_fit": "CF_1 training (one fold day)",
                "selection_validation": "CF_1 testing (following fold day)",
                "final_refit": "all CF_2 training observations (two fold days)",
                "final_evaluation": "CF_2 testing (following fold day)",
            },
            "limitations": [
                "CF files contain all five stocks but exact stock/day column offsets and serialization order are unknown.",
                "CF_1 day-level validation avoids requiring within-file segment offsets, but does not establish row-level stock/day order or remove every possible dependence.",
                "ZScore normalization statistics scope and train/test independence are unresolved.",
            ],
            "preprocessing": "none; supplied features are already ZScore normalized",
            "candidate_configs": config["models"],
            "package_versions": versions,
            "files": file_metadata,
        }
        (run_dir / "experiment_config.json").write_text(json.dumps(run_config, indent=2), encoding="utf-8")

        selected, tuning_rows, validation_rows = select_configurations(
            X_cf1_fit,
            y_cf1_fit,
            X_cf1_val,
            y_cf1_val,
            target_rows,
            config["models"],
            seed,
            model_names=MODEL_NAMES,
        )

        # CF_2 data is first opened after all validation-based selections are fixed.
        X_cf2_train, y_cf2_train = load_dataset_file(paths["cf2_train"], "CF_2 training")
        X_cf2_test, y_cf2_test = load_dataset_file(paths["cf2_test"], "CF_2 testing")
        for name in ("cf2_train", "cf2_test"):
            file_metadata[name]["sha256"] = sha256_file(paths[name])
        run_config["files"] = file_metadata
        run_config["cf2_test_first_loaded_after_selection"] = True

        # Validation majority classifier is determined only from CF_1 training.
        validation_predictions: list[dict[str, Any]] = []
        for target_row in target_rows:
            target_index = target_row - 145
            label, prediction = majority_predictions(y_cf1_fit[:, target_index], len(y_cf1_val))
            validation_rows.append(_metric_row(
                "validation", "majority_class", target_row,
                calculate_metrics(y_cf1_val[:, target_index], prediction),
            ))
            validation_predictions.extend({
                "observation_index": int(i),
                "target_row": target_row,
                "actual_class": int(y_cf1_val[i, target_index]),
                "predicted_class": int(label),
            } for i in range(len(prediction)))

        (run_dir / "selected_configs.json").write_text(json.dumps({
            f"{model}_target_row_{row}": params for (model, row), params in selected.items()
        }, indent=2), encoding="utf-8")

        distribution_rows = []
        distribution_rows.extend(class_distribution_rows(y_cf1_fit, "cf1_train_selection_fit", target_rows))
        distribution_rows.extend(class_distribution_rows(y_cf1_val, "cf1_test_validation", target_rows))
        distribution_rows.extend(class_distribution_rows(y_cf2_train, "cf2_train_final_refit", target_rows))
        distribution_rows.extend(class_distribution_rows(y_cf2_test, "cf2_test_final_evaluation", target_rows))
        write_csv(run_dir / "class_distributions.csv", distribution_rows, [
            "partition", "target_row", "class_id", "class_name", "count", "fraction"
        ])

        final_metrics: list[dict[str, Any]] = []
        confusion_rows: list[dict[str, Any]] = []
        test_predictions: list[dict[str, Any]] = []
        checkpoint_records: list[dict[str, Any]] = []
        for target_row in target_rows:
            target_index = target_row - 145
            majority_label, majority_pred = majority_predictions(
                y_cf2_train[:, target_index], len(y_cf2_test)
            )
            majority_metrics = calculate_metrics(y_cf2_test[:, target_index], majority_pred)
            final_metrics.append(_metric_row("test", "majority_class", target_row, majority_metrics))
            test_predictions.extend({
                "observation_index": int(i),
                "target_row": target_row,
                "actual_class": int(y_cf2_test[i, target_index]),
                "predicted_class": int(majority_label),
            } for i in range(len(majority_pred)))
            _append_confusion(confusion_rows, "majority_class", target_row, majority_metrics["confusion_matrix"])

            for model_name in MODEL_NAMES:
                params = selected[(model_name, target_row)]
                model = fit_final_estimator(model_name, params, X_cf2_train, y_cf2_train[:, target_index], seed)
                prediction = model.predict(X_cf2_test)
                metrics = calculate_metrics(y_cf2_test[:, target_index], prediction)
                final_metrics.append(_metric_row("test", model_name, target_row, metrics))
                _append_confusion(confusion_rows, model_name, target_row, metrics["confusion_matrix"])

                checkpoint_dir = run_dir / "checkpoints" / model_name / f"target_row_{target_row}"
                checkpoint_dir.mkdir(parents=True, exist_ok=False)
                checkpoint_path = checkpoint_dir / "model.joblib"
                import joblib
                joblib.dump(model, checkpoint_path)
                metadata = checkpoint_metadata(
                    model_name=model_name,
                    target_row=target_row,
                    selected_config=params,
                    seed=seed,
                    refit_file_sha256=file_metadata["cf2_train"]["sha256"],
                    package_versions=versions,
                )
                metadata["checkpoint_file"] = "model.joblib"
                metadata["checkpoint_sha256"] = sha256_file(checkpoint_path)
                metadata_path = checkpoint_dir / "checkpoint_metadata.json"
                metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
                checkpoint_records.append({
                    "model": model_name,
                    "target_row": target_row,
                    "checkpoint": str(checkpoint_path.relative_to(run_dir)),
                    "metadata": str(metadata_path.relative_to(run_dir)),
                    "selected_config": json.dumps(params, sort_keys=True),
                    "checkpoint_sha256": metadata["checkpoint_sha256"],
                })

        write_csv(run_dir / "validation_metrics.csv", validation_rows, METRIC_FIELDS)
        write_csv(run_dir / "test_metrics.csv", final_metrics, METRIC_FIELDS)
        write_csv(run_dir / "tuning_trials.csv", tuning_rows, [
            "target_row", "model", "params", "validation_macro_f1", "validation_accuracy"
        ])
        write_csv(run_dir / "confusion_matrices.csv", confusion_rows, [
            "model", "target_row", "actual_class", "predicted_class", "count"
        ])
        write_csv(run_dir / "majority_validation_predictions.csv", validation_predictions, [
            "observation_index", "target_row", "actual_class", "predicted_class"
        ])
        write_csv(run_dir / "majority_test_predictions.csv", test_predictions, [
            "observation_index", "target_row", "actual_class", "predicted_class"
        ])
        write_csv(run_dir / "checkpoint_manifest.csv", checkpoint_records, [
            "model", "target_row", "checkpoint", "metadata", "selected_config", "checkpoint_sha256"
        ])
        run_config["artifact_files"] = [
            "class_distributions.csv", "validation_metrics.csv", "test_metrics.csv",
            "tuning_trials.csv", "confusion_matrices.csv", "majority_validation_predictions.csv",
            "majority_test_predictions.csv", "selected_configs.json", "checkpoint_manifest.csv",
        ]
        (run_dir / "experiment_config.json").write_text(json.dumps(run_config, indent=2), encoding="utf-8")
        run.complete()
        print(f"Completed baseline run: {run_dir}")
        return 0
    except BaseException as exc:
        try:
            run.fail(exc)
        except BaseException:
            pass
        raise


def _append_confusion(rows: list[dict[str, Any]], model: str, target_row: int, matrix: list[list[int]]) -> None:
    for actual_ix, actual_class in enumerate(CLASS_IDS):
        for predicted_ix, predicted_class in enumerate(CLASS_IDS):
            rows.append({
                "model": model,
                "target_row": target_row,
                "actual_class": CLASS_NAMES[actual_class],
                "predicted_class": CLASS_NAMES[predicted_class],
                "count": matrix[actual_ix][predicted_ix],
            })


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    old_sigterm = signal.getsignal(signal.SIGTERM)

    def on_sigterm(signum, frame):
        raise KeyboardInterrupt(f"interrupted by signal {signum}")

    signal.signal(signal.SIGTERM, on_sigterm)
    try:
        return _run(args)
    finally:
        signal.signal(signal.SIGTERM, old_sigterm)


if __name__ == "__main__":
    raise SystemExit(main())
