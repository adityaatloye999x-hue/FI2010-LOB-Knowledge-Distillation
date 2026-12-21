"""Synthetic unit tests for baseline selection, reporting, and run integrity."""

from __future__ import annotations

import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from baseline_pipeline.configuration import resolve_target_rows
from baseline_pipeline.reporting import checkpoint_metadata, class_distribution_rows
from baseline_pipeline.run_state import RunDirectory
from baseline_pipeline.training import (
    majority_class,
    majority_predictions,
    select_configurations,
    tune_on_validation,
)
from baseline_pipeline.models import create_estimator
from baseline_pipeline.data import load_dataset_file
from scripts import run_baselines as baseline_runner


class MajorityBaselineTests(unittest.TestCase):
    def test_majority_class_tie_break_and_prediction_values(self):
        label, predictions = majority_predictions(np.asarray([2, 1, 2, 1]), 5)
        self.assertEqual(label, 1)  # tie resolves to the lowest encoded class ID
        np.testing.assert_array_equal(predictions, np.ones(5, dtype=np.int64))

    def test_majority_uses_only_supplied_fit_labels(self):
        self.assertEqual(majority_class(np.asarray([2, 2, 1, 2])), 2)
        with self.assertRaises(ValueError):
            majority_class(np.asarray([], dtype=np.int64))


class SelectionTests(unittest.TestCase):
    def test_all_five_target_rows_are_selected_independently(self):
        X_fit = np.arange(12, dtype=np.float32).reshape(4, 3)
        y_fit = np.column_stack([np.full(4, row % 3) for row in range(5)])
        X_val = np.arange(6, dtype=np.float32).reshape(2, 3) + 100
        y_val = np.column_stack([np.full(2, row % 3) for row in range(5)])
        calls = []

        def fake_tune(model, candidates, xfit, yfit, xval, yvalidation, seed):
            calls.append((model, yfit.copy(), yvalidation.copy(), xfit.copy(), xval.copy(), seed))
            row_marker = int(yvalidation[0])
            params = {"selected_for_target": row_marker}
            metrics = {
                "accuracy": 1.0,
                "macro_precision": 1.0,
                "macro_recall": 1.0,
                "macro_f1": 1.0,
                "per_class": {},
            }
            return params, [{"model": model, "params": json.dumps(params),
                             "validation_macro_f1": 1.0, "validation_accuracy": 1.0}], metrics

        selected, trials, validation = select_configurations(
            X_fit, y_fit, X_val, y_val,
            [145, 146, 147, 148, 149],
            {"logistic_regression": [{}]},
            17,
            model_names=("logistic_regression",),
            tune_fn=fake_tune,
        )
        self.assertEqual(len(calls), 5)
        self.assertEqual(set(selected), {("logistic_regression", row) for row in range(145, 150)})
        self.assertEqual(len(trials), 5)
        self.assertEqual(len(validation), 5)
        for row_index, call in enumerate(calls):
            _, yfit, yvalidation, xfit, xvalidation, seed = call
            np.testing.assert_array_equal(yfit, y_fit[:, row_index])
            np.testing.assert_array_equal(yvalidation, y_val[:, row_index])
            np.testing.assert_array_equal(xfit, X_fit)
            np.testing.assert_array_equal(xvalidation, X_val)
            self.assertEqual(seed, 17)

    def test_validation_labels_drive_hyperparameter_selection(self):
        class FakeEstimator:
            def __init__(self, params):
                self.params = params

            def fit(self, X, y):
                return self

            def predict(self, X):
                return np.full(len(X), self.params["class"], dtype=np.int64)

        def fake_factory(model, params, seed):
            return FakeEstimator(params)

        def simple_metrics(y_true, y_pred):
            score = float(np.mean(y_true == y_pred))
            return {"macro_f1": score, "accuracy": score}

        with patch("baseline_pipeline.training.create_estimator", side_effect=fake_factory), patch(
            "baseline_pipeline.training.calculate_metrics", side_effect=simple_metrics
        ):
            candidates = [{"class": 0}, {"class": 1}]
            selected_a, _, _ = tune_on_validation(
                "fake", candidates, np.zeros((2, 1)), np.asarray([0, 1]),
                np.zeros((2, 1)), np.asarray([1, 1]), 1,
            )
            selected_b, _, _ = tune_on_validation(
                "fake", candidates, np.zeros((2, 1)), np.asarray([0, 1]),
                np.zeros((2, 1)), np.asarray([0, 0]), 1,
            )
        self.assertEqual(selected_a, {"class": 1})
        self.assertEqual(selected_b, {"class": 0})

    def test_selection_api_has_no_cf2_test_input(self):
        # CF_2 test arrays cannot affect selection through this API: only CF_1
        # fitting/validation arrays and candidates are accepted.
        names = set(__import__("inspect").signature(select_configurations).parameters)
        self.assertFalse(any("test" in name.lower() or "cf2" in name.lower() for name in names))


class RunnerDataIsolationTests(unittest.TestCase):
    def test_runner_loads_cf2_only_after_selection_and_uses_test_labels_for_final_metrics(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            file_paths = {
                "cf1_train": root / "cf1_train.txt",
                "cf1_validation": root / "cf1_test.txt",
                "cf2_train": root / "cf2_train.txt",
                "cf2_test": root / "cf2_test.txt",
            }
            raw_labels = {
                "cf1_train": np.full((5, 3), 1, dtype=np.float32),
                "cf1_validation": np.full((5, 3), 2, dtype=np.float32),
                "cf2_train": np.full((5, 3), 3, dtype=np.float32),
                "cf2_test": np.tile(np.asarray([1, 2, 3], dtype=np.float32), (5, 1)),
            }
            for file_index, (name, path) in enumerate(file_paths.items()):
                matrix = np.zeros((149, 3), dtype=np.float32)
                matrix[:144] = file_index
                matrix[144:] = raw_labels[name]
                np.savetxt(path, matrix)

            config_path = root / "config.json"
            config_path.write_text(json.dumps({
                "seed": 7,
                "target_rows": [145],
                "models": {
                    "logistic_regression": [{}],
                    "random_forest": [{}],
                    "lightgbm": [{}],
                },
            }), encoding="utf-8")

            args = baseline_runner.parse_args([
                "--cf1-train", str(file_paths["cf1_train"]),
                "--cf1-validation", str(file_paths["cf1_validation"]),
                "--cf2-train", str(file_paths["cf2_train"]),
                "--cf2-test", str(file_paths["cf2_test"]),
                "--config", str(config_path),
                "--output-root", str(root / "runs"),
            ])
            events = []
            selection_complete = False
            test_metric_inputs = []
            expected_test_labels = np.tile(np.arange(3, dtype=np.int64)[:, None], (1, 5))
            expected_test_target = np.arange(3, dtype=np.int64)

            def recording_loader(path, split_name):
                nonlocal selection_complete
                path = Path(path)
                key = next(key for key, value in file_paths.items() if value == path)
                if key.startswith("cf2_"):
                    self.assertTrue(selection_complete, f"{key} loaded before selection completed")
                events.append(f"load:{key}")
                return load_dataset_file(path, split_name)

            def recording_selection(X_fit, y_fit, X_validation, y_validation,
                                    target_rows, candidates, seed, *, model_names):
                nonlocal selection_complete
                events.append("selection:begin")
                # Source files are actually parsed here; each split has a distinct
                # label signature so CF2 test labels cannot be mistaken for CF1 labels.
                np.testing.assert_array_equal(y_fit, np.zeros((3, 5), dtype=np.int64))
                np.testing.assert_array_equal(y_validation, np.ones((3, 5), dtype=np.int64))
                self.assertFalse(np.array_equal(y_validation, expected_test_labels))
                selected = {
                    (model, row): {"synthetic_selected": True}
                    for model in model_names for row in target_rows
                }
                events.append("selection:complete")
                selection_complete = True
                return selected, [], []

            class FakeFinalModel:
                def predict(self, X):
                    return np.zeros(len(X), dtype=np.int64)

            def fake_metrics(y_true, y_pred):
                labels = np.asarray(y_true).copy()
                if np.array_equal(labels, expected_test_target):
                    self.assertTrue(selection_complete)
                    test_metric_inputs.append(labels)
                return {
                    "accuracy": 1.0,
                    "macro_precision": 1.0,
                    "macro_recall": 1.0,
                    "macro_f1": 1.0,
                    "per_class": {
                        "up": {"precision": 1.0, "recall": 1.0, "f1": 1.0},
                        "stationary": {"precision": 1.0, "recall": 1.0, "f1": 1.0},
                        "down": {"precision": 1.0, "recall": 1.0, "f1": 1.0},
                    },
                    "confusion_matrix": [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
                }

            fake_joblib = types.ModuleType("joblib")
            fake_joblib.dump = lambda model, path: Path(path).write_bytes(b"synthetic-checkpoint")
            with patch.object(baseline_runner, "missing_dependencies", return_value=[]), \
                 patch.object(baseline_runner, "package_versions", return_value={"python": "synthetic"}), \
                 patch.object(baseline_runner, "load_dataset_file", side_effect=recording_loader), \
                 patch.object(baseline_runner, "select_configurations", side_effect=recording_selection), \
                 patch.object(baseline_runner, "fit_final_estimator", return_value=FakeFinalModel()), \
                 patch.object(baseline_runner, "calculate_metrics", side_effect=fake_metrics), \
                 patch.dict(sys.modules, {"joblib": fake_joblib}):
                result = baseline_runner._run(args)

            self.assertEqual(result, 0)
            self.assertEqual(events, [
                "load:cf1_train",
                "load:cf1_validation",
                "selection:begin",
                "selection:complete",
                "load:cf2_train",
                "load:cf2_test",
            ])
            # One majority and three model final evaluations use CF2 test labels;
            # none are visible to the selection function.
            self.assertEqual(len(test_metric_inputs), 4)
            for labels in test_metric_inputs:
                np.testing.assert_array_equal(labels, expected_test_target)


class ReportingAndConfigurationTests(unittest.TestCase):
    def test_class_distribution_counts_and_fractions_for_each_partition(self):
        labels = np.asarray([
            [0, 1, 2, 0, 1],
            [0, 1, 2, 1, 1],
            [2, 1, 0, 2, 2],
        ])
        rows = class_distribution_rows(labels, "synthetic_fit", [145, 149])
        first = [row for row in rows if row["target_row"] == 145]
        self.assertEqual([row["count"] for row in first], [2, 0, 1])
        self.assertAlmostEqual(sum(row["fraction"] for row in first), 1.0)
        self.assertTrue(all(row["partition"] == "synthetic_fit" for row in rows))

    def test_config_rows_are_default_and_cli_rows_override(self):
        config = {"target_rows": [145, 147]}
        self.assertEqual(resolve_target_rows(config, None), [145, 147])
        self.assertEqual(resolve_target_rows(config, [149]), [149])
        with self.assertRaises(ValueError):
            resolve_target_rows(config, [145, 145])

    def test_checkpoint_metadata_binds_row_seed_config_and_refit_hash(self):
        metadata = checkpoint_metadata(
            model_name="random_forest",
            target_row=148,
            selected_config={"n_estimators": 20},
            seed=11,
            refit_file_sha256="abc123",
            package_versions={"scikit-learn": "x.y"},
        )
        self.assertEqual(metadata["target_row"], 148)
        self.assertEqual(metadata["selected_configuration"], {"n_estimators": 20})
        self.assertEqual(metadata["refit_file_sha256"], "abc123")
        self.assertIn("unverified", metadata["target_horizon"])


class EstimatorConfigurationTests(unittest.TestCase):
    def test_estimators_receive_fixed_seed_and_candidate_parameters(self):
        calls = {}

        def capture(name):
            def constructor(*args, **kwargs):
                calls[name] = (args, kwargs)
                return object()
            return constructor

        sklearn = types.ModuleType("sklearn")
        linear = types.ModuleType("sklearn.linear_model")
        ensemble = types.ModuleType("sklearn.ensemble")
        lightgbm = types.ModuleType("lightgbm")
        linear.LogisticRegression = capture("logistic")
        ensemble.RandomForestClassifier = capture("forest")
        lightgbm.LGBMClassifier = capture("lightgbm")
        sklearn.linear_model = linear
        sklearn.ensemble = ensemble
        modules = {
            "sklearn": sklearn,
            "sklearn.linear_model": linear,
            "sklearn.ensemble": ensemble,
            "lightgbm": lightgbm,
        }
        with patch.dict(sys.modules, modules):
            create_estimator("logistic_regression", {"C": 2.0}, 23)
            create_estimator("random_forest", {"n_estimators": 17}, 23)
            create_estimator("lightgbm", {"num_leaves": 9}, 23)
        self.assertEqual(calls["logistic"][1]["random_state"], 23)
        self.assertEqual(calls["logistic"][1]["C"], 2.0)
        self.assertEqual(calls["forest"][1]["random_state"], 23)
        self.assertEqual(calls["forest"][1]["n_estimators"], 17)
        self.assertEqual(calls["lightgbm"][1]["random_state"], 23)
        self.assertTrue(calls["lightgbm"][1]["deterministic"])
        self.assertEqual(calls["lightgbm"][1]["num_leaves"], 9)


class RunStatusTests(unittest.TestCase):
    def test_existing_run_directory_collision_fails_safely(self):
        with __import__("tempfile").TemporaryDirectory() as temp_dir:
            first = RunDirectory(Path(temp_dir), "fixed-run")
            first.start()
            second = RunDirectory(Path(temp_dir), "fixed-run")
            with self.assertRaises(FileExistsError):
                second.start()

    def test_running_completed_and_failed_statuses(self):
        with __import__("tempfile").TemporaryDirectory() as temp_dir:
            completed = RunDirectory(Path(temp_dir), "complete")
            completed.start()
            status_file = completed.path / "run_status.json"
            self.assertEqual(json.loads(status_file.read_text())["status"], "running")
            completed.complete()
            self.assertEqual(json.loads(status_file.read_text())["status"], "completed")

            failed = RunDirectory(Path(temp_dir), "failure")
            failed.start()
            failed.fail(RuntimeError("synthetic failure"))
            payload = json.loads((failed.path / "run_status.json").read_text())
            self.assertEqual(payload["status"], "failed")
            self.assertEqual(payload["error_type"], "RuntimeError")
            self.assertEqual(payload["error_message"], "synthetic failure")


if __name__ == "__main__":
    unittest.main()
