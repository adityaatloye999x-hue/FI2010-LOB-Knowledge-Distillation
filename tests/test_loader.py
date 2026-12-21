"""Unit tests for FI-2010 loading and chronological sequence construction."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from loader import load_fi2010, make_sequences, make_split_sequences


def encoded_fixture(n_observations: int) -> tuple[np.ndarray, np.ndarray]:
    X = np.zeros((n_observations, 144), dtype=np.float32)
    X[:, 0] = np.arange(n_observations, dtype=np.float32)
    y = np.empty((n_observations, 5), dtype=np.int64)
    for target in range(5):
        y[:, target] = (np.arange(n_observations) + target) % 3
    return X, y


class LoadFI2010Tests(unittest.TestCase):
    def write_matrix(self, path: Path, raw_labels: np.ndarray | None = None) -> None:
        data = np.zeros((149, 8), dtype=np.float32)
        data[:144] = np.arange(144 * 8, dtype=np.float32).reshape(144, 8)
        data[[129, 130, 131, 135, 136, 137, 141, 142, 143], :] = 0
        labels = np.tile(np.array([1, 2, 3, 1, 2, 3, 1, 2], dtype=np.float32), (5, 1))
        data[144:] = labels if raw_labels is None else raw_labels
        np.savetxt(path, data)

    def test_input_dimensions_dtypes_and_label_encoding(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "fi2010.txt"
            self.write_matrix(path)
            X, y = load_fi2010(path)

        self.assertEqual(X.shape, (8, 144))
        self.assertEqual(y.shape, (8, 5))
        self.assertEqual(X.dtype, np.float32)
        self.assertEqual(y.dtype, np.int64)
        np.testing.assert_array_equal(y[0], [0, 0, 0, 0, 0])
        np.testing.assert_array_equal(y[1], [1, 1, 1, 1, 1])
        np.testing.assert_array_equal(y[2], [2, 2, 2, 2, 2])

    def test_constant_zero_features_are_preserved(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "fi2010.txt"
            self.write_matrix(path)
            X, _ = load_fi2010(path)
        for feature_index in (129, 130, 131, 135, 136, 137, 141, 142, 143):
            with self.subTest(feature_index=feature_index):
                self.assertTrue(np.all(X[:, feature_index] == 0))

    def test_wrong_input_row_count_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "wrong_rows.txt"
            np.savetxt(path, np.zeros((148, 3), dtype=np.float32))
            with self.assertRaisesRegex(ValueError, "149 rows"):
                load_fi2010(path)

    def test_invalid_raw_label_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "bad_label.txt"
            labels = np.ones((5, 8), dtype=np.float32)
            labels[0, 0] = 4
            self.write_matrix(path, labels)
            with self.assertRaisesRegex(ValueError, "raw codes"):
                load_fi2010(path)

    def test_nonfinite_input_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "nonfinite.txt"
            self.write_matrix(path)
            data = np.loadtxt(path, dtype=np.float32)
            data[0, 0] = np.nan
            np.savetxt(path, data)
            with self.assertRaisesRegex(ValueError, "NaN or infinite"):
                load_fi2010(path)


class SequenceTests(unittest.TestCase):
    def test_expected_5000_by_100_dimensions_for_confirmed_segment(self) -> None:
        X, y = encoded_fixture(5_000)
        X_seq, y_seq = make_sequences(X, y, segment_starts=(0,))
        self.assertEqual(X_seq.shape, (4_901, 100, 144))
        self.assertEqual(y_seq.shape, (4_901,))

    def test_default_length_target_and_chronological_order(self) -> None:
        X, y = encoded_fixture(106)
        X_seq, y_seq = make_sequences(X, y, segment_starts=(0,))
        self.assertEqual(X_seq.shape, (7, 100, 144))
        np.testing.assert_array_equal(X_seq[0, :, 0], np.arange(100))
        np.testing.assert_array_equal(X_seq[-1, :, 0], np.arange(6, 106))
        np.testing.assert_array_equal(y_seq, y[99:, 0])

    def test_final_observation_label_alignment_and_target_choice(self) -> None:
        X, y = encoded_fixture(8)
        X_seq, y_seq = make_sequences(
            X, y, sequence_length=3, target_index=4, segment_starts=(0,)
        )
        self.assertEqual(X_seq.shape, (6, 3, 144))
        np.testing.assert_array_equal(y_seq, y[2:, 4])

    def test_no_window_crosses_a_declared_segment_boundary(self) -> None:
        X, y = encoded_fixture(8)
        X_seq, y_seq = make_sequences(
            X, y, sequence_length=3, segment_starts=(0, 4)
        )
        self.assertEqual(X_seq.shape, (4, 3, 144))
        np.testing.assert_array_equal(
            X_seq[:, :, 0],
            [[0, 1, 2], [1, 2, 3], [4, 5, 6], [5, 6, 7]],
        )
        np.testing.assert_array_equal(y_seq, y[[2, 3, 6, 7], 0])

    def test_train_and_test_are_sequenced_separately(self) -> None:
        X_train, y_train = encoded_fixture(6)
        X_test, y_test = encoded_fixture(7)
        X_train[:, 0] += 10
        X_test[:, 0] += 1_000
        (X_train_seq, _), (X_test_seq, _) = make_split_sequences(
            X_train,
            y_train,
            X_test,
            y_test,
            sequence_length=3,
            train_segment_starts=(0,),
            test_segment_starts=(0,),
        )
        self.assertTrue(np.all(X_train_seq[:, :, 0] < 100))
        self.assertTrue(np.all(X_test_seq[:, :, 0] >= 1_000))
        self.assertEqual(X_train_seq.shape[0], 4)
        self.assertEqual(X_test_seq.shape[0], 5)

    def test_unverified_continuity_is_not_assumed(self) -> None:
        X, y = encoded_fixture(5)
        with self.assertRaisesRegex(ValueError, "continuity.*not been verified"):
            make_sequences(X, y, sequence_length=2)

    def test_invalid_target_indices_are_rejected(self) -> None:
        X, y = encoded_fixture(5)
        for target_index in (-1, 5, 1.5, True):
            with self.subTest(target_index=target_index):
                with self.assertRaisesRegex(ValueError, "target_index"):
                    make_sequences(
                        X, y, sequence_length=2, target_index=target_index,
                        segment_starts=(0,),
                    )

    def test_invalid_sequence_lengths_are_rejected(self) -> None:
        X, y = encoded_fixture(5)
        for sequence_length in (0, -1, 1.5, 6, True):
            with self.subTest(sequence_length=sequence_length):
                with self.assertRaisesRegex(ValueError, "sequence_length"):
                    make_sequences(
                        X, y, sequence_length=sequence_length,
                        segment_starts=(0,),
                    )

    def test_invalid_segment_starts_are_rejected(self) -> None:
        X, y = encoded_fixture(6)
        for starts in ((1,), (0, 3, 3), (0, 6), (0, 2.5)):
            with self.subTest(starts=starts):
                with self.assertRaises(ValueError):
                    make_sequences(X, y, sequence_length=2, segment_starts=starts)


if __name__ == "__main__":
    unittest.main()
