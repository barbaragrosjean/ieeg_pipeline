"""Regression checks for MATLAB-compatible and inverse-variance review."""
import csv
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from preproc import variance_outliers, gross_channel_removal, remove_bad
from setting import Session


def signal_with_variance(values):
    amplitude = np.sqrt(np.asarray(values, dtype=float) / 2)
    return np.column_stack((-amplitude, amplitude))


class GrossRemovalTests(unittest.TestCase):
    def test_matlab_scores_and_segment_pooling(self):
        data = np.random.default_rng(7).normal(size=(30, 101))
        data[-1] *= 40
        expected_var = np.var(data, axis=1, ddof=1)
        distances = np.abs(expected_var - np.median(expected_var))
        expected_z = (distances - distances.mean()) / distances.std(ddof=1)
        variance, z, mask = variance_outliers([data[:, :40], data[:, 40:]], 2.33)
        np.testing.assert_allclose(variance, expected_var)
        np.testing.assert_allclose(z, expected_z, atol=1e-12)
        self.assertTrue(np.all(mask[np.abs(expected_z) > 2.33]))

    def test_inverse_tail_not_masked_by_high_variance(self):
        data = signal_with_variance([*range(1, 101), 100000., 1e-8])
        variance, z, mask = variance_outliers([data], 2.33)
        self.assertLess(abs(z[-1]), 2.33)
        self.assertTrue(mask[-1])
        self.assertTrue(mask[-2])
        inverse = 1 / variance
        distances = abs(inverse - np.median(inverse))
        inverse_z = (distances - distances.mean()) / distances.std(ddof=1)
        np.testing.assert_array_equal(mask, (abs(z) > 2.33) | (abs(inverse_z) > 2.33))

    def test_constant_variance_and_flat_channels(self):
        self.assertFalse(variance_outliers([signal_with_variance([1.] * 20)], 2.33)[2].any())
        data = signal_with_variance([1.] * 20 + [0.])
        data[-1] = 8  # Nonzero constant channels also have zero variance.
        self.assertTrue(variance_outliers([data], 2.33)[2][-1])
        self.assertFalse(variance_outliers([signal_with_variance([1.])], 2.33)[2].any())

    def test_invalid_threshold(self):
        for value in [None, 0, -1, np.nan, np.inf]:
            with self.assertRaises(ValueError):
                variance_outliers([signal_with_variance([1., 2.])], value)

    def test_iterative_interactive_csv_and_application(self):
        data = signal_with_variance([*range(1, 31), 1000., 1e6, 1e-9])
        original = data.copy()
        with tempfile.TemporaryDirectory() as directory:
            config = SimpleNamespace(OUT_PATH=Path(directory), PROJECT_PATH=Path(directory),
                                     PARTICIPANT_ID='test', SESSION_ID='cut', BIDS_ENTITIES={},
                                     VARIANCE_Z_THRESHOLD=2.33, GROSS_REVIEW_MODE='interactive',
                                     BAD_CHANNEL_CSVS=[], EXCLUSION_CRITERIA=None)
            session = Session(Path(directory), [data], 2048., [f'A{i}' for i in range(33)],
                              ['seeg'] * 33, np.array([0]), 'recording_start')
            with patch('preproc._review_channel', return_value=True), patch('builtins.input', side_effect=['y', 'n']):
                result = gross_channel_removal(session, config)
            with result['csv'].open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual([row['name'] for row in rows], ['A31', 'A32', 'A0', 'A30'])
            self.assertEqual([row['iteration'] for row in result['decisions']], [1, 1, 2, 2])
            np.testing.assert_array_equal(session.data[0], original)
            cleaned = remove_bad(session, config, result['csv'])
            self.assertEqual(len(cleaned.channel_names), 29)
            with self.assertRaises(FileExistsError):
                gross_channel_removal(session, config)

    def test_declined_proposals_stop_with_empty_csv(self):
        data = signal_with_variance([1.] * 30 + [10000.])
        with tempfile.TemporaryDirectory() as directory:
            config = SimpleNamespace(OUT_PATH=Path(directory), PARTICIPANT_ID='test',
                                     SESSION_ID='cut', BIDS_ENTITIES={}, VARIANCE_Z_THRESHOLD=2.33,
                                     GROSS_REVIEW_MODE='interactive')
            session = Session(Path(directory), [data], 2048., [f'A{i}' for i in range(31)],
                              ['seeg'] * 31, np.array([0]), 'recording_start')
            with patch('preproc._review_channel', return_value=False), patch('builtins.input') as prompt:
                result = gross_channel_removal(session, config)
            prompt.assert_not_called()
            self.assertEqual(result['csv'].read_text().strip(), 'name,criterion')


if __name__ == '__main__':
    unittest.main()
