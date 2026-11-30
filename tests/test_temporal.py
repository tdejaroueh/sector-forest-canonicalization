"""Sequence boundaries, exact counts and held-out occurrence weights."""
import unittest
import numpy as np
from experiments.temporal import run_stream, catalogue, coverage


class SequenceTests(unittest.TestCase):
    def fixture(self):
        return dict(stratum=np.array([0, 0, 0, 0, 0, 1, 1]),
                    frames=np.array([1, 2, 4, 5, 6, 1, 2]),
                    timestamps_ms=np.array([0, 40, 120, 160, 200, 0, 40]))

    def test_runs_never_bridge_missing_frames_or_strata(self):
        stream = run_stream(self.fixture(), np.ones(7, dtype=int))
        self.assertEqual(stream['duration'].tolist(), [2, 3, 2])
        self.assertEqual(len(catalogue(stream, 2, 2)['tokens']), 0)

    def test_full_sequences_and_stratum_counts(self):
        stream = run_stream(self.fixture(), np.array([1, 2, 2, 3, 4, 4, 1]))
        cat = catalogue(stream, 2, 2)
        self.assertEqual(cat['tokens'].tolist(), [[1, 2], [2, 3], [3, 4], [4, 1]])
        self.assertEqual(cat['by_stratum'].tolist(), [[1, 0], [1, 0], [1, 0], [0, 1]])

    def test_timestamp_gap_breaks_sequences(self):
        data = dict(stratum=np.array([0, 0]), frames=np.array([10, 11]), timestamps_ms=np.array([0, 80]))
        stream = run_stream(data, np.array([1, 2]))
        self.assertEqual(len(catalogue(stream, 2, 1)['tokens']), 0)

    def test_occurrence_and_vocabulary_weights_differ(self):
        result = coverage(np.array([10, 1, 1]), np.array([2, 0, 0]))
        self.assertAlmostEqual(result['occurrence_coverage'], 10 / 12)
        self.assertAlmostEqual(result['vocabulary_coverage'], 1 / 3)


if __name__ == '__main__':
    unittest.main()
