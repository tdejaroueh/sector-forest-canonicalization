"""Boundary and paired-category fixtures, plus constructor instrumentation regression."""
from pathlib import Path
import sys
import unittest

sys.dont_write_bytecode = True
from experiments.stability.support import *
from experiments.stability.analyze import run_details, summaries
from experiments.stability.kernel import CapturingConstructor


class TemporalTests(unittest.TestCase):
    def test_missing_frame_and_team_half_boundaries(self):
        a = dict(stratum=np.array([0, 0, 0, 0, 1, 1, 1], dtype=np.int8),
                 frames=np.array([0, 1, 3, 4, 4, 5, 6]),
                 timestamps_ms=np.array([0, 40, 120, 160, 160, 200, 240]),
                 DT_class=np.array([1, 1, 1, 2, 2, 3, 3]), SG_class=np.array([8] * 7))
        ok = valid_pairs(a)
        np.testing.assert_array_equal(ok, [True, False, True, False, True, True])
        runs = {r: run_details(a, a[r + '_class']) for r in ['DT', 'SG']}
        t, p, d = summaries(a, ok, runs)
        dt, sg = [r for r in t if r['scope'] == 'pooled']
        self.assertEqual((dt['changed_pairs'], sg['changed_pairs']), (2, 0))
        self.assertEqual((dt['occupancy_intervals'], sg['occupancy_intervals']), (5, 3))
        self.assertAlmostEqual(sg['mean_occupancy_seconds'], 7 / 25 / 3)
        self.assertEqual([r['count'] for r in p if r['scope'] == 'pooled'], [2, 2, 0, 0])

    def test_all_four_transition_categories(self):
        a = dict(stratum=np.zeros(5, np.int8), frames=np.arange(5), timestamps_ms=40 * np.arange(5),
                 DT_class=np.array([1, 1, 2, 2, 3]), SG_class=np.array([1, 1, 1, 2, 3]))
        ok = valid_pairs(a)
        runs = {r: run_details(a, a[r + '_class']) for r in ['DT', 'SG']}
        t, p, d = summaries(a, ok, runs)
        self.assertEqual([r['count'] for r in p if r['scope'] == 'pooled'], [1, 1, 1, 1])
        self.assertEqual(d[0]['net_suppressed_changes'], 0)
        self.assertAlmostEqual(d[0]['relative_increase_in_mean_occupancy'], 0)

    def test_timestamp_gap_breaks_adjacency(self):
        a = dict(stratum=np.array([0, 0]), frames=np.array([10, 11]), timestamps_ms=np.array([0, 80]))
        self.assertFalse(valid_pairs(a)[0])

    def test_capture_preserves_original_constructor(self):
        a = loadnp(INPUT / 'assignments.npz')
        z = loadnp(INPUT / 'coordinates/00.npz')
        xy = z['coordinates'][a['indices'][0]]
        ctor = CapturingConstructor()
        dt, sg = ctor(xy, compare_original=True)
        self.assertEqual(ctor.calls, 1)
        self.assertTrue(sg < dt)
        with readonly(INPUT / 'graphs.sqlite') as db:
            g = json.loads(db.execute('SELECT graph FROM graphs WHERE id=?', (int(a['graph_ids'][0]),)).fetchone()[0])
        self.assertEqual(sg, set(map(tuple, g['edges'])))


if __name__ == '__main__':
    unittest.main()
