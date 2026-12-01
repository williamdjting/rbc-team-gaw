"""The two final models in experiments/final_models load and behave as documented (no data files needed)."""
import json
import sys
import unittest

import numpy as np
import pandas as pd

from _helpers import EXP

FM = EXP / 'final_models'
sys.path.insert(0, str(FM))
import load_models as L  # noqa: E402

BASE = ['local_count_1d', 'local_count_3d', 'local_count_7d', 'neighbour_count_1d', 'neighbour_count_3d',
        'neighbour_count_7d', 'frp_sum_1d', 'frp_sum_7d', 'frp_max_1d', 'night_count_1d', 'active_days_7d',
        'disk1_active_days_7d', 'days_since_detection', 'history_left_censored', 'quiet_stratum',
        'ltg_cell_1d', 'ltg_3x3_1d', 'ltg_3x3_3d', 'ltg_9x9_1d', 'ltg_9x9_3d', 'ltg_days_since_3x3']
SHAPE = ['sp_burn_nb', 'sp_new_nb', 'sp_frp_nb', 'sp_size5', 'sp_growth5', 'sp_cos_growth', 'sp_burned_15d', 'sp_n20_burn_nb']
JUMP = ['jp_dist1', 'jp_dist3', 'jp_n3', 'jp_n5', 'jp_n8', 'jp_g5', 'jp_g8', 'jp_frp5']


def rows():
    """Three hand-made hexagon-days: burning yesterday, fire next door, quiet."""
    d = pd.DataFrame(0.0, index=range(3), columns=BASE + SHAPE + JUMP)
    d.loc[0, ['local_count_1d', 'local_count_3d', 'local_count_7d', 'active_days_7d', 'frp_sum_1d', 'frp_max_1d']] = [4, 10, 20, 5, 80, 30]
    d.loc[1, ['neighbour_count_1d', 'neighbour_count_3d', 'neighbour_count_7d', 'days_since_detection']] = [3, 6, 9, 153]
    d.loc[1, ['sp_burn_nb', 'sp_new_nb', 'sp_frp_nb', 'sp_size5', 'sp_growth5']] = [2, 1, 40, 25, 5]
    d.loc[2, ['days_since_detection', 'history_left_censored', 'quiet_stratum']] = [153, 1, 1]
    d.loc[2, ['jp_dist1', 'jp_dist3']] = 11
    d.loc[0, 'days_since_detection'] = 0
    d.loc[0, 'jp_dist1'] = 0
    return d


class FinalModelTest(unittest.TestCase):
    def test_inputs_match_the_documentation(self):
        self.assertEqual(L.NEXTDOOR.feature_names_, BASE + SHAPE)
        self.assertEqual(L.STACKED.feature_names_, BASE + ['nd_score'])
        self.assertEqual(L._F, BASE + JUMP)
        self.assertAlmostEqual(L.THRESHOLD, 0.311)

    def test_forecast_is_probability_above_threshold(self):
        p = L.forecast(rows(), return_prob=True)
        self.assertTrue(((p >= 0) & (p <= 1)).all())
        self.assertEqual(L.forecast(rows()).tolist(), (p >= L.THRESHOLD).tolist())

    def test_burning_cell_scores_above_quiet_cell(self):
        p = L.forecast(rows(), return_prob=True)
        self.assertGreater(p[0], 0.311, 'a cell burning hard yesterday is forecast to burn')
        self.assertLess(p[2], 0.01, 'a cell with no fire nearby for a week is not')

    def test_spread_score_only_for_next_door_cells(self):
        d = rows()
        before = L.forecast(d, return_prob=True)
        d.loc[[0, 2], SHAPE] = 99.0  # fire-shape inputs are ignored outside next-door cells
        after = L.forecast(d, return_prob=True)
        self.assertEqual(before[[0, 2]].tolist(), after[[0, 2]].tolist())
        d.loc[1, SHAPE] = 0.0
        self.assertNotEqual(L.forecast(d, return_prob=True)[1], before[1], 'but they matter for the next-door cell')

    def test_watch_score_is_deterministic_and_ranks_nearby_fire_higher(self):
        q = pd.concat([rows().iloc[[2]]] * 2, ignore_index=True)
        q.loc[1, ['jp_dist1', 'jp_dist3', 'jp_n3', 'jp_n5', 'jp_n8', 'jp_frp5']] = [3, 3, 4, 10, 20, 200]
        s = L.watch_score(q)
        self.assertTrue(np.array_equal(s, L.watch_score(q)))
        self.assertGreater(s[1], s[0], 'a quiet cell 3 hexagons from a big fire ranks above one with nothing nearby')

    def test_scaling_file_is_complete(self):
        sc = json.loads((FM / 'watch_list_focal_mlp/scaling.json').read_text(encoding='utf-8'))
        self.assertEqual(len(sc['mean']), len(sc['features']))
        self.assertTrue(all(s > 0 for s in sc['sd']))


if __name__ == '__main__':
    unittest.main()
