"""Reported headline numbers can be recomputed from saved scores.

These tests need the locally generated data and score files (data/ and experiments/**/scores are git-ignored
because of their size). Without them the tests are skipped, not failed.
"""
import json
import unittest

import numpy as np
import pandas as pd

from _helpers import EXP, ROOT

X32 = EXP / '32_exp_two_satellite_bc'
X40 = EXP / '40_exp_holdout_2024_bc/results'
REGIONS = ['cariboo', 'coastal', 'kamloops', 'northwest', 'prince_george', 'southeast']
JUMPS = X32 / 'jumps/results/scores'


def f1(flag, y):
    tp, fp, fn = (flag & y).sum(), (flag & ~y).sum(), (~flag & y).sum()
    return 2 * tp / (2 * tp + fp + fn)


def best_threshold(y, s):
    o = np.argsort(-s, kind='stable'); ys = y[o]; tp = np.cumsum(ys); fp = np.cumsum(~ys); fn = ys.sum() - tp
    return float(s[o][int(np.argmax(2 * tp / (2 * tp + fp + fn)))])


@unittest.skipUnless((JUMPS / 'cariboo_2022.parquet').exists(), 'saved 2022/2023 scores not present')
class Results2023Test(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.s = {y: pd.concat([pd.read_parquet(JUMPS / f'{r}_{y}.parquet', columns=['y', 'stacked', 'rule'])
                               for r in REGIONS]) for y in (2022, 2023)}

    def test_threshold_is_chosen_on_2022(self):
        t = best_threshold(self.s[2022].y.to_numpy(bool), self.s[2022].stacked.to_numpy())
        self.assertAlmostEqual(t, 0.311, places=3)

    def test_2023_f1(self):
        d = self.s[2023]; y = d.y.to_numpy(bool)
        self.assertAlmostEqual(f1(d.rule.to_numpy(bool), y), 0.626, places=3)
        self.assertAlmostEqual(f1(d.stacked.to_numpy() >= 0.3111412525177002, y), 0.631, places=3)


@unittest.skipUnless((X40 / 'scores_all_2024.parquet').exists(), 'saved 2024 scores not present')
class Holdout2024Test(unittest.TestCase):
    def test_2024_f1_matches_report(self):
        a = pd.read_parquet(X40 / 'scores_all_2024.parquet', columns=['y', 'rule', 'stacked'])
        y = a.y.to_numpy(bool); m = json.loads((X40 / 'metrics.json').read_text(encoding='utf-8'))
        self.assertAlmostEqual(f1(a.rule.to_numpy(), y), 0.598, places=3)
        self.assertAlmostEqual(f1(a.stacked.to_numpy() >= m['thresholds_from_2022']['stacked'], y), 0.602, places=3)
        self.assertEqual(int(y.sum()), m['fires'])

    def test_2024_watch_list_matches_report(self):
        q = pd.read_parquet(X40 / 'scores_quiet_2024.parquet', columns=['region', 'day', 'y', 'Q_focal'])
        rk = q.groupby(['region', 'day']).Q_focal.rank(ascending=False, method='first').to_numpy()
        y = q.y.to_numpy(bool)
        self.assertAlmostEqual(((rk <= 50) & y).sum() / y.sum(), 0.141, places=3)


@unittest.skipUnless((ROOT / 'data/pair_lightning_h3r7/evaluation/2024/cariboo_snpp_lightning_full_grid.parquet').exists(),
                     '2024 input table not present')
class TableLeakageTest(unittest.TestCase):
    def test_yesterday_input_matches_yesterday_label(self):
        """On the real 2024 table: a detection counted in the input for day t must be a fire in the label of day t-1."""
        d = pd.read_parquet(ROOT / 'data/pair_lightning_h3r7/evaluation/2024/cariboo_snpp_lightning_full_grid.parquet',
                            columns=['h3_cell', 'target_date', 'local_count_1d', 'target_snpp_filled', 'snpp_persistence'])
        d = d.sort_values(['h3_cell', 'target_date'])
        prev_label = d.groupby('h3_cell').target_snpp_filled.shift(1)
        burnt_yesterday = (d.local_count_1d > 0) & prev_label.notna()
        self.assertTrue(prev_label[burnt_yesterday].astype(bool).all())
        self.assertTrue(((d.local_count_1d > 0) == d.snpp_persistence).all(), 'the rule is exactly "detected yesterday"')


if __name__ == '__main__':
    unittest.main()
