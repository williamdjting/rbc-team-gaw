"""The label and the no-leakage rule, tested on a tiny made-up grid (no data files needed).

The forecast for target day t may only use information up to day t-1. These tests feed Experiment 25's build()
(used for every table, including the two-satellite one) a 3-hexagon grid with hand-placed detections and lightning,
and check exactly which target day each one shows up in.
"""
import unittest

import h3
import numpy as np
import pandas as pd
import scipy.sparse as sp

from _helpers import exp25

E = exp25()
F = {n: i for i, n in enumerate(E.FEATURES)}
FIRE_DAY = 20   # days since May 1
STRIKE_DAY = 30


def index(day):
    """Row position of target day `day` in build()'s output (targets start at day E.START)."""
    return day - E.START


class FakeInputs:
    """A cell, one neighbour and one far-away cell, plus a 0.1-degree lightning grid around them."""

    def __init__(self):
        centre = h3.latlng_to_cell(52.0, -122.0, 7)
        near = next(c for c in h3.grid_ring(centre, 1))
        far = h3.latlng_to_cell(53.0, -124.0, 7)
        self.cells = pd.Index([centre, near, far])
        ll = np.array([h3.cell_to_latlng(c) for c in self.cells])
        self.geo = pd.DataFrame({'center_latitude': ll[:, 0], 'center_longitude': ll[:, 1]})
        rows, cols = [], []
        for i, c in enumerate(self.cells):
            for n in h3.grid_disk(c, 1):
                if n in self.cells:
                    rows.append(i); cols.append(self.cells.get_loc(n))
        self.disk = sp.csr_matrix((np.ones(len(rows), np.float32), (rows, cols)), shape=(3, 3))
        self.lat = np.round(np.arange(51.0, 54.01, 0.1), 2)
        self.lon = np.round(np.arange(-125.0, -120.99, 0.1), 2)
        self.daily = np.zeros((E.DAYS, len(self.lat), len(self.lon)), np.float32)
        iy, ix = np.abs(self.lat - ll[0, 0]).argmin(), np.abs(self.lon - ll[0, 1]).argmin()
        self.daily[STRIKE_DAY, iy, ix] = 5  # five strikes on the centre cell's lightning box

    def detections(self, days, cell=0):
        n = len(days)
        return pd.DataFrame({'h3_cell': [self.cells[cell]] * n, 'day': np.array(days, dtype=np.int64), 'year': [2030] * n,
                             'frp': np.full(n, 10.0), 'daynight': ['D'] * n})


class BuildTest(unittest.TestCase):
    def build(self, det):
        fake = FakeInputs()
        old_grid, old_ltg = E.grid, E.lightning_daily
        E.grid = lambda region: (fake.geo, fake.cells, fake.disk)
        E.lightning_daily = lambda year: {'lat': fake.lat, 'lon': fake.lon, 'daily': fake.daily}
        try:
            return E.build('Test', 2030, det)
        finally:
            E.grid, E.lightning_daily = old_grid, old_ltg

    def test_detection_appears_only_from_the_next_day(self):
        _, _, feats, y, rule = self.build(FakeInputs().detections([FIRE_DAY]))
        local = feats[F['local_count_1d']]
        self.assertEqual(local[0, index(FIRE_DAY)], 0, 'a fire on day d must not be an input for day d')
        self.assertEqual(local[0, index(FIRE_DAY + 1)], 1, 'it is an input for day d+1')
        self.assertTrue(y[0, index(FIRE_DAY)], 'the label for day d is the fire itself')
        self.assertFalse(rule[0, index(FIRE_DAY)])
        self.assertTrue(rule[0, index(FIRE_DAY + 1)], '"fire yesterday" rule fires the next day')

    def test_no_input_changes_before_the_fire(self):
        empty = self.build(FakeInputs().detections([]))[2]
        fire = self.build(FakeInputs().detections([FIRE_DAY]))[2]
        for name, i in F.items():
            a, b = empty[i][:, :index(FIRE_DAY) + 1], fire[i][:, :index(FIRE_DAY) + 1]
            self.assertTrue(np.array_equal(a, b, equal_nan=True), f'{name} changed on or before the fire day')

    def test_neighbour_and_quiet_flags(self):
        _, _, feats, _, _ = self.build(FakeInputs().detections([FIRE_DAY]))
        t = index(FIRE_DAY + 1)
        self.assertEqual(feats[F['neighbour_count_1d']][1, t], 1, 'the neighbour sees the fire next door')
        self.assertEqual(feats[F['neighbour_count_1d']][2, t], 0, 'the far cell does not')
        self.assertEqual(feats[F['quiet_stratum']][0, t], 0)
        self.assertEqual(feats[F['quiet_stratum']][1, t], 0, 'a burning neighbour means not quiet')
        self.assertEqual(feats[F['quiet_stratum']][2, t], 1)
        self.assertEqual(feats[F['quiet_stratum']][0, index(FIRE_DAY + 8)], 1, 'quiet again after 7 days')

    def test_lightning_is_lagged_one_day(self):
        _, _, feats, _, _ = self.build(FakeInputs().detections([]))
        ltg = feats[F['ltg_cell_1d']]
        self.assertEqual(ltg[0, index(STRIKE_DAY)], 0, 'strikes on day d are not an input for day d')
        self.assertEqual(ltg[0, index(STRIKE_DAY + 1)], 5)
        self.assertEqual(feats[F['ltg_days_since_3x3']][0, index(STRIKE_DAY + 1)], 0)


class LabelTest(unittest.TestCase):
    def test_one_day_gap_is_filled(self):
        det = np.array([[1, 0, 1, 0, 0, 1, 0]], bool)
        self.assertEqual(E.filled(det).astype(int).tolist(), [[1, 1, 1, 0, 0, 1, 0]],
                         'a 1-day gap between detections is filled; 2-day gaps and edges are not')

    def test_rolling_window_sums_past_days_only(self):
        a = np.array([[1, 0, 2, 0, 0]], np.float32)
        self.assertEqual(E.rolling(a, 3).tolist(), [[1, 1, 3, 2, 2]])


if __name__ == '__main__':
    unittest.main()
