"""Load the two final models and score a table of hexagon-days.
`df` must already hold the input columns listed in README.md (one row per hexagon and target day).
usage (as a module):
    from load_models import forecast, watch_score
    df['fire_tomorrow'] = forecast(df)            # yes/no forecast (stacked CatBoost, threshold 0.311)
    q = df[df.quiet_stratum == 1]; q['watch'] = watch_score(q)   # rank quiet hexagons for the watch list
"""
import json
from pathlib import Path
import numpy as np, pandas as pd, torch
from torch import nn
from catboost import CatBoostClassifier

HERE = Path(__file__).resolve().parent
THRESHOLD = 0.311  # one BC-wide threshold, chosen on 2022


def _cb(name):
    m = CatBoostClassifier(); m.load_model(str(HERE / 'forecast_stacked' / f'{name}.cbm')); return m
NEXTDOOR, STACKED = _cb('nextdoor'), _cb('stacked')


def forecast(df, return_prob=False):
    """Yes/no fire tomorrow per row. The spread model scores only hexagons with no fire yesterday and a burning
    neighbour; everyone else gets nd_score = NaN, as in training."""
    d = df.copy(); d['nd_score'] = np.nan
    nd = (d.local_count_1d == 0) & (d.neighbour_count_1d > 0)
    if nd.any(): d.loc[nd, 'nd_score'] = NEXTDOOR.predict_proba(d.loc[nd, NEXTDOOR.feature_names_])[:, 1]
    p = STACKED.predict_proba(d[STACKED.feature_names_])[:, 1]
    return p if return_prob else p >= THRESHOLD


class _Net(nn.Module):
    def __init__(self, k):
        super().__init__(); self.f = nn.Sequential(nn.Linear(k, 256), nn.SiLU(), nn.Dropout(.1), nn.Linear(256, 256), nn.SiLU(),
                                                   nn.Dropout(.1), nn.Linear(256, 128), nn.SiLU(), nn.Linear(128, 1))
    def forward(self, x): return self.f(x).squeeze(1)

_S = json.load(open(HERE / 'watch_list_focal_mlp' / 'scaling.json'))
_F, _LOG = _S['features'], np.array(_S['log1p']); _MU, _SD = np.array(_S['mean']), np.array(_S['sd'])
_MLP = _Net(2 * len(_F)); _MLP.load_state_dict(torch.load(HERE / 'watch_list_focal_mlp' / 'Q_focal.pt')); _MLP.eval()


def watch_score(df):
    """Ranking score for quiet hexagons (quiet_stratum == 1). Higher = more likely a new fire; not a probability to
    threshold. Rank within each Fire Centre and day and keep the top N."""
    X = df[_F].to_numpy(np.float32).copy(); miss = np.isnan(X).astype(np.float32)
    X[:, _LOG] = np.log1p(np.clip(X[:, _LOG], 0, None)); X = (X - _MU) / _SD; X[np.isnan(X)] = 0
    X = np.concatenate([X, miss], 1).astype(np.float32)
    with torch.no_grad(): return torch.sigmoid(_MLP(torch.from_numpy(X))).numpy()
