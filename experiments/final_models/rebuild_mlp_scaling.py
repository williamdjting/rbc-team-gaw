"""Rebuild the input scaling for the Exp 39 focal-loss MLP (Exp 39 saved the weights but not the scaling), then
check it reproduces Exp 39's saved 2023 scores for one Fire Centre.
Scaling = log1p on heavy-tailed non-negative inputs, then (x - mean) / sd, fitted on all 2018-2021 quiet training rows,
exactly as in experiments/39_exp_new_fire_only_bc/run_experiment.py.
usage: python rebuild_mlp_scaling.py REPO_ROOT"""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd, torch
from torch import nn

ROOT = Path(sys.argv[1]); EXP = ROOT / 'experiments'; X32 = EXP / '32_exp_two_satellite_bc'
OUT = EXP / 'final_models/watch_list_focal_mlp'
src = open(X32 / 'jumps/run_jumps.py', encoding='utf-8').read()
J = {'__name__': 'jmp'}; sys.argv = [sys.argv[0], str(ROOT)]
exec(compile(src[:src.index('# ---- training')], 'run_jumps_defs', 'exec'), J)
SRC, REGIONS, BASE, JUMP, jump_grids, gather = J['SRC'], J['REGIONS'], J['BASE'], J['JUMP'], J['jump_grids'], J['gather']
F = BASE + JUMP

tr = []
for r in REGIONS:
    for y in range(2018, 2022):
        cells, f = jump_grids(r, y)
        d = pd.read_parquet(SRC / f'training_samples/{r}/snpp_lightning_{y}.parquet'); d = d[d.quiet_stratum == 1].copy()
        d['target_date'] = pd.to_datetime(d.target_date).astype('datetime64[ns]')
        for c, v in gather(d, cells, f).items(): d[c] = v
        tr.append(d[F])
    print('train features', r, flush=True)
X = pd.concat(tr, ignore_index=True).to_numpy(np.float64)
log = (np.nanmin(X, 0) >= 0) & (np.nanquantile(X, .999, 0) > 10)
X[:, log] = np.log1p(X[:, log]); mu = np.nanmean(X, 0); sd = np.nanstd(X, 0) + 1e-6
json.dump({'features': F, 'log1p': log.tolist(), 'mean': mu.tolist(), 'sd': sd.tolist(), 'training_rows': len(X)},
          open(OUT / 'scaling.json', 'w'), indent=1)
print('saved scaling,', len(X), 'rows', flush=True)

def prep(A):
    A = A.astype(np.float32).copy(); miss = np.isnan(A).astype(np.float32); A[:, log] = np.log1p(np.clip(A[:, log], 0, None))
    A = (A - mu) / sd; A[np.isnan(A)] = 0; return np.concatenate([A, miss], 1).astype(np.float32)
class Net(nn.Module):
    def __init__(self, k):
        super().__init__(); self.f = nn.Sequential(nn.Linear(k, 256), nn.SiLU(), nn.Dropout(.1), nn.Linear(256, 256), nn.SiLU(), nn.Dropout(.1), nn.Linear(256, 128), nn.SiLU(), nn.Linear(128, 1))
    def forward(self, x): return self.f(x).squeeze(1)
net = Net(2 * len(F)); net.load_state_dict(torch.load(OUT / 'Q_focal.pt')); net.eval()

r, y = 'cariboo', 2023
cells, f = jump_grids(r, y)
d = pd.read_parquet(SRC / f'evaluation/{y}/{r}_snpp_lightning_full_grid.parquet', columns=BASE + ['h3_cell', 'target_date'])
d['row'] = np.arange(len(d)); d = d[d.quiet_stratum == 1].reset_index(drop=True)
d = d.iloc[:500_000]
for c, v in gather(d, cells, f).items(): d[c] = v
with torch.no_grad(): s = torch.sigmoid(net(torch.from_numpy(prep(d[F].to_numpy())))).numpy()
ref = pd.read_parquet(EXP / f'39_exp_new_fire_only_bc/results/scores/{r}_{y}.parquet', columns=['row', 'Q_focal']).iloc[:500_000]
assert (ref.row.to_numpy() == d.row.to_numpy()).all()
diff = np.abs(s - ref.Q_focal.to_numpy()).max()
print('check vs Exp 39 saved scores (cariboo 2023, 500k quiet rows): max abs diff', diff, flush=True)
assert diff < 1e-4
