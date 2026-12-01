"""Experiment 40: the sealed 2024 holdout, scored once with the frozen final models (Nov 30, 2026).
Nothing is trained or tuned here. Models and thresholds were fixed before 2024 was built:
  - yes/no forecast: Exp 32 label_v1 stacked CatBoost (nextdoor.cbm -> nd_score -> stacked.cbm), one BC-wide threshold
    chosen on 2022 (0.311); main.cbm (no spread score) also scored, its pooled 2022 threshold recomputed the same way.
  - watch list: Exp 39 focal-loss MLP (Q_focal.pt + scaling rebuilt in experiments/final_models).
  - watch-list reference: Exp 32 stacked + jumps (stacked_j.cbm), as in Exp 39.
Steps:
  1. two-satellite input table for 2024 (Exp 25 build(), same as build_pair_table.py) -> data/pair_lightning_h3r7/evaluation/2024
  2. spread fire-shape inputs for 2024 (Exp 31 features(), unchanged code, years patched) -> data/spread_pair_h3r7/*_2024
  3. jump inputs for 2024 (Exp 32 jumps jump_grids()/gather(), detections patched to 2024)
  4. score every 2024 cell-day, then F1 / precision / recall by fire type, watch list, week bootstrap.
usage: python run_experiment.py REPO_ROOT"""
import sys, io, json, time, zipfile, importlib.util
from pathlib import Path
import numpy as np, pandas as pd, h3, torch
from catboost import CatBoostClassifier
from sklearn.metrics import average_precision_score

ROOT = Path(sys.argv[1]); EXP = ROOT / 'experiments'; X32 = EXP / '32_exp_two_satellite_bc'; FM = EXP / 'final_models'
HERE = EXP / '40_exp_holdout_2024_bc'; RES = HERE / 'results'; RES.mkdir(parents=True, exist_ok=True)
OUT = ROOT / 'data/pair_lightning_h3r7/evaluation/2024'; OUT.mkdir(parents=True, exist_ok=True)
YEAR, SEED = 2024, 42; t0 = time.time()
LOG = open(HERE / 'run.log', 'a', encoding='utf-8')
def say(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True); LOG.write(s + '\n'); LOG.flush()
def patched(path, reps):
    src = open(path, encoding='utf-8').read()
    for a, b in reps:
        assert a in src, (path, a); src = src.replace(a, b)
    return src
LOGREP = ("log = open(HERE / 'run.log', 'a', encoding='utf-8')", f"log = open(r'{HERE / 'run.log'}', 'a', encoding='utf-8')")

# ---------------- 1. input table
spec = importlib.util.spec_from_file_location('e25', EXP / '25_exp_snpp_lightning_2024/run_experiment.py')
E25 = importlib.util.module_from_spec(spec); spec.loader.exec_module(E25)
SLUG = {r: r.lower().replace(' ', '_') for r in E25.REGIONS}; REGIONS = list(SLUG.values())
if not all((OUT / f'{s}_snpp_lightning_full_grid.parquet').exists() for s in REGIONS):
    sn = pd.read_csv(E25.FIRMS, usecols=['acq_date', 'h3_cell', 'frp', 'daynight'])
    with zipfile.ZipFile(ROOT / 'data/raw_archives/firms_noaa20_detections_2018_2026_order_835290.zip') as z:
        n2 = pd.read_csv(io.BytesIO(z.read('fire_archive_J1V-C2_835290.csv')), usecols=['latitude', 'longitude', 'acq_date', 'frp', 'daynight'])
    n2 = n2[n2.latitude.between(47.5, 60.5) & n2.longitude.between(-140, -113.5)]
    n2['h3_cell'] = [h3.latlng_to_cell(a, b, 7) for a, b in zip(n2.latitude, n2.longitude)]
    det = pd.concat([sn.assign(sat='snpp'), n2[['acq_date', 'h3_cell', 'frp', 'daynight']].assign(sat='n20')], ignore_index=True)
    det['date'] = pd.to_datetime(det.acq_date); det = det[det.date.dt.month.between(5, 9) & (det.date.dt.year == YEAR)].copy()
    det['year'] = det.date.dt.year; det['day'] = (det.date - pd.to_datetime(det.year.astype(str) + '-05-01')).dt.days
    say('2024 detections by satellite', det.sat.value_counts().to_dict())
    for region, slug in SLUG.items():
        cells, _, features, y, baseline = E25.build(region, YEAR, det)
        t = pd.DataFrame({n: a.reshape(-1) for n, a in zip(E25.FEATURES, features)})
        t['h3_cell'] = np.repeat(cells.to_numpy(), E25.DAYS - E25.START)
        t['target_date'] = np.tile(pd.date_range(f'{YEAR}-05-08', f'{YEAR}-09-30').to_numpy(), len(cells))
        t['target_snpp_filled'] = y.ravel(); t['snpp_persistence'] = baseline.ravel()
        t.to_parquet(OUT / f'{slug}_snpp_lightning_full_grid.parquet', index=False)
        say('table', slug, len(t), 'fires', int(y.sum()))
    del det, sn, n2

# ---------------- 2. spread fire-shape inputs (Exp 31 code, unchanged except years)
FEAT = ROOT / 'data/spread_pair_h3r7'
sys.argv = [sys.argv[0], str(ROOT), 'none']
src31 = patched(EXP / '31_exp_spread_features_bc/run_experiment.py', [
    ('sn.acq_date.dt.year.between(2018, 2023)', 'sn.acq_date.dt.year.between(2024, 2024)'),
    ('n2.acq_date.dt.year.between(2018, 2023)', 'n2.acq_date.dt.year.between(2024, 2024)'),
    ('for year in range(2018, 2024):\n            def grid', 'for year in range(2024, 2025):\n            def grid'),
    ('(t.yi <= 5)', '(t.yi <= 6)'), ('UV = np.full((6,', 'UV = np.full((7,'), LOGREP])
E31 = {'__name__': 'e31_2024', '__file__': str(EXP / '31_exp_spread_features_bc/run_experiment.py')}
exec(compile(src31, 'exp31_patched', 'exec'), E31)
if not all((FEAT / f'{s}_{YEAR}.parquet').exists() for s in REGIONS): E31['features']()
BASE, SHAPE = E31['BASE'], E31['SHAPE']

# ---------------- 3. jump inputs (Exp 32 jumps code, detections patched to 2024)
sys.argv = [sys.argv[0], str(ROOT)]
srcj = patched(X32 / 'jumps/run_jumps.py', [("det.date.dt.year.between(2018, 2023)", "det.date.dt.year.between(2024, 2024)"), LOGREP])
J = {'__name__': 'jmp_2024'}
exec(compile(srcj[:srcj.index('# ---- training')], 'run_jumps_defs_2024', 'exec'), J)
JUMP, jump_grids, gather = J['JUMP'], J['jump_grids'], J['gather']

# ---------------- frozen models and thresholds
def cb(p):
    m = CatBoostClassifier(); m.load_model(str(p)); return m
V1 = X32 / 'label_v2/results_v1'
ND, MAIN, ST = cb(V1 / 'nextdoor.cbm'), cb(V1 / 'main.cbm'), cb(V1 / 'stacked.cbm')
ST_J = cb(X32 / 'jumps/results/stacked_j.cbm')
def best_thr(y, s):
    o = np.argsort(-s, kind='stable'); ys = y[o]; tp = np.cumsum(ys); fp = np.cumsum(~ys); fn = ys.sum() - tp
    return float(s[o][int(np.argmax(2 * tp / (2 * tp + fp + fn)))])
s22 = pd.concat([pd.read_parquet(X32 / f'jumps/results/scores/{r}_2022.parquet', columns=['y', 'main', 'stacked']) for r in REGIONS])
THR = {'main': best_thr(s22.y.to_numpy(bool), s22.main.to_numpy()), 'stacked': best_thr(s22.y.to_numpy(bool), s22.stacked.to_numpy())}
del s22; say('thresholds from 2022 (frozen)', THR)
assert abs(THR['stacked'] - 0.311) < 0.001
sc = json.load(open(FM / 'watch_list_focal_mlp/scaling.json')); QF = sc['features']; assert QF == BASE + JUMP
LOG1P, MU, SD = np.array(sc['log1p']), np.array(sc['mean']), np.array(sc['sd'])
class Net(torch.nn.Module):
    def __init__(self, k):
        super().__init__(); nn = torch.nn
        self.f = nn.Sequential(nn.Linear(k, 256), nn.SiLU(), nn.Dropout(.1), nn.Linear(256, 256), nn.SiLU(), nn.Dropout(.1), nn.Linear(256, 128), nn.SiLU(), nn.Linear(128, 1))
    def forward(self, x): return self.f(x).squeeze(1)
MLP = Net(2 * len(QF)); MLP.load_state_dict(torch.load(FM / 'watch_list_focal_mlp/Q_focal.pt')); MLP.eval()
def focal_score(X):
    if len(X) > 1_000_000: return np.concatenate([focal_score(X[a:a + 1_000_000]) for a in range(0, len(X), 1_000_000)])
    X = X.astype(np.float32).copy(); miss = np.isnan(X).astype(np.float32); X[:, LOG1P] = np.log1p(np.clip(X[:, LOG1P], 0, None))
    X = (X - MU) / SD; X[np.isnan(X)] = 0
    with torch.no_grad(): return torch.sigmoid(MLP(torch.from_numpy(np.concatenate([X, miss], 1).astype(np.float32)))).numpy()
def proba(m, d, F):
    s = np.empty(len(d), np.float32)
    for a in range(0, len(d), 2_000_000): s[a:a + 2_000_000] = m.predict_proba(d.iloc[a:a + 2_000_000][F])[:, 1]
    return s

# ---------------- 4. scoring
ALLR, QR = [], []
for slug in REGIONS:
    d = pd.read_parquet(OUT / f'{slug}_snpp_lightning_full_grid.parquet'); d['target_date'] = pd.to_datetime(d.target_date).astype('datetime64[ns]')
    nd = ((d.local_count_1d == 0) & (d.neighbour_count_1d > 0)).to_numpy()
    s = pd.read_parquet(FEAT / f'{slug}_{YEAR}.parquet', columns=['h3_cell', 'target_date'] + SHAPE)
    s['target_date'] = pd.to_datetime(s.target_date).astype('datetime64[ns]')
    x = d.loc[nd, BASE + ['h3_cell', 'target_date']].merge(s, on=['h3_cell', 'target_date'], how='left')
    assert len(x) == nd.sum()
    d['nd_score'] = np.nan; d.loc[nd, 'nd_score'] = ND.predict_proba(x[ND.feature_names_])[:, 1]
    p_st, p_main = proba(ST, d, ST.feature_names_), proba(MAIN, d, MAIN.feature_names_)
    y = d.target_snpp_filled.to_numpy(bool); local = (d.local_count_1d > 0).to_numpy(); quiet = (d.quiet_stratum == 1).to_numpy()
    typ = np.select([local, nd, quiet], [0, 1, 3], 2).astype(np.int8)  # 0 continuing, 1 next-door, 2 recent nearby, 3 new quiet
    day = (d.target_date - pd.Timestamp(f'{YEAR}-05-01')).dt.days.to_numpy(np.int16)
    ALLR.append(pd.DataFrame({'region': slug, 'day': day, 'y': y, 'type': typ, 'rule': d.snpp_persistence.to_numpy(bool),
                              'main': p_main, 'stacked': p_st}))
    q = d[quiet].reset_index(drop=True); cells, f = jump_grids(slug, YEAR)
    for c, v in gather(q, cells, f).items(): q[c] = v
    QR.append(pd.DataFrame({'region': slug, 'day': day[quiet], 'y': y[quiet], 'stacked': p_st[quiet],
                            'stacked_j': proba(ST_J, q, ST_J.feature_names_), 'Q_focal': focal_score(q[QF].to_numpy())}))
    say('scored', slug, len(d), 'fires', int(y.sum()), 'quiet', len(q), round(time.time() - t0), 's')
    del d, q, f
A = pd.concat(ALLR, ignore_index=True); Q = pd.concat(QR, ignore_index=True); del ALLR, QR
A.to_parquet(RES / 'scores_all_2024.parquet', index=False); Q.to_parquet(RES / 'scores_quiet_2024.parquet', index=False)

# ---------------- metrics
TYPES = ['continuing', 'next_door', 'recent_nearby', 'new_quiet']
y = A.y.to_numpy(); flags = {'rule': A.rule.to_numpy(), 'main': A.main.to_numpy() >= THR['main'], 'stacked': A.stacked.to_numpy() >= THR['stacked']}
def prf(fl, yy):
    tp, fp, fn = (fl & yy).sum(), (fl & ~yy).sum(), (~fl & yy).sum()
    return {'f1': 2 * tp / (2 * tp + fp + fn), 'precision': tp / max(tp + fp, 1), 'recall': tp / max(tp + fn, 1), 'tp': int(tp), 'fp': int(fp), 'fn': int(fn)}
R = {'year': YEAR, 'cell_days': len(A), 'fires': int(y.sum()), 'thresholds_from_2022': THR,
     'fires_by_type': {t: int((y & (A.type == i)).sum()) for i, t in enumerate(TYPES)}, 'total': {}, 'by_centre': {}}
for n, fl in flags.items():
    R['total'][n] = prf(fl, y) | {'by_type': {t: {'fires': int((y & (A.type == i)).sum()), 'caught': int((fl & y & (A.type == i)).sum()),
                                                   'flagged': int((fl & (A.type == i)).sum())} for i, t in enumerate(TYPES)}}
    R['by_centre'][n] = {r: prf(fl[(A.region == r).to_numpy()], y[(A.region == r).to_numpy()])['f1'] for r in REGIONS}
# week bootstrap of F1 differences
wk = pd.to_datetime(A.day.astype(int), unit='D', origin=pd.Timestamp(f'{YEAR}-05-01')).dt.isocalendar().week.to_numpy(); W, wi = np.unique(wk, return_inverse=True)
cnt = {n: np.stack([np.bincount(wi, (fl & y).astype(float), len(W)), np.bincount(wi, (fl & ~y).astype(float), len(W)), np.bincount(wi, (~fl & y).astype(float), len(W))]) for n, fl in flags.items()}
rng = np.random.default_rng(SEED); bs = {'stacked_minus_rule': [], 'main_minus_rule': [], 'stacked_minus_main': []}
f1c = lambda c, w: (lambda tp, fp, fn: 2 * tp / (2 * tp + fp + fn))(*(c @ w))
for _ in range(2000):
    w = np.bincount(rng.integers(0, len(W), len(W)), minlength=len(W)).astype(float)
    bs['stacked_minus_rule'].append(f1c(cnt['stacked'], w) - f1c(cnt['rule'], w)); bs['main_minus_rule'].append(f1c(cnt['main'], w) - f1c(cnt['rule'], w))
    bs['stacked_minus_main'].append(f1c(cnt['stacked'], w) - f1c(cnt['main'], w))
R['bootstrap_f1_95'] = {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in bs.items()}
# watch list on quiet cells
yq = Q.y.to_numpy(); R['quiet'] = {'cell_days': len(Q), 'new_fires': int(yq.sum()), 'base_rate': float(yq.mean())}
R['ap'], R['watch_per_centre'], R['bc_top_per_day'] = {}, {}, {}
on50 = {}
for n in ('Q_focal', 'stacked_j', 'stacked'):
    R['ap'][n] = float(average_precision_score(yq, Q[n])); rk = Q.groupby(['region', 'day'])[n].rank(ascending=False, method='first').to_numpy()
    R['watch_per_centre'][n] = {N: {'share': float(((rk <= N) & yq).sum() / yq.sum()), 'precision': float(((rk <= N) & yq).sum() / (rk <= N).sum())} for N in (25, 50, 100, 200)}
    on50[n] = rk <= 50
    rb = Q.groupby('day')[n].rank(ascending=False, method='first').to_numpy()
    R['bc_top_per_day'][n] = {k: float(((rb <= k) & yq).sum() / (rb <= k).sum()) for k in (10, 100, 1000)}
wq = pd.to_datetime(Q.day.astype(int), unit='D', origin=pd.Timestamp(f'{YEAR}-05-01')).dt.isocalendar().week.to_numpy(); Wq, wqi = np.unique(wq, return_inverse=True)
c_y = np.bincount(wqi, yq.astype(float), len(Wq))
c_f =[np.bincount(wqi, (on50[n] & yq).astype(float), len(Wq)) for n in ('Q_focal', 'stacked_j')]
b = []
for _ in range(2000):
    w = np.bincount(rng.integers(0, len(Wq), len(Wq)), minlength=len(Wq)).astype(float); b.append((c_f[0] @ w - c_f[1] @ w) / (c_y @ w))
R['bootstrap_watch50_focal_minus_ref_95'] = [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]
json.dump(R, open(RES / 'metrics.json', 'w'), indent=1, default=float)
say(json.dumps(R, indent=1, default=float)); say('done', round(time.time() - t0), 's')
