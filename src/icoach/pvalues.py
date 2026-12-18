"""One-sided bootstrap p-values reported in the paper (run from the project folder: python src/icoach/pvalues.py).
Paired: share of 20,000 paired resamples with gain <= 0. Against a published score: share of 20,000 resamples
of our test score at or below it (the published score is treated as fixed)."""
import sys, numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from icoach import fusion as FU
D, X, meta = FU.load_all(Path(__file__).resolve().parents[2])
y = meta['interview'].values.astype('float32'); g = meta['youtube_id'].values
X['vision_all'] = np.hstack([X['face'], X['scene']]); X['all_nt'] = np.hstack([X[k] for k in ['face', 'scene', 'wavlm', 'egemaps']])
S = {'face': ['face'], 'vision': ['face', 'scene', 'vision_all'], 'vision_voice': ['face', 'scene', 'wavlm', 'egemaps', 'all_nt'],
     'full': ['face', 'scene', 'wavlm', 'egemaps', 'text', 'all']}
def pboot(d, n=20000, seed=0):
    r = np.random.default_rng(seed); m = np.array([d[r.integers(0, len(d), len(d))].mean() for _ in range(n)])
    return d.mean(), (m <= 0).mean()
for pn, p in FU.protocols(meta).items():
    tv, te = p['train'] | p['val'], p['test']
    al = {k: FU.choose_alpha(X[k], y, p['train'], p['val'])[0] for k in set(sum(S.values(), []))}
    P = {k: (FU.ridge(al['face']).fit(X['face'][tv], y[tv]).predict(X['face'][te]) if len(ins) == 1
             else FU.stacking({n: X[n] for n in ins}, y, g, tv, te, al)[0]) for k, ins in S.items()}
    e = {k: np.abs(np.clip(v, 0, 1) - y[te]) for k, v in P.items()}
    print(pn, 'final 1-MAE', round(1 - e['full'].mean(), 4))
    for a, b in [('vision_voice', 'vision'), ('full', 'face')]:
        m, pv = pboot(e[b] - e[a]); print(f'  {a} vs {b}: gain {m:.4f}, p = {pv:.5f}')
    if pn == 'A_official':
        r = np.random.default_rng(1); n = len(e['full'])
        B = np.array([1 - e['full'][r.integers(0, n, n)].mean() for _ in range(20000)])
        for name, ref in [('baseline', 0.9162), ('Kaya 2017', 0.9209), ('Gan 2023', 0.9256)]:
            print(f'  vs {name} {ref}: p = {(B <= ref).mean():.5f}')
