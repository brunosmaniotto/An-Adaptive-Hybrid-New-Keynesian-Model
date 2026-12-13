"""Sensitivity of the state to the behavioural parameters.

The four behavioural parameters are round numbers, not estimates. This script
changes one at a time and repeats two experiments of Section 4, the rise in
demand and the persistent cost-push shock, from the resting share that each
parameter set implies. Reported: peak inflation, quarters more than half a
point from the target, and the lowest share on the target rule.

Run from the project root: python code/simulations/section_3/sensitivity.py
Writes output/simulations/section_3/sensitivity.csv
"""
import sys
import math
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'code' / 'models'))
from parameters import get_default_params   # noqa: E402
from solver import solve, WindowLearner     # noqa: E402

BASE = get_default_params()
T = 100
CASES = [('baseline', {}),
         ('window of 1 quarter', dict(k=1)), ('window of 2 quarters', dict(k=2)), ('window of 6 quarters', dict(k=6)),
         ('a twentieth reconsider', dict(eta=0.05)), ('a fifth reconsider', dict(eta=0.20)),
         ('attention cost a quarter as large', dict(eps_scale=0.25)), ('attention cost four times as large', dict(eps_scale=4.0)),
         ('choice four times as sharp', dict(sharp=4.0)), ('choice ten times as sharp', dict(sharp=10.0)),
         ('last-inflation rule scored two quarters ahead', dict(score_lag=2))]


def imp(size, at=4):
    e = np.zeros(T); e[at] = size
    return e


rows = []
for name, ch in CASES:
    p = dict(BASE)
    ge = p['gamma'] * p['epsilon'] * ch.get('sharp', 1.0)     # gamma * epsilon
    p['epsilon'] = BASE['epsilon'] * ch.get('eps_scale', 1.0)
    p['gamma'] = ge / p['epsilon']
    p['k'] = ch.get('k', p['k'])
    p['eta'] = ch.get('eta', p['eta'])
    rest = 1.0 / (1.0 + math.exp(-ge))
    row = dict(case=name, band_points=round(400 * math.sqrt(p['epsilon'] / p['k']), 2), share_at_rest=round(rest, 2))
    for tag, kw in (('demand', dict(er=imp(0.02), rho_r=0.9)), ('cost', dict(eu=imp(0.005), rho_u=0.85))):
        lr = WindowLearner(p['k'], p['eta'], p['epsilon'], p['pi_star'], p['gamma'], rest,
                           score_lag=ch.get('score_lag', 1))
        r = solve(p, T, learner=lr, **kw)
        a = 400 * r.pi
        row[f'{tag}_peak'] = round(a.max(), 2)
        row[f'{tag}_quarters_off'] = int((abs(a - 2.0) > 0.5).sum())
        row[f'{tag}_lowest_share'] = round(float(r.theta.min()), 2)
        row[f'{tag}_converged'] = r.converged
    rows.append(row)
df = pd.DataFrame(rows)
out = ROOT / 'output' / 'simulations' / 'section_3'
out.mkdir(parents=True, exist_ok=True)
df.to_csv(out / 'sensitivity.csv', index=False)
pd.set_option('display.width', 250)
print(df.to_string(index=False))
