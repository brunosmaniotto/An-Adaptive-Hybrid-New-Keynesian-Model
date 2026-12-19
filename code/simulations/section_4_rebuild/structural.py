"""One parameter of the textbook block changed at a time.

The behavioural parameters are varied in sensitivity.py and by_credibility.py.
Here the share of rational agents, the slope of the Phillips curve, the
elasticity of intertemporal substitution and the two coefficients of the policy
rule are changed one at a time, and four experiments of the paper are repeated:

  the return from 10 percent after one, three, five and ten years there
    (output lost, percent of a year's output; quarters until inflation stays
    within half a point of the target);
  the rise in demand of 8 points with persistence 0.9, from rest;
  the cost-push shock of 2 points with persistence 0.85, from rest;
  a year of waiting on that cost-push shock, with 0.92, 0.5 and 0.2 of the
    agents on the target when it arrives (change in the loss, percent).

The behavioural parameters are the baseline ones in every row, so the resting
share and the share left by a given history are the same in every row.

Each row also carries theta_star, the share on the target above which a rule
with no response to inflation gives a unique bounded solution (Proposition 1
with phi_pi = 0), and slope_limit_at_rest, the slope of the Phillips curve at
which theta_star equals the resting share with the other parameters at baseline.

Run from the project root:
    python code/simulations/section_4_rebuild/structural.py
Writes output/simulations/section_4_rebuild/structural.csv
"""
import sys
import math
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'code' / 'models'))
from parameters import get_default_params          # noqa: E402
from solver import solve, WindowLearner             # noqa: E402

P = get_default_params()
PS, EPS, G = P['pi_star'], P['epsilon'], P['gamma']
REST = 1.0 / (1.0 + math.exp(-G * EPS))

VARIANTS = (('baseline', 'baseline', None),
            ('lambda_fire', 'rational share', 0.0), ('lambda_fire', 'rational share', 0.2), ('lambda_fire', 'rational share', 0.6),
            ('kappa', 'slope', 0.01), ('kappa', 'slope', 0.05), ('kappa', 'slope', 0.1275), ('kappa', 'slope', 0.3),
            ('sigma', 'elasticity', 0.5), ('sigma', 'elasticity', 1 / 0.157),
            ('phi_pi', 'response to inflation', 1.1), ('phi_pi', 'response to inflation', 3.0),
            ('phi_y', 'response to output', 0.0), ('phi_y', 'response to output', 0.5))


def loss(r, w=0.25):
    return float(((400 * (r.pi[1:] - PS)) ** 2).sum() + w * ((100 * r.y[1:]) ** 2).sum())


def theta_star(p):
    """Proposition 1 with phi_pi = 0: (1 - beta B) phi_y / kappa > B, B = 1 - (1 - lambda) theta."""
    b_star = p['phi_y'] / (p['kappa'] + p['beta'] * p['phi_y'])
    return (1 - b_star) / (1 - p['lambda_fire'])


B_REST = 1 - (1 - P['lambda_fire']) * REST
SLOPE_LIMIT = P['phi_y'] * (1 - P['beta'] * B_REST) / B_REST
_p = dict(P); _p['kappa'] = SLOPE_LIMIT
assert abs(theta_star(_p) - REST) < 1e-12


def ret(p, quarters):
    """The return from 10 percent, as in by_credibility.py (B)."""
    lr = WindowLearner(P['k'], P['eta'], EPS, PS, G, REST); lr.seed(PS)
    for _ in range(quarters):
        lr.update(0.025)
    r = solve(p, 240, learner=lr, pi0=0.025, seed=False)
    gap = (r.pi - PS) * 400
    away = np.where(np.abs(gap[1:]) >= 0.5)[0]
    return -r.y[1:].sum() * 100 / 4, int(away[-1] + 2) if len(away) else 1, r.converged


rows = []
for key, label, value in VARIANTS:
    p = dict(P)
    if value is not None:
        p[key] = value
    row = dict(parameter=key, label=label, value=P.get(key) if value is None else value,
               theta_star=theta_star(p), slope_limit_at_rest=SLOPE_LIMIT)
    ok = True
    for q in (4, 12, 20, 40):
        cost, back, conv = ret(p, q)
        row[f'cost_{q}'] = cost; row[f'back_{q}'] = back; ok &= conv
    row['ratio_20_4'] = row['cost_20'] / row['cost_4']
    er = np.zeros(80); er[4] = 0.02
    d = solve(p, 80, er=er, rho_r=0.9, theta0=REST)
    eu = np.zeros(80); eu[4] = 0.005
    s = solve(p, 80, eu=eu, rho_u=0.85, theta0=REST)
    ok &= d.converged and s.converged
    row.update(demand_peak=400 * d.pi.max(), demand_lowest_share=d.theta.min(),
               costpush_peak=400 * s.pi.max(), costpush_lowest_share=s.theta.min())
    for th0 in (REST, 0.5, 0.2):
        res = {}
        for n in (0, 4):
            e2 = np.zeros(120); e2[1] = 0.005
            path = None if n == 0 else [0.0] * (n + 1) + [p['phi_pi']] * (120 - n - 1)
            res[n] = solve(p, 120, eu=e2, rho_u=0.85, learner=WindowLearner(P['k'], P['eta'], EPS, PS, G, th0),
                           phi_pi_path=path)
            ok &= res[n].converged
        row[f'pct_wait4_{int(round(100 * th0))}'] = 100 * (loss(res[4]) / loss(res[0]) - 1)
    row['converged'] = ok
    rows.append(row)
df = pd.DataFrame(rows)
assert df.converged.all()

out = ROOT / 'output' / 'simulations' / 'section_4_rebuild'
out.mkdir(parents=True, exist_ok=True)
df.to_csv(out / 'structural.csv', index=False)
pd.set_option('display.width', 250)
print(df.round(3).to_string(index=False))
