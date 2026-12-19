"""c06. "Whether they also foresee the switching matters little."

The paper supports this with the experiments of Section 4 (gap at most 0.04
points). Here the second version ('others': plan with the share frozen, replan
every quarter) is set beside the baseline ('switching') in the policy
experiments of Section 5, where the share moves most, and for other shares of
rational agents and sizes of shock.

Run from the project root:  python referee/draft-15/checks/c06_knowledge.py
"""
import sys
import math
from pathlib import Path
import numpy as np
import pandas as pd
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'code' / 'models'))
from parameters import get_default_params          # noqa: E402
from solver import solve, WindowLearner            # noqa: E402

P = get_default_params()
PS, EPS, G = P['pi_star'], P['epsilon'], P['gamma']
REST = 1.0 / (1.0 + math.exp(-G * EPS))
pd.set_option('display.width', 220)


def loss(r, w=0.25):
    return float(((400 * (r.pi[1:] - PS)) ** 2).sum() + w * ((100 * r.y[1:]) ** 2).sum())


def start(q, eta=None):
    lr = WindowLearner(P['k'], P['eta'] if eta is None else eta, EPS, PS, G, REST); lr.seed(PS)
    for _ in range(q):
        lr.update(0.025)
    return lr


def pair(label, T, mk, lam=None, **kw):
    p = dict(P)
    if lam is not None:
        p['lambda_fire'] = lam
    out = {}
    for kn in ('others', 'switching'):
        out[kn] = solve(p, T, learner=mk(), knowledge=kn, **kw)
    a, b = out['others'], out['switching']
    g = 400 * (a.pi - PS); h = 400 * (b.pi - PS)
    def back(x):
        away = np.where(np.abs(x[1:]) >= 0.5)[0]
        return int(away[-1] + 2) if len(away) else 1
    return dict(experiment=label, conv=a.converged and b.converged,
                gap_pi=np.abs(g - h).max(), gap_share=np.abs(a.theta - b.theta).max(),
                loss_others=loss(a), loss_switching=loss(b),
                back_others=back(g), back_switching=back(h),
                low_others=400 * a.pi[1:].min(), low_switching=400 * b.pi[1:].min(),
                peak_others=400 * a.pi[1:].max(), peak_switching=400 * b.pi[1:].max(),
                share20_others=a.theta[20], share20_switching=b.theta[20])


rows = []
T = 160
# disinflation from ten years at 10 percent, by policy
for name, path in (('disinflation, baseline rule', [1.5] * T), ('disinflation, large 3.5', [3.5] * T),
                   ('disinflation, large two years', [3.5] * 9 + [1.5] * (T - 9))):
    rows.append(pair(name, T, lambda: start(40), pi0=0.025, seed=False, phi_pi_path=path))
# extra tightening (Table 16)
for v in (2, 4, 5, 6, 8):
    ev = np.zeros(T); ev[1] = v / 400.0
    rows.append(pair(f'disinflation, extra {v} points', T, lambda: start(40), pi0=0.025, seed=False, ev=ev, rho_v=0.9))
# waiting (Tables 10, 11)
for th0 in (REST, 0.2):
    for rho in (0.0, 0.5, 0.85):
        for n in (0, 4, 8):
            eu = np.zeros(120); eu[1] = 0.005
            path = None if n == 0 else [0.0] * (n + 1) + [1.5] * (120 - n - 1)
            rows.append(pair(f'cost-push 2pt rho {rho}, share {th0:.2f}, wait {n}', 120,
                             lambda: WindowLearner(P['k'], P['eta'], EPS, PS, G, th0), eu=eu, rho_u=rho, phi_pi_path=path))
# larger shocks and other rational shares
for lam in (0.2, 0.35, 0.6, 0.8):
    for size in (2.0, 4.0):
        eu = np.zeros(120); eu[1] = size / 400.0
        rows.append(pair(f'cost-push {size}pt rho 0.85, lambda {lam}', 120,
                         lambda: WindowLearner(P['k'], P['eta'], EPS, PS, G, REST), lam=lam, eu=eu, rho_u=0.85))
    er = np.zeros(120); er[1] = 0.02
    rows.append(pair(f'demand 8pt rho 0.9, lambda {lam}', 120,
                     lambda: WindowLearner(P['k'], P['eta'], EPS, PS, G, REST), lam=lam, er=er, rho_r=0.9))
# faster reconsideration: the share moves more within a plan
for eta in (0.2, 0.4):
    er = np.zeros(120); er[1] = 0.02
    rows.append(pair(f'demand 8pt, eta {eta}', 120, lambda: WindowLearner(P['k'], eta, EPS, PS, G, REST), er=er, rho_r=0.9))
    rows.append(pair(f'disinflation, baseline rule, eta {eta}', T, lambda: start(40, eta), pi0=0.025, seed=False))
    ev = np.zeros(T); ev[1] = 6 / 400.0
    rows.append(pair(f'disinflation, extra 6, eta {eta}', T, lambda: start(40, eta), pi0=0.025, seed=False, ev=ev, rho_v=0.9))
df = pd.DataFrame(rows)
df.to_csv(Path(__file__).resolve().parent / 'c06_knowledge.csv', index=False)
print(df.round(2).to_string(index=False))
# waiting percentages by version
w = df[df.experiment.str.contains('wait')].copy()
w['key'] = w.experiment.str.replace(r', wait \d', '', regex=True)
w['n'] = w.experiment.str.extract(r'wait (\d)').astype(int)
for key, g in w.groupby('key', sort=False):
    g = g.set_index('n')
    print(key, ' wait 4: others %+.0f%%, switching %+.0f%%;  wait 8: others %+.0f%%, switching %+.0f%%' % (
        100 * (g.loss_others[4] / g.loss_others[0] - 1), 100 * (g.loss_switching[4] / g.loss_switching[0] - 1),
        100 * (g.loss_others[8] / g.loss_others[0] - 1), 100 * (g.loss_switching[8] / g.loss_switching[0] - 1)))
