"""What do the rational agents need to know?

Three versions of the rational minority, in the same model and with the same
parameters:

  naive      they know nothing about the others and forecast as if everybody
             were rational (the textbook forecast for the shocks now present);
  others     they know the rules of the others and the current share on each,
             but plan as if the share stayed where it is, quarter after quarter;
  switching  they also know how the share will move (the paper's model).

The second version is the first pass of the iteration that solves the third.

A. The shocks of the table by share of rational agents, for three shares.
B. The return from 10 percent inflation after T quarters there.
C. Waiting a year on a cost-push shock, by initial credibility.
D. How far the first pass is from the fixed point, run by run.
E. The closed form for the naive economy without shocks, against the solver.

Run from the project root:
    python code/simulations/section_4_rebuild/rational_knowledge.py
Writes output/simulations/section_4_rebuild/knowledge_*.csv
"""
import sys
import math
import time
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
KINDS = ('naive', 'others', 'switching')
T = 80


def imp(size, at=4, n=T):
    e = np.zeros(n); e[at] = size
    return e


def learner(theta0=REST, hist=None):
    lr = WindowLearner(P['k'], P['eta'], EPS, PS, G, theta0)
    if hist is not None:
        lr.seed(PS)
        for x in hist:
            lr.update(x)
    return lr


def loss(r, w=0.25):
    return float(((400 * (r.pi[1:] - PS)) ** 2).sum() + w * ((100 * r.y[1:]) ** 2).sum())


# ---------------------------------------------------------------- A
rows = []
for name, kw in (('cost_push', dict(eu=imp(0.005), rho_u=0.85)),
                 ('demand_up', dict(er=imp(0.02), rho_r=0.9)),
                 ('demand_down', dict(er=imp(-0.02), rho_r=0.9))):
    for lam in (0.2, 0.35, 0.6):
        p = dict(P); p['lambda_fire'] = lam
        for kind in KINDS:
            t0 = time.perf_counter()
            r = solve(p, T, theta0=REST, knowledge=kind, **kw)
            assert r.converged
            a = 400 * r.pi
            rows.append(dict(experiment=name, rational_share=lam, knowledge=kind,
                             peak=a.max(), trough=a.min(),
                             quarters_off_half_point=int((abs(a - 2.0) > 0.5).sum()),
                             lowest_share=r.theta.min(), share_after_4_years=r.theta[20],
                             output_high=100 * r.y.max(), output_low=100 * r.y.min(),
                             seconds=time.perf_counter() - t0))
A = pd.DataFrame(rows)

# ---------------------------------------------------------------- B
rows = []
H = 240
for Tq in (4, 12, 20, 40):
    for kind in KINDS:
        lr = learner(hist=[0.025] * Tq)
        s0 = lr.theta
        r = solve(dict(P), H, learner=lr, pi0=0.025, seed=False, knowledge=kind)
        assert r.converged
        gap = (r.pi - PS) * 400
        away = np.where(np.abs(gap[1:]) >= 0.5)[0]
        rows.append(dict(quarters_at_10=Tq, knowledge=kind, share_left=s0,
                         quarters_back=int(away[-1] + 2) if len(away) else 1,
                         output_cost=-r.y[1:].sum() * 100 / 4,
                         share_after_5_years=r.theta[20]))
B = pd.DataFrame(rows)

# ---------------------------------------------------------------- C
rows = []
TW = 120
for shock, rho in (('transitory', 0.0), ('persistent', 0.85)):
    for th0 in (REST, 0.5, 0.2):
        for kind in KINDS:
            res = {}
            for n in (0, 4):
                eu = np.zeros(TW); eu[1] = 0.005
                path = None if n == 0 else [0.0] * (n + 1) + [P['phi_pi']] * (TW - n - 1)
                res[n] = solve(dict(P), TW, eu=eu, rho_u=rho, learner=learner(th0),
                               phi_pi_path=path, knowledge=kind)
                assert res[n].converged
            rows.append(dict(shock=shock, share0=th0, knowledge=kind, loss_rule=loss(res[0]),
                             loss_wait=loss(res[4]),
                             wait_change_pct=100 * (loss(res[4]) / loss(res[0]) - 1),
                             peak_rule=400 * res[0].pi.max(), lowest_share_rule=res[0].theta.min()))
C = pd.DataFrame(rows)

# ---------------------------------------------------------------- D
# largest gap, in points of annual inflation, between the path with rational
# agents who plan with the share frozen and the paper's path
rows = []
for name, kw in (('cost_push', dict(eu=imp(0.005), rho_u=0.85)),
                 ('demand_up', dict(er=imp(0.02), rho_r=0.9))):
    r1 = solve(dict(P), T, theta0=REST, knowledge='others', **kw)
    r2 = solve(dict(P), T, theta0=REST, knowledge='switching', **kw)
    r0 = solve(dict(P), T, theta0=REST, knowledge='naive', **kw)
    rows.append(dict(experiment=name,
                     gap_others_points=400 * np.abs(r1.pi - r2.pi).max(),
                     gap_naive_points=400 * np.abs(r0.pi - r2.pi).max(),
                     gap_others_share=np.abs(r1.theta - r2.theta).max(),
                     gap_naive_share=np.abs(r0.theta - r2.theta).max()))
D = pd.DataFrame(rows)

# ---------------------------------------------------------------- E
# The naive economy without shocks has a closed form: with the share fixed at
# theta the inflation gap is multiplied each quarter by
#   (1 - lambda)(1 - theta) (beta (1 + sigma phi_y) + kappa sigma) / (1 + sigma phi_y + kappa sigma phi_pi).
rows = []
for th in (0.0, 0.5):
    for fpi in (0.0, 1.5):
        lr = WindowLearner(P['k'], 0.0, EPS, PS, G, th); lr.hist = [0.025] * (P['k'] + 2)
        r = solve(dict(P), 12, learner=lr, pi0=0.025, seed=False, knowledge='naive', phi_pi_path=[fpi] * 12)
        g = r.pi - PS
        rho = ((1 - P['lambda_fire']) * (1 - th) * (P['beta'] * (1 + P['sigma'] * P['phi_y']) + P['kappa'] * P['sigma'])
               / (1 + P['sigma'] * P['phi_y'] + P['kappa'] * P['sigma'] * fpi))
        rows.append(dict(share=th, phi_pi=fpi, formula=rho, simulated=g[3] / g[2],
                         gap=float(np.abs(g[2:8] / g[1:7] - rho).max())))
E = pd.DataFrame(rows)
assert E.gap.max() < 1e-8

out = ROOT / 'output' / 'simulations' / 'section_4_rebuild'
out.mkdir(parents=True, exist_ok=True)
A.to_csv(out / 'knowledge_shocks.csv', index=False)
B.to_csv(out / 'knowledge_return.csv', index=False)
C.to_csv(out / 'knowledge_wait.csv', index=False)
D.to_csv(out / 'knowledge_gap.csv', index=False)
E.to_csv(out / 'knowledge_naive_root.csv', index=False)
pd.set_option('display.width', 200)
for name, df in (('A', A), ('B', B), ('C', C), ('D', D)):
    print(f"\n{name}"); print(df.round(2).to_string(index=False))
