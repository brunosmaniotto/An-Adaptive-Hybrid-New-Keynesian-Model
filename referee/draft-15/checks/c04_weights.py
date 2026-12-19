"""c04. Do the policy headlines of Section 5 survive the paper's own alternative
loss weight (4 on output instead of 0.25)?

(a) Table 11 (wait grid) under weight 4: read from the authors' result file.
(b) Table 12 (what a year of waiting adds, in units of loss) under weight 4: rerun.
(c) Table 13 (waiting after an inflation) under weight 4: rerun.
(d) Table 15 (next shock by date): total loss, disinflation plus shock, by date
    and by weight, and the loss with no further shock.
Uses the authors' solver (verified against the referee's own residuals in c01).

Run from the project root:  python referee/draft-15/checks/c04_weights.py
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


def loss(r, w):
    return float(((400 * (r.pi[1:] - PS)) ** 2).sum() + w * ((100 * r.y[1:]) ** 2).sum())


# ---------------------------------------------------------------- (a)
A = pd.read_csv(ROOT / 'output/simulations/section_4_rebuild/cred_wait_grid.csv')
sw = A[A.model != 'frozen']
print("(a) Change in loss from waiting a year, percent, weight 4 on output (range over sizes 0.5 to 4)")
print(sw.groupby(['persistence', 'model', 'share0']).pct_wait4_alt.agg(['min', 'max']).round(0).to_string())

# ---------------------------------------------------------------- (b)
T = 120
rows = []
for rho in (0.0, 0.5, 0.85):
    for th0, size in ((REST, 4.0), (0.2, 0.5), (0.2, 1.0), (0.2, 2.0), (0.2, 4.0)):
        res = {}
        for n in (0, 4):
            eu = np.zeros(T); eu[1] = size / 400.0
            lr = WindowLearner(P['k'], P['eta'], EPS, PS, G, th0)
            path = None if n == 0 else [0.0] * (n + 1) + [P['phi_pi']] * (T - n - 1)
            res[n] = solve(dict(P), T, eu=eu, rho_u=rho, learner=lr, phi_pi_path=path)
            assert res[n].converged
        rows.append(dict(persistence=rho, share0=round(th0, 2), size=size,
                         extra_w025=loss(res[4], 0.25) - loss(res[0], 0.25),
                         extra_w4=loss(res[4], 4.0) - loss(res[0], 4.0)))
B = pd.DataFrame(rows)
print("\n(b) What a year of waiting adds to the loss (Table 12), by weight")
print(B.round(2).to_string(index=False))


# ---------------------------------------------------------------- (c)
def start(q):
    lr = WindowLearner(P['k'], P['eta'], EPS, PS, G, REST); lr.seed(PS)
    for _ in range(q):
        lr.update(0.025)
    return lr


TE = 200
base = solve(dict(P), TE, learner=start(20), pi0=0.025, seed=False)
rows = []
for rho, tag in ((0.0, 'transitory'), (0.5, 'half'), (0.85, 'persistent')):
    for s0 in (4, 8, 12, 16, 20, 28, 40, 80):
        res = {}
        for n in (0, 4):
            eu = np.zeros(TE); eu[s0] = 0.005
            path = None if n == 0 else [P['phi_pi']] * s0 + [0.0] * n + [P['phi_pi']] * (TE - s0 - n)
            res[n] = solve(dict(P), TE, eu=eu, rho_u=rho, learner=start(20), pi0=0.025, seed=False, phi_pi_path=path)
            assert res[n].converged
        row = dict(shock=tag, years=s0 // 4, share=round(base.theta[s0 - 1], 2))
        for w, nm in ((0.25, 'w025'), (4.0, 'w4')):
            cost = loss(res[0], w) - loss(base, w)
            row[f'cost_{nm}'] = cost
            row[f'wait_pct_{nm}'] = 100 * (loss(res[4], w) - loss(res[0], w)) / cost
        rows.append(row)
C = pd.DataFrame(rows)
print("\n(c) Waiting after an inflation (Table 13), by weight: cost of the shock and what waiting adds, percent of that cost")
print(C.round(1).to_string(index=False))

# ---------------------------------------------------------------- (d)
TF = 200
rows = []
runs = {}
for name, path in (('baseline', [1.5] * TF), ('large2y', [3.5] * 9 + [1.5] * (TF - 9))):
    r0 = solve(dict(P), TF, learner=start(40), pi0=0.025, seed=False, phi_pi_path=path)
    runs[name] = {0: r0}
    for yrs in (2, 3, 5, 8, 10, 15):
        eu = np.zeros(TF); eu[4 * yrs] = 0.005
        runs[name][yrs] = solve(dict(P), TF, eu=eu, rho_u=0.85, learner=start(40), pi0=0.025, seed=False, phi_pi_path=path)
        assert runs[name][yrs].converged
for yrs in (0, 2, 3, 5, 8, 10, 15):
    row = dict(shock_at_year='none' if yrs == 0 else yrs)
    for w, nm in ((0.25, 'w025'), (4.0, 'w4')):
        b, l = loss(runs['baseline'][yrs], w), loss(runs['large2y'][yrs], w)
        row[f'total_baseline_{nm}'] = b
        row[f'total_large_{nm}'] = l
        row[f'large_wins_{nm}'] = l < b
    rows.append(row)
D = pd.DataFrame(rows)
print("\n(d) Total loss, disinflation from ten years at 10 percent plus one persistent cost-push shock, by its date")
print(D.round(0).to_string(index=False))
out = Path(__file__).resolve().parent
B.to_csv(out / 'c04_wait_extra_by_weight.csv', index=False)
C.to_csv(out / 'c04_wait_after_by_weight.csv', index=False)
D.to_csv(out / 'c04_next_shock_totals.csv', index=False)
