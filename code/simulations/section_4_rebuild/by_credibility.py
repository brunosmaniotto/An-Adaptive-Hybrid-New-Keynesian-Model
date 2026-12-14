"""Results stated by the level of credibility, and what moves with the clock.

A. Waiting a year, by size and persistence of the cost-push shock and by the
   share on the target when it arrives. The central bank leaves inflation out
   of its rule for four (or eight) quarters and then returns to it. Reported
   for the model, for the model with the share frozen, and for the textbook
   model, in which the history does not matter and the size does not either.

B. The cost of bringing inflation back from 10 percent after T quarters there,
   for three rates of reconsideration. The cost in years moves with the rate.
   Against the share that the history leaves on the target it does not.

   A second run starts every economy from the same share on the target, with
   inflation at 10 percent, so that the rate is the only difference.

C. The policy tables of Section 5 at three rates of reconsideration.

D. Waiting a year on a rise in demand, by size, persistence and credibility.

E. When the option to wait comes back. Inflation has been at 10 percent for
   five years and the central bank brings it down with its usual rule. The
   same cost-push shock arrives s quarters after the start of the return, and
   the central bank either follows its rule or leaves inflation out of it for
   a year. What waiting adds to the loss, by s.

Run from the project root:
    python code/simulations/section_4_rebuild/by_credibility.py
Writes output/simulations/section_4_rebuild/cred_*.csv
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
T = 120
ETAS = (0.05, 0.10, 0.20)


def loss(r, w=0.25):
    return float(((400 * (r.pi[1:] - PS)) ** 2).sum() + w * ((100 * r.y[1:]) ** 2).sum())


def wait_run(size, rho, th0, n, eta=None, frozen=False, lam=None):
    p = dict(P)
    if lam is not None:
        p['lambda_fire'] = lam
    eu = np.zeros(T); eu[1] = size / 400.0
    e = 0.0 if frozen else (P['eta'] if eta is None else eta)
    lr = WindowLearner(P['k'], e, EPS, PS, G, th0)
    path = None if n == 0 else [0.0] * (n + 1) + [P['phi_pi']] * (T - n - 1)
    return solve(p, T, eu=eu, rho_u=rho, learner=lr, phi_pi_path=path)


# ---------------------------------------------------------------- A
rows = []
for rho in (0.0, 0.5, 0.85):
    for size in (0.5, 1.0, 2.0, 4.0):
        for model, th0, kw in (('switching', REST, {}), ('switching', 0.5, {}), ('switching', 0.2, {}),
                               ('frozen', REST, dict(frozen=True)), ('frozen', 0.5, dict(frozen=True)),
                               ('frozen', 0.2, dict(frozen=True)), ('textbook', REST, dict(lam=1.0))):
            res = {n: wait_run(size, rho, th0, n, **kw) for n in (0, 4, 8)}
            la = loss(res[0])
            rows.append(dict(persistence=rho, size_points=size, model=model, share0=round(th0, 2),
                             converged=all(r.converged for r in res.values()),
                             loss_rule=la, extra_wait4=loss(res[4]) - la, extra_wait8=loss(res[8]) - la,
                             pct_wait4=100 * (loss(res[4]) / la - 1), pct_wait8=100 * (loss(res[8]) / la - 1),
                             pct_wait4_alt=100 * (loss(res[4], 4.0) / loss(res[0], 4.0) - 1),
                             inflation_after_year_rule=400 * res[0].pi[5],
                             inflation_after_year_wait=400 * res[4].pi[5],
                             share_after_2_years_rule=res[0].theta[8], share_after_2_years_wait=res[4].theta[8]))
A = pd.DataFrame(rows)
assert A.converged.all()

# ---------------------------------------------------------------- B
H = 240
rows = []
for eta in ETAS:
    for Tq in (2, 4, 8, 12, 16, 20, 30, 40):
        lr = WindowLearner(P['k'], eta, EPS, PS, G, REST); lr.seed(PS)
        for _ in range(Tq):
            lr.update(0.025)
        s0 = lr.theta
        r = solve(dict(P), H, learner=lr, pi0=0.025, seed=False)
        gap = (r.pi - PS) * 400
        away = np.where(np.abs(gap[1:]) >= 0.5)[0]
        rows.append(dict(eta=eta, quarters_at_10=Tq, share_left=s0, converged=r.converged,
                         output_cost=-r.y[1:].sum() * 100 / 4,
                         quarters_back=int(away[-1] + 2) if len(away) else 1))
B = pd.DataFrame(rows)
assert B.converged.all()

rows = []
for eta in ETAS:
    for s0 in (0.8, 0.6, 0.4, 0.3, 0.2, 0.1, 0.05):
        lr = WindowLearner(P['k'], eta, EPS, PS, G, s0)
        lr.hist = [0.025] * (P['k'] + 2)
        r = solve(dict(P), H, learner=lr, pi0=0.025, seed=False)
        gap = (r.pi - PS) * 400
        away = np.where(np.abs(gap[1:]) >= 0.5)[0]
        rows.append(dict(eta=eta, share_left=s0, converged=r.converged,
                         output_cost=-r.y[1:].sum() * 100 / 4,
                         quarters_back=int(away[-1] + 2) if len(away) else 1,
                         lowest_share=r.theta.min()))
B2 = pd.DataFrame(rows)
assert B2.converged.all()

# ---------------------------------------------------------------- C
def start(eta, quarters=40):
    lr = WindowLearner(P['k'], eta, EPS, PS, G, REST); lr.seed(PS)
    for _ in range(quarters):
        lr.update(0.025)
    return lr


rows = []
for eta in ETAS:
    # waiting, two-point shock
    for shock, rho in (('transitory', 0.0), ('persistent', 0.85)):
        for th0 in (REST, 0.5, 0.2):
            res = {n: wait_run(2.0, rho, th0, n, eta=eta) for n in (0, 4)}
            rows.append(dict(eta=eta, experiment=f'wait {shock}', case=f'share {th0:.2f}',
                             converged=all(r.converged for r in res.values()),
                             value=100 * (loss(res[4]) / loss(res[0]) - 1), unit='change in loss, percent'))
    # what a sharp tightening leaves five years on, and what the next shock then costs
    for name, path in (('baseline rule', [1.5] * T), ('large for two years', [3.5] * 9 + [1.5] * (T - 9))):
        r0 = solve(dict(P), T, learner=start(eta), pi0=0.025, seed=False, phi_pi_path=path)
        eu = np.zeros(T); eu[20] = 0.005
        r1 = solve(dict(P), T, eu=eu, rho_u=0.85, learner=start(eta), pi0=0.025, seed=False, phi_pi_path=path)
        ok = r0.converged and r1.converged
        rows.append(dict(eta=eta, experiment='disinflation', case=f'{name}: share five years on',
                         converged=ok, value=r0.theta[19], unit='share'))
        rows.append(dict(eta=eta, experiment='disinflation', case=f'{name}: extra loss from the next shock',
                         converged=ok, value=loss(r1) - loss(r0), unit='loss'))
        rows.append(dict(eta=eta, experiment='disinflation', case=f'{name}: output lost',
                         converged=ok, value=-100 * r0.y[1:].sum() / 4, unit='percent of a year'))
    # taking inflation below the target
    for v in (0, 2, 4, 6, 8, 10):
        ev = np.zeros(160); ev[1] = v / 400.0
        r = solve(dict(P), 160, ev=ev, rho_v=0.9, learner=start(eta), pi0=0.025, seed=False)
        a = 400 * r.pi
        rows.append(dict(eta=eta, experiment='undershoot', case=f'extra {v}: quarters below 1.5',
                         converged=r.converged, value=int((a[1:] < 1.5).sum()), unit='quarters'))
        rows.append(dict(eta=eta, experiment='undershoot', case=f'extra {v}: share five years on',
                         converged=r.converged, value=r.theta[20], unit='share'))
        rows.append(dict(eta=eta, experiment='undershoot', case=f'extra {v}: loss',
                         converged=r.converged, value=loss(r), unit='loss'))
        rows.append(dict(eta=eta, experiment='undershoot', case=f'extra {v}: lowest inflation',
                         converged=r.converged, value=a[1:].min(), unit='percent'))
        away = np.where(abs(a[1:] - 2.0) >= 0.5)[0]
        rows.append(dict(eta=eta, experiment='undershoot', case=f'extra {v}: quarters back',
                         converged=r.converged, value=int(away[-1] + 2) if len(away) else 1, unit='quarters'))
C = pd.DataFrame(rows)

# ---------------------------------------------------------------- D
def wait_demand(size, rho, th0, n, lam=None):
    p = dict(P)
    if lam is not None:
        p['lambda_fire'] = lam
    er = np.zeros(T); er[1] = size / 400.0
    lr = WindowLearner(P['k'], P['eta'], EPS, PS, G, th0)
    path = None if n == 0 else [0.0] * (n + 1) + [P['phi_pi']] * (T - n - 1)
    return solve(p, T, er=er, rho_r=rho, learner=lr, phi_pi_path=path)


rows = []
for rho in (0.5, 0.9):
    for size in (2.0, 4.0, 8.0):
        for model, th0, lam in (('switching', REST, None), ('switching', 0.5, None), ('switching', 0.2, None),
                                ('textbook', REST, 1.0)):
            res = {n: wait_demand(size, rho, th0, n, lam) for n in (0, 4)}
            la = loss(res[0])
            rows.append(dict(persistence=rho, size_points=size, model=model, share0=round(th0, 2),
                             converged=all(r.converged for r in res.values()),
                             loss_rule=la, extra_wait4=loss(res[4]) - la,
                             pct_wait4=100 * (loss(res[4]) / la - 1),
                             pct_wait4_alt=100 * (loss(res[4], 4.0) / loss(res[0], 4.0) - 1),
                             peak_rule=400 * res[0].pi.max(), peak_wait=400 * res[4].pi.max(),
                             lowest_share_rule=res[0].theta.min(), lowest_share_wait=res[4].theta.min()))
D = pd.DataFrame(rows)

# ---------------------------------------------------------------- E
TE = 200
rows = []
base = solve(dict(P), TE, learner=start(P['eta'], 20), pi0=0.025, seed=False)
for rho, tag in ((0.0, 'transitory'), (0.5, 'half'), (0.85, 'persistent')):
    for s0 in (4, 8, 12, 16, 20, 28, 40, 60, 80):
        res = {}
        for n in (0, 4):
            eu = np.zeros(TE); eu[s0] = 0.005
            path = None if n == 0 else [P['phi_pi']] * s0 + [0.0] * n + [P['phi_pi']] * (TE - s0 - n)
            res[n] = solve(dict(P), TE, eu=eu, rho_u=rho, learner=start(P['eta'], 20), pi0=0.025,
                           seed=False, phi_pi_path=path)
        shock_cost = loss(res[0]) - loss(base)
        rows.append(dict(shock=tag, quarters_since_start=s0, converged=all(r.converged for r in res.values()),
                         share_at_arrival=base.theta[s0 - 1], inflation_at_arrival=400 * base.pi[s0 - 1],
                         cost_of_shock=shock_cost, extra_wait4=loss(res[4]) - loss(res[0]),
                         pct_of_shock_cost=100 * (loss(res[4]) - loss(res[0])) / shock_cost,
                         peak_rule=400 * res[0].pi[s0:].max(), peak_wait=400 * res[4].pi[s0:].max()))
E = pd.DataFrame(rows)

out = ROOT / 'output' / 'simulations' / 'section_4_rebuild'
out.mkdir(parents=True, exist_ok=True)
A.to_csv(out / 'cred_wait_grid.csv', index=False)
B.to_csv(out / 'cred_cost_of_return.csv', index=False)
B2.to_csv(out / 'cred_cost_by_share.csv', index=False)
D.to_csv(out / 'cred_wait_demand.csv', index=False)
E.to_csv(out / 'cred_wait_after_inflation.csv', index=False)
C.to_csv(out / 'cred_policy_by_rate.csv', index=False)
pd.set_option('display.width', 220); pd.set_option('display.max_rows', 400)
print(A[A.model != 'frozen'].round(2).to_string(index=False))
print(B.round(2).to_string(index=False))
print(B2.pivot(index='share_left', columns='eta', values='output_cost').round(2).to_string())
print(D.round(2).to_string(index=False))
print(E.round(2).to_string(index=False))
print(C.pivot_table(index=['experiment', 'case'], columns='eta', values='value', sort=False).round(2).to_string())
print('not converged:', C[~C.converged][['eta', 'experiment', 'case']].to_string(index=False) if (~C.converged).any() else 'none')
