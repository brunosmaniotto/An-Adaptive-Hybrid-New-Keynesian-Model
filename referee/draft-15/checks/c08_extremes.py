"""c08. Attempts to break the numerics: horizon, rational share of 0 and 1, other
parameter values, larger shocks, and whether the headline ratios move.

(a) Horizon of the terminal condition: 80, 160, 320, 640 quarters, for the return
    from ten years at 10 percent and the rise in demand.
(b) lambda = 1 against the closed-form textbook response; lambda = 0.
(c) The "22 times" of the abstract (cost after five years over cost after one)
    by reconsideration rate, rational share, window, attention cost, slope of the
    Phillips curve, and elasticity of substitution.
(d) Cost of the return from five years at 10 percent, and the lowest share after
    the 8-point rise in demand, for other kappa and sigma (the paper varies the
    behavioural parameters only).
(e) Convergence record over a grid of larger shocks.

Run from the project root:  python referee/draft-15/checks/c08_extremes.py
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


def mk(q=0, eta=None, k=None, eps=None, th0=REST):
    eps = EPS if eps is None else eps
    lr = WindowLearner(P['k'] if k is None else k, P['eta'] if eta is None else eta, eps, PS, G * EPS / eps, th0)
    lr.seed(PS)
    for _ in range(q):
        lr.update(0.025)
    return lr


def ret(q, p=None, H=160, T=240, **kw):
    r = solve(dict(P if p is None else p), T, learner=mk(q, **kw), pi0=0.025, seed=False, horizon=H)
    g = 400 * (r.pi - PS)
    away = np.where(np.abs(g[1:]) >= 0.5)[0]
    return -r.y[1:].sum() * 100 / 4, (int(away[-1] + 2) if len(away) else 1), r.converged


print("(a) horizon")
for H in (80, 160, 320, 640):
    c, b, ok = ret(40, H=H, T=200)
    er = np.zeros(120); er[1] = 0.02
    r = solve(dict(P), 120, er=er, rho_r=0.9, learner=mk(), horizon=H)
    print(f"  H={H}: return after 10 years: cost {c:.4f}, back {b}, conv {ok};  demand: peak {400*r.pi.max():.4f}, lowest share {r.theta.min():.4f}, conv {r.converged}")

print("(b) lambda = 1 against the closed form; lambda = 0")
p1 = dict(P); p1['lambda_fire'] = 1.0
rho = 0.85
eu = np.zeros(60); eu[1] = 0.005
r = solve(p1, 60, eu=eu, rho_u=rho, learner=mk())
b_, k_, s_, fp, fy = P['beta'], P['kappa'], P['sigma'], P['phi_pi'], P['phi_y']
# undetermined coefficients: pi = a u, y = c u
den = (1 - b_ * rho) * (1 - rho + s_ * fy) + k_ * s_ * (fp - rho)
a = (1 - rho + s_ * fy) / den
c = -s_ * (fp - rho) / den
u = 0.005 * rho ** np.arange(59)
print(f"  max |pi - closed form| = {400*np.max(np.abs(r.pi[1:] - PS - a*u)):.2e} points, |y - closed form| = {100*np.max(np.abs(r.y[1:] - c*u)):.2e} percent")
p0 = dict(P); p0['lambda_fire'] = 0.0
for q in (4, 20, 40):
    c_, b, ok = ret(q, p0)
    print(f"  lambda=0: return after {q} quarters at 10 percent: cost {c_:.3f}, back {b}, conv {ok}")

print("(c) ratio of the cost after five years to the cost after one (abstract: 22)")
rows = []
variants = [('baseline', {}, {}), ('eta 0.05', dict(eta=0.05), {}), ('eta 0.20', dict(eta=0.20), {}),
            ('window 1', dict(k=1), {}), ('window 6', dict(k=6), {}),
            ('cost x 1/4', dict(eps=EPS / 4), {}), ('cost x 4', dict(eps=EPS * 4), {}),
            ('lambda 0', {}, dict(lambda_fire=0.0)), ('lambda 0.2', {}, dict(lambda_fire=0.2)), ('lambda 0.6', {}, dict(lambda_fire=0.6)),
            ('kappa 0.05', {}, dict(kappa=0.05)), ('kappa 0.1275', {}, dict(kappa=0.1275)), ('kappa 0.3', {}, dict(kappa=0.3)),
            ('sigma 0.5', {}, dict(sigma=0.5)), ('sigma 6.37 (Woodford)', {}, dict(sigma=1 / 0.157)),
            ('phi_pi 1.1', {}, dict(phi_pi=1.1)), ('phi_pi 3', {}, dict(phi_pi=3.0)), ('phi_y 0', {}, dict(phi_y=0.0)), ('phi_y 0.5', {}, dict(phi_y=0.5))]
for name, lk, pk in variants:
    p = dict(P); p.update(pk)
    c1, b1, ok1 = ret(4, p, **lk)
    c5, b5, ok5 = ret(20, p, **lk)
    c10, b10, ok10 = ret(40, p, **lk)
    er = np.zeros(120); er[1] = 0.02
    r = solve(p, 120, er=er, rho_r=0.9, learner=mk(**lk))
    eu = np.zeros(120); eu[1] = 0.005
    rc = solve(p, 120, eu=eu, rho_u=0.85, learner=mk(**lk))
    rows.append(dict(variant=name, cost_1y=c1, cost_5y=c5, cost_10y=c10, ratio_5_1=c5 / c1 if abs(c1) > 1e-9 else np.nan,
                     per_point_5y=c5 / 8, back_5y=b5, demand_peak=400 * r.pi.max(), demand_low_share=r.theta.min(),
                     demand_y_peak=100 * r.y.max(), costpush_peak=400 * rc.pi.max(), costpush_low_share=rc.theta.min(),
                     conv=ok1 and ok5 and ok10 and r.converged and rc.converged))
df = pd.DataFrame(rows)
print(df.round(3).to_string(index=False))
df.to_csv(Path(__file__).resolve().parent / 'c08_extremes.csv', index=False)

print("(e) convergence on larger shocks, baseline parameters")
bad = []
n = 0
for size in (4, 8, 12, 16):
    for rho in (0.5, 0.85, 0.95):
        for th0 in (REST, 0.5, 0.2, 0.05):
            eu = np.zeros(160); eu[1] = size / 400.0
            r = solve(dict(P), 160, eu=eu, rho_u=rho, learner=mk(th0=th0))
            n += 1
            if not r.converged:
                bad.append(('cost-push', size, rho, th0))
    for rho in (0.5, 0.9):
        for sgn in (1, -1):
            er = np.zeros(160); er[1] = sgn * size / 400.0
            r = solve(dict(P), 160, er=er, rho_r=rho, learner=mk())
            n += 1
            if not r.converged:
                bad.append(('demand', sgn * size, rho, REST))
print(f"  {n} runs, not converged: {bad if bad else 'none'}")
