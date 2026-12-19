"""Robustness: output expectations switch too.

The paper keeps one behavioural channel: only inflation forecasts follow the
two rules. This script repeats the main experiments in a variant in which the
boundedly rational agents use their rule for the output gap as well
(code/models/both_switch.py), and first checks that the module reproduces the
paper's solver when the variant is switched off.

It also asks what the demand result depends on. The Phillips curve and the
choice of rule contain no forecast of output, so a path of the output gap
should give the same inflation and the same share however output is forecast.
block() solves those two equations alone on a given output path, and the
script checks that this returns each version's own inflation and share. It
then finds, in each version, the smallest rise in the natural rate that takes
the share below one half and the size of the boom at that point.

Run from the project root:
    python code/simulations/section_4_rebuild/output_switching.py
Writes output/simulations/section_4_rebuild/output_switching.csv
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
from both_switch import solve_both                  # noqa: E402

P = get_default_params()
PS, EPS, G = P['pi_star'], P['epsilon'], P['gamma']
REST = 1.0 / (1.0 + math.exp(-G * EPS))
T = 100


def learner(th0=REST, hist=None, level=PS):
    lr = WindowLearner(P['k'], P['eta'], EPS, PS, G, th0)
    lr.seed(level)
    if hist is not None:
        lr.seed(PS)
        for x in hist:
            lr.update(x)
    return lr


def imp(size, at=4, n=T):
    e = np.zeros(n); e[at] = size
    return e


def loss(r, w=0.25):
    return float(((400 * (r.pi[1:] - PS)) ** 2).sum() + w * ((100 * r.y[1:]) ** 2).sum())


def block(y, start):
    """Inflation and the share from the Phillips curve and the choice of rule
    alone, given the path of the output gap from quarter `start` on (no
    cost-push shock, the economy at rest before, the target at the end)."""
    beta, kappa, lam = P['beta'], P['kappa'], P['lambda_fire']
    n = len(y)

    def shares(g):
        lr, th = learner(), np.zeros(n)
        for t in range(n):
            lr.update(PS + g[t]); th[t] = lr.theta
        return th
    g = np.zeros(n)
    for _ in range(4000):
        th = shares(g)
        b = (1 - lam) * (1 - np.concatenate(([REST], th[:-1])))      # uses the share of the quarter before
        A, rhs = np.eye(n), kappa * np.asarray(y, dtype=float)
        for t in range(start, n):
            if t + 1 < n:
                A[t, t + 1] = -beta * lam
            A[t, t - 1] = -beta * b[t]
        rhs[:start] = 0.0
        new = np.linalg.solve(A, rhs)
        step = float(np.abs(new - g).max())
        g = 0.5 * g + 0.5 * new
        if step < 1e-13:
            break
    else:
        raise RuntimeError('block() did not converge')
    return PS + g, shares(g)


def rise(omega, size, n=T):
    return solve_both(dict(P), n, learner(), omega=omega, er=imp(size / 400.0, n=n), rho_r=0.9)


# the module against the paper's solver, variant off
gap = 0.0
for kw in (dict(eu=imp(0.005), rho_u=0.85), dict(er=imp(0.02), rho_r=0.9)):
    a = solve(dict(P), T, theta0=REST, **kw)
    b = solve_both(dict(P), T, learner(), omega=0.0, **kw)
    gap = max(gap, float(np.abs(a.pi - b.pi).max()), float(np.abs(a.y - b.y).max()),
              float(np.abs(a.theta - b.theta).max()))
assert gap < 1e-9, gap

rows = []
for omega, label in ((0.0, 'inflation only'), (1.0, 'inflation and output')):
    row = dict(variant=label, check_gap=gap)
    ok = True
    for name, kw in (('cost', dict(eu=imp(0.005), rho_u=0.85)), ('up', dict(er=imp(0.02), rho_r=0.9)),
                     ('down', dict(er=imp(-0.02), rho_r=0.9))):
        r = solve_both(dict(P), T, learner(), omega=omega, **kw)
        ok &= r.converged
        a = 400 * r.pi
        row[f'{name}_peak'], row[f'{name}_trough'] = a.max(), a.min()
        row[f'{name}_lowest_share'] = r.theta.min()
        row[f'{name}_quarters_off'] = int((abs(a - 2.0) > 0.5).sum())
        row[f'{name}_output_high'], row[f'{name}_output_low'] = 100 * r.y.max(), 100 * r.y.min()
    for Tq in (4, 12, 20, 40):                   # the return from 10 percent
        r = solve_both(dict(P), 240, learner(hist=[0.025] * Tq), pi0=0.025, omega=omega)
        ok &= r.converged
        g = (r.pi - PS) * 400
        away = np.where(np.abs(g[1:]) >= 0.5)[0]
        row[f'return_{Tq}_cost'] = -r.y[1:].sum() * 100 / 4
        row[f'return_{Tq}_quarters'] = int(away[-1] + 2) if len(away) else 1
    for shock, rho in (('transitory', 0.0), ('persistent', 0.85)):      # waiting a year
        for th0 in (REST, 0.5, 0.2):
            res = {}
            for n in (0, 4):
                eu = np.zeros(120); eu[1] = 0.005
                path = None if n == 0 else [0.0] * (n + 1) + [P['phi_pi']] * (120 - n - 1)
                res[n] = solve_both(dict(P), 120, learner(th0), eu=eu, rho_u=rho, phi_pi_path=path, omega=omega)
                ok &= res[n].converged
            row[f'wait_{shock}_{int(round(100 * th0))}'] = 100 * (loss(res[4]) / loss(res[0]) - 1)
    # the smallest rise in demand (annual points of the natural rate) that takes
    # the share on the target below one half, to a hundredth of a point
    lo, hi = 0.0, 2.0
    while rise(omega, hi).theta.min() >= 0.5:
        lo, hi = hi, hi + 2.0
        assert hi <= 80
    while hi - lo > 0.01:
        mid = 0.5 * (lo + hi)
        if rise(omega, mid).theta.min() < 0.5:
            hi = mid
        else:
            lo = mid
    for tag, size in (('half', hi), ('below', lo)):       # just above and just below the threshold
        r = rise(omega, size)
        ok &= r.converged
        row[f'demand_size_{tag}'] = size
        row[f'demand_size_{tag}_peak'] = 400 * r.pi.max()
        row[f'demand_size_{tag}_output'] = 100 * r.y.max()
        row[f'demand_size_{tag}_share'] = r.theta.min()
    # a given path of output gives the same inflation and share in either version:
    # the Phillips curve and the choice of rule alone, on this version's output path
    bg_pi = bg_th = 0.0
    for size in (8.0, row['demand_size_half'], row['demand_size_below']):
        r = rise(omega, size, n=240)
        ok &= r.converged
        pi_b, th_b = block(r.y, start=4)
        bg_pi = max(bg_pi, float(np.abs(400 * (pi_b - r.pi)).max()))
        bg_th = max(bg_th, float(np.abs(th_b - r.theta).max()))
    row['block_gap_inflation'], row['block_gap_share'] = bg_pi, bg_th
    row['converged'] = ok
    rows.append(row)
df = pd.DataFrame(rows)
out = ROOT / 'output' / 'simulations' / 'section_4_rebuild'
out.mkdir(parents=True, exist_ok=True)
df.to_csv(out / 'output_switching.csv', index=False)
pd.set_option('display.width', 200)
print(df.set_index('variant').T.round(3).to_string())
