"""What does time spent away from the target do?

Three illustrative calculations. None of them simulates an episode: each takes
a history of inflation as given and asks what the model implies from there on,
with no further shocks and the baseline policy rule.

A. Time away. Inflation has been at 10 percent, or at zero, for T quarters.
   Reported: the share still on the target rule, the quarters until inflation
   is back within half a point of target for good, and the cumulative output
   gap on the way back. In the standard model (all agents rational) the history
   is irrelevant and every entry is zero. A second version lets agents also use
   their own average of past inflation as an anchor (experience rule).

B. Cost of disinflation by credibility. Shares held fixed: cumulative output
   loss per point of inflation above target, and the persistence of inflation.

C. Rising inflation. Inflation has risen by one point (annual rate) every
   quarter for T quarters and agents may also extrapolate the trend. Reported:
   the shares that the history leaves, and the smallest policy response to
   inflation that gives a unique bounded solution with the shares fixed there
   (a count of roots, no simulation). The return itself is simulated only for
   the record: those paths go through deep deflation and whether the iteration
   converges on them is not reliable, so the paper does not use them.

Run from the project root: python code/simulations/section_4_rebuild/time_away.py
"""
import sys
import math
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'code' / 'models'))
from parameters import get_default_params                       # noqa: E402
from solver import (solve, WindowLearner, ExperienceLearner,    # noqa: E402
                    ThreeRuleLearner)
from stability import classify                                  # noqa: E402

P = get_default_params()
PS, EPS, G = P['pi_star'], P['epsilon'], P['gamma']
TH0 = 1.0 / (1.0 + math.exp(-G * EPS))      # share on target when nothing happens
H = 240


def make(kind, eta=None):
    eta = P['eta'] if eta is None else eta
    if kind == 'baseline':
        return WindowLearner(P['k'], eta, EPS, PS, G, TH0)
    if kind == 'fixed':          # nobody switches: the share stays at its resting value
        return WindowLearner(P['k'], 0.0, EPS, PS, G, TH0)
    if kind == 'experience':
        return ExperienceLearner(P['k'], eta, EPS, EPS, PS, 0.98, 0.01, 0.03, None, G)
    if kind == 'trend':
        return ThreeRuleLearner(P['k'], eta, EPS, 2 * EPS, PS, 0.98, 0.01, G)
    raise ValueError(kind)


def after(history, kind, params=None, eta=None):
    """Feed the history (quarterly decimals) to an anchored learner, then let the
    model run with no shocks."""
    p = dict(P if params is None else params)
    lr = make(kind, eta)
    lr.seed(PS)
    for x in history:
        lr.update(x)
    shares = lr.shares()
    res = solve(p, H, learner=lr, pi0=history[-1] if len(history) else PS, seed=False)
    gap = (res.pi - PS) * 400
    away = np.where(np.abs(gap[1:]) >= 0.5)[0]
    back = int(away[-1] + 2) if len(away) else 1
    return dict(shares=shares, back=back, cum_y=res.y[1:].sum() * 100 / 4,
                converged=res.converged, peak=res.pi.max() * 400,
                trough=res.y[1:].min() * 100, low=res.pi.min() * 400)


out = ROOT / 'output' / 'simulations' / 'section_4_rebuild'
out.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------- A
rows = []
for level in (10.0, 0.0):
    for T in (1, 2, 4, 8, 12, 20, 40, 80):
        hist = [level / 400.0] * T
        row = dict(inflation=level, quarters_away=T)
        for kind in ('baseline', 'experience'):
            r = after(hist, kind)
            row[f'{kind}_share_on_target'] = round(r['shares'][0], 2)
            row[f'{kind}_quarters_back'] = r['back']
            row[f'{kind}_cum_output'] = round(r['cum_y'], 2)
            assert r['converged']
        r = after(hist, 'fixed')
        assert r['converged']
        row['fixed_quarters_back'] = r['back']
        row['fixed_cum_output'] = round(r['cum_y'], 3)
        std = dict(P); std['lambda_fire'] = 1.0
        r = after(hist, 'baseline', std)
        row['standard_quarters_back'] = r['back']
        row['standard_cum_output'] = round(r['cum_y'], 2)
        rows.append(row)
A = pd.DataFrame(rows)
A.to_csv(out / 'time_away.csv', index=False)
print("A. After T quarters at the given inflation rate (annual percent); no further shocks")
print(A.to_string(index=False))

# ---------------------------------------------------------------- B
rows = []
for th in (TH0, 0.8, 0.6, 0.4, 0.2, 0.1, 0.0):
    lr = WindowLearner(P['k'], 0.0, EPS, PS, G, th)      # eta = 0: shares fixed
    lr.seed(0.025)
    res = solve(dict(P), 400, learner=lr, pi0=0.025, seed=False)
    gap = (res.pi - PS) * 400
    half = next(t for t in range(400) if gap[t] <= gap[0] / 2)
    rows.append(dict(share_on_target=round(th, 2),
                     output_cost_per_point=round(-res.y[1:].sum() * 100 / 4 / gap[0], 3),
                     persistence=round(gap[8] / gap[7], 2) if gap[7] > 1e-10 else 0.0,
                     half_life_quarters=half))
B = pd.DataFrame(rows)
B.to_csv(out / 'disinflation_cost_by_credibility.csv', index=False)
print("\nB. Shares held fixed: cumulative output loss (percent of annual output) per point of inflation")
print(B.to_string(index=False))

# ---------------------------------------------------------------- C
FGRID = np.round(np.arange(0.0, 8.001, 0.05), 2)     # the grid of the stability map
GRID = (1.1, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0)


def fixed_share_frontier(shares):
    """Smallest coefficient on inflation from which every larger one on the grid
    gives a unique bounded solution with the shares held fixed."""
    ok = [classify(P, shares, x) == 'stable' for x in FGRID]
    if all(ok):
        return 0.0
    last_bad = max(i for i, c in enumerate(ok) if not c)
    return np.inf if last_bad == len(FGRID) - 1 else float(FGRID[last_bad + 1])


rows = []
for T in (4, 8, 12, 14, 16, 18, 20, 30, 40):
    hist = [PS + 0.0025 * (j + 1) for j in range(T)]
    lr = make('trend'); lr.seed(PS)
    for x in hist:
        lr.update(x)
    cb, bl, tf = lr.shares()
    need_fixed = fixed_share_frontier((cb, bl, tf))
    # for the record only: the smallest response on a coarse grid under which the
    # solver converges on a path back, and how low inflation goes along it
    need, r_need = None, None
    for phi in GRID:
        p = dict(P); p['phi_pi'] = phi
        r = after(hist, 'trend', p)
        if r['converged'] and r['back'] < H - 1:
            need, r_need = phi, r
            break
    rows.append(dict(quarters_rising=T, inflation_reached=2 + T, target=round(cb, 2),
                     last=round(bl, 2), trend=round(tf, 2),
                     response_needed_fixed_shares=round(need_fixed, 2),
                     baseline_rule_fixed_shares=classify(P, (cb, bl, tf), P['phi_pi']),
                     simulated_response_needed=need,
                     simulated_quarters_back=r_need['back'] if r_need else None,
                     simulated_output_trough=round(r_need['trough'], 1) if r_need else None,
                     simulated_lowest_inflation=round(r_need['low'], 1) if r_need else None))
C = pd.DataFrame(rows)
C.to_csv(out / 'rising_inflation.csv', index=False)
print("\nC. After inflation rose one point a quarter for T quarters (agents may extrapolate the trend)")
print(C.to_string(index=False))
