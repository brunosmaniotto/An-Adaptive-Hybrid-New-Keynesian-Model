"""Ending a high inflation: orthodox tightening against a unit-of-account reset.

Inherited state: inflation of 10 percent a quarter, most agents on the
trend-following rule (CB 5%, BL 15%, TF 80%), as after years of accelerating
inflation. Four strategies:

  orthodox   the central bank switches to a Taylor coefficient phi_pi and
             nothing else changes;
  reset      prices are quoted in a new unit of account whose inflation is at
             target for n quarters (Brazil's URV), agents re-rank their rules
             on inflation in the new unit, then the new currency starts with
             lagged inflation at target and coefficient phi_pi;
  freeze     the same reset with n = 0, the forecasting rules untouched.

Each economy is then hit by the same cost-push shock (2 percent for four
quarters). Run from the project root:

    python code/simulations/section_4_rebuild/stabilization.py

Writes output/simulations/section_4_rebuild/stabilization.csv
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'code' / 'models'))
from parameters import get_default_params          # noqa: E402
from solver import solve, ThreeRuleLearner, innovations_for_levels  # noqa: E402
from stability import classify                      # noqa: E402

EPS = 6.25e-6
G = 2.5 / EPS
PS = 0.005
T = 60


def learner(cb, bl, eta):
    return ThreeRuleLearner(3, eta, EPS, 2 * EPS, PS, cb, bl, G)


def experiment(strategy, phi, n=0, shares=(0.05, 0.15, 0.80), pi0=0.10, lam=0.35,
               eta=0.10, shock=0.02):
    p = get_default_params()
    p['phi_pi'], p['lambda_fire'], p['eta'] = phi, lam, eta
    lr = learner(shares[0], shares[1], eta)
    start = pi0
    if strategy != 'orthodox':
        lr.seed(PS)
        for _ in range(n):
            lr.update(PS)
        start = PS
    sh0 = lr.shares()
    L = np.zeros(T); L[1:5] = shock
    with np.errstate(all='ignore'):
        r = solve(p, T, eu=innovations_for_levels(L, 0.0), rho_u=0.0, learner=lr, pi0=start)
    ann = 400 * r.pi
    # "stable": inflation is back within half a point of target for the last two
    # years. `resid` is the largest fixed-point residual in rule shares over the
    # run (0 when every extended-path solve converged).
    stable = bool(np.all(np.isfinite(ann)) and np.all(np.abs(ann[-8:] - 2) < 0.5))
    back = next((t for t in range(1, T) if np.all(np.abs(ann[t:] - 2) < 1.0)), None) if stable else None
    return dict(strategy=strategy, phi_pi=phi, transition_q=n, lam=lam, eta=eta,
                cb0=round(sh0[0], 2), tf0=round(sh0[2], 2),
                map_at_start=classify(p, sh0, phi, lam=lam),
                stable=stable,
                peak_pi_q=round(100 * r.pi[1:].max(), 1) if stable else np.nan,
                min_y=round(100 * r.y.min(), 1) if stable else np.nan,
                cum_y_40q=round(100 * r.y[1:41].sum(), 1) if stable else np.nan,
                quarters_to_target=back, resid=round(r.max_resid, 4))


def main():
    rows = []
    for phi in (1.5, 2.0, 2.5, 3.0, 3.5, 5.0):
        rows.append(experiment('orthodox', phi))
    for n in (0, 1, 2, 3, 4, 6, 8):
        rows.append(experiment('freeze' if n == 0 else 'reset', 1.5, n))
    for n in (0, 2, 4):
        rows.append(experiment('freeze' if n == 0 else 'reset', 0.8, n))
    # robustness: inherited state mostly backward-looking; no rational agents; faster learning
    for kw, tag in ((dict(shares=(0.05, 0.80, 0.15)), 'BL-dominant'),
                    (dict(lam=0.0), 'lambda=0'), (dict(lam=0.2), 'lambda=0.2'), (dict(eta=0.25), 'eta=0.25')):
        for st, phi, n in (('orthodox', 1.5, 0), ('orthodox', 3.5, 0), ('reset', 1.5, 2), ('reset', 1.5, 4)):
            d = experiment(st, phi, n, **kw); d['strategy'] += f' [{tag}]'; rows.append(d)
    df = pd.DataFrame(rows)
    out = ROOT / 'output' / 'simulations' / 'section_4_rebuild'
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / 'stabilization.csv', index=False)
    print(df.drop(columns=['lam', 'eta']).to_string(index=False))


if __name__ == '__main__':
    main()
