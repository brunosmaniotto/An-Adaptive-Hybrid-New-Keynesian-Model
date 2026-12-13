"""Section 4 of the rebuilt paper: the textbook model against rule switching.

Every experiment uses the baseline calibration and starts from the resting
share on the target rule unless it says otherwise. The experiments are
illustrations of a mechanism, not fits to episodes.

  small      : small random cost-push shocks. The two models nearly coincide.
  persist    : one cost-push shock of the same size with persistence 0, 0.5, 0.85.
  cred       : the same cost-push shock at high and at low initial credibility.
  demand_up, demand_down : a rise and a fall in the natural rate of the same
               size, in four models (textbook, kinked Phillips curve, rule
               switching, both).

Writes output/simulations/section_3/episodes.csv (one row per experiment and
model) and episodes_paths.npz (paths for the figure).

Run from the project root: python code/simulations/section_3/episodes.py
"""
import sys
import math
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'code' / 'models'))
from parameters import get_default_params   # noqa: E402
from solver import solve, WindowLearner                    # noqa: E402

BASE = get_default_params()
REST = 1.0 / (1.0 + math.exp(-BASE['gamma'] * BASE['epsilon']))
KINK = dict(kappa_tight=0.24, y_kink=0.01)
T = 80
rows, paths = [], {}


def run(exp, model, eu=None, er=None, rho_u=0.0, rho_r=0.0, theta0=REST, frozen=False, **kw):
    p = dict(BASE); p.update(kw)
    lr = None
    if frozen:      # nobody ever switches: the share on the target stays at theta0
        lr = WindowLearner(p['k'], 0.0, p['epsilon'], p['pi_star'], p['gamma'], theta0)
    r = solve(p, T, eu=eu, er=er, rho_u=rho_u, rho_r=rho_r, theta0=theta0, learner=lr)
    a = 400 * r.pi
    switching = p['lambda_fire'] < 1.0
    rows.append(dict(experiment=exp, model=model,
                     peak=round(a.max(), 2), trough=round(a.min(), 2),
                     quarters_above_3=int((a > 3.0).sum()),
                     quarters_below_1=int((a < 1.0).sum()),
                     quarters_off_half_point=int((abs(a - 2.0) > 0.5).sum()),
                     output_high=round(100 * r.y.max(), 2), output_low=round(100 * r.y.min(), 2),
                     lowest_share=round(r.theta.min(), 2) if switching else np.nan,
                     converged=r.converged))
    paths[f'{exp}|{model}|pi'] = a
    paths[f'{exp}|{model}|theta'] = r.theta if switching else np.full(T, np.nan)
    return r


def imp(size, at=4):
    e = np.zeros(T); e[at] = size
    return e


# small shocks
rng = np.random.default_rng(123)
e = rng.normal(0, 0.0006, T)
r_t = run('small', 'textbook', eu=e, rho_u=0.3, lambda_fire=1.0)
r_s = run('small', 'switching', eu=e, rho_u=0.3)
small = dict(correlation=round(float(np.corrcoef(r_t.pi[1:], r_s.pi[1:])[0, 1]), 3),
             sd_ratio=round(float(r_s.pi[1:].std() / r_t.pi[1:].std()), 2))

# persistence of a cost-push shock
for rho in (0.0, 0.5, 0.85):
    run(f'persist_{rho}', 'textbook', eu=imp(0.005), rho_u=rho, lambda_fire=1.0)
    run(f'persist_{rho}', 'fixed share', eu=imp(0.005), rho_u=rho, frozen=True)
    run(f'persist_{rho}', 'switching', eu=imp(0.005), rho_u=rho)

# same shock, different credibility
run('cred', 'textbook', eu=imp(0.01), rho_u=0.7, lambda_fire=1.0)
run('cred', 'switching, high credibility', eu=imp(0.01), rho_u=0.7)
run('cred', 'switching, low credibility', eu=imp(0.01), rho_u=0.7, theta0=0.2)

# demand up and down, four models
for name, sign in (('demand_up', 1.0), ('demand_down', -1.0)):
    er = imp(sign * 0.02)
    run(name, 'textbook', er=er, rho_r=0.9, lambda_fire=1.0)
    run(name, 'kinked curve', er=er, rho_r=0.9, lambda_fire=1.0, **KINK)
    run(name, 'fixed share', er=er, rho_r=0.9, frozen=True)
    run(name, 'switching', er=er, rho_r=0.9)
    run(name, 'switching and kinked curve', er=er, rho_r=0.9, **KINK)

# the same shocks by share of rational agents (0.35 is the baseline, 1 the textbook model)
rows_l = []
for lam in (0.0, 0.2, 0.35, 0.6, 0.8, 1.0):
    p = dict(BASE); p['lambda_fire'] = lam
    for name, kw in (('cost_push', dict(eu=imp(0.005), rho_u=0.85)),
                     ('demand_up', dict(er=imp(0.02), rho_r=0.9)),
                     ('demand_down', dict(er=imp(-0.02), rho_r=0.9))):
        r = solve(p, T, theta0=REST, **kw)
        assert r.converged
        a = 400 * r.pi
        rows_l.append(dict(rational_share=lam, experiment=name, peak=round(a.max(), 2), trough=round(a.min(), 2),
                           quarters_off_half_point=int((abs(a - 2.0) > 0.5).sum()),
                           lowest_share=round(r.theta.min(), 2) if lam < 1.0 else np.nan))

df = pd.DataFrame(rows)
out = ROOT / 'output' / 'simulations' / 'section_3'
out.mkdir(parents=True, exist_ok=True)
df.to_csv(out / 'episodes.csv', index=False)
pd.DataFrame([small]).to_csv(out / 'episodes_small.csv', index=False)
pd.DataFrame(rows_l).to_csv(out / 'episodes_lambda.csv', index=False)
np.savez(out / 'episodes_paths.npz', **paths)
print(df.to_string(index=False))
print(small)
print(pd.DataFrame(rows_l).to_string(index=False))
