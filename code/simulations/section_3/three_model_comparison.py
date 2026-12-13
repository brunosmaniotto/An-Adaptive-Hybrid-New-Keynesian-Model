"""Two minimal changes to the standard model, on the same shocks.

Models: (1) standard, all agents rational; (2) standard with a Phillips curve
that steepens when output is above a threshold (the mechanism in Benigno and
Eggertsson, 2023); (3) ours, rule switching with a flat Phillips curve;
(4) both changes together.

Shocks: a demand surge (natural-rate innovations) and a sequence of cost-push
shocks, alone and together. The exercise is a comparison of mechanisms, not a
fit to an episode: the kink raises the peak when demand is strong and leaves
the way down unchanged; rule switching lowers the peak and lengthens the way
down.

Run from the project root: python code/simulations/section_3/three_model_comparison.py
"""
import sys
import math
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'code' / 'models'))
from parameters import get_default_params   # noqa: E402
from solver import solve                    # noqa: E402

_P0 = get_default_params()
REST = 1.0 / (1.0 + math.exp(-_P0['gamma'] * _P0['epsilon']))   # share on the target at rest

T = 60
KINK = dict(kappa_tight=0.24, y_kink=0.01)   # slope ten times steeper above a 1 percent gap
MODELS = (("standard", dict(lambda_fire=1.0)),
          ("standard + kinked curve", dict(lambda_fire=1.0, **KINK)),
          ("rule switching", dict()),
          ("rule switching + kinked curve", dict(**KINK)))
CASES = (("demand and supply", 0.012, 0.0035, 1.1),
         ("demand only", 0.02, 0.0, 1.1),
         ("supply only", 0.0, 0.0035, 1.1),
         ("demand and supply, faster policy", 0.012, 0.0035, 1.5))


def shocks(dem, sup):
    er, eu = np.zeros(T), np.zeros(T)
    er[2], er[4] = dem, 0.5 * dem
    eu[4], eu[6], eu[8] = 0.7 * sup, 0.5 * sup, 0.6 * sup
    return er, eu


rows = []
for case, dem, sup, phi in CASES:
    er, eu = shocks(dem, sup)
    for name, kw in MODELS:
        p = get_default_params(); p.update(kw); p['phi_pi'] = phi
        r = solve(p, T, er=er, eu=eu, rho_r=0.8, rho_u=0.84, theta0=REST)
        a = 400 * r.pi
        pk = int(a.argmax())
        down = lambda lvl: next((t - pk for t in range(pk, T) if np.all(a[t:] < lvl)), None)
        rows.append(dict(case=case, phi_pi=phi, model=name, peak=round(a.max(), 1),
                         quarters_to_below_3=down(3.0), quarters_to_below_2_5=down(2.5),
                         lowest_share_on_target=None if p['lambda_fire'] == 1.0 else round(r.theta.min(), 2),
                         converged=r.converged))
df = pd.DataFrame(rows)
out = ROOT / 'output' / 'simulations' / 'section_3'
out.mkdir(parents=True, exist_ok=True)
df.to_csv(out / 'three_model_comparison.csv', index=False)
print(df.to_string(index=False))
