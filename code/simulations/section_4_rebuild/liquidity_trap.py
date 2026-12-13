"""A fall in the natural rate with a lower bound on the interest rate.

Optional exercise (the lower bound is off in every other script). The
interest rate cannot fall below zero and leaves zero when the policy rule
says so. Standard model against rule switching, same shock.

In the standard model the bound produces a deflationary spiral. With rule
switching there is none: most agents keep forecasting the target or last
quarter's inflation, so inflation falls little. The cost comes later: the
target rule loses followers on the way down and inflation stays below target
after the standard model has recovered.

Cases with a more persistent or larger shock do not always have a stable
solution when a third of agents are rational; the script reports convergence.

Run from the project root: python code/simulations/section_4_rebuild/liquidity_trap.py
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'code' / 'models'))
from parameters import get_default_params   # noqa: E402
from solver import solve                    # noqa: E402

T = 120
rows = []
for rho, size in ((0.90, -0.03), (0.93, -0.025), (0.95, -0.015)):
    er = np.zeros(T); er[1] = size
    for name, kw in (("standard", dict(lambda_fire=1.0)), ("rule switching", dict()),
                     ("rule switching, no rational agents", dict(lambda_fire=0.0))):
        p = get_default_params(); p.update(kw); p['zlb'] = True
        r = solve(p, T, er=er, rho_r=rho, theta0=0.92)
        a = 400 * r.pi
        rows.append(dict(persistence=rho, shock_annual=400 * size, model=name,
                         lowest_inflation=round(a.min(), 2),
                         lowest_output=round(100 * r.y.min(), 1),
                         quarters_at_zero=int((r.i[1:] <= 1e-12).sum()),
                         back_above_1_5_at=next((t for t in range(1, T) if np.all(a[t:] > 1.5)), None),
                         lowest_share_on_target=None if p['lambda_fire'] == 1.0 else round(r.theta.min(), 2),
                         converged=r.converged))
df = pd.DataFrame(rows)
out = ROOT / 'output' / 'simulations' / 'section_4_rebuild'
out.mkdir(parents=True, exist_ok=True)
df.to_csv(out / 'liquidity_trap.csv', index=False)
print(df.to_string(index=False))
