"""How long does an inflation scar last?

With discounted memory of rule performance (factor delta per quarter), the
target rule regains the lead n* quarters after inflation returns to target:

    n* = ln( (S_cb - S_bl) / eps ) / ln(1 / delta),

where S_cb and S_bl are the discounted loss stocks of the target rule and the
last-inflation rule when the episode ends. With a fixed window of k quarters
the scar lasts exactly k quarters whatever the size of the episode.

The script checks the formula against the learner and tabulates scar length by
delta and by the size of the episode (inflation held at a constant rate for
five years, then back at target).

Run from the project root: python code/simulations/section_4_rebuild/scar_length.py
"""
import sys
import math
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'code' / 'models'))
from solver import DiscountLearner, WindowLearner   # noqa: E402

EPS, PS = 6.25e-6, 0.005


def scar(delta, annual_rate, years=5, eta=0.10):
    lr = DiscountLearner(delta, eta, EPS, PS, None, 0.0)
    lr.seed(PS)
    x = annual_rate / 400.0
    for _ in range(4 * years):
        lr.update(x)
    lr.update(PS)                      # the quarter in which inflation returns
    S = lr.L_cb - lr.L_bl
    formula = max(0.0, math.log(S / EPS) / math.log(1 / delta)) if S > EPS else 0.0
    n = 0
    while lr.L_cb > lr.L_bl + EPS and n < 4000:
        lr.update(PS); n += 1
    m = n
    while lr.theta < 0.5 and m < 4000:
        lr.update(PS); m += 1
    return n, formula, m


rows = []
for delta in (0.80, 0.90, 0.95, 0.98):
    for rate in (4, 6, 12, 50, 400, 4000):
        n, f, m = scar(delta, rate)
        rows.append(dict(delta=delta, episode_inflation=rate, scar_quarters=n, formula=round(f, 1),
                         years_until_half_anchored=round(m / 4, 1)))
df = pd.DataFrame(rows)
out = ROOT / 'output' / 'simulations' / 'section_4_rebuild'
out.mkdir(parents=True, exist_ok=True)
df.to_csv(out / 'scar_length.csv', index=False)
print(df.pivot(index='episode_inflation', columns='delta', values='years_until_half_anchored').to_string())
print("largest gap between simulated scar and formula, quarters:", round((df.scar_quarters - df.formula).abs().max(), 2))
w = WindowLearner(3, 0.10, EPS, PS, None, 0.0); w.seed(10.0)
n = 0
while w.theta < 0.5:
    w.update(PS); n += 1
print(f"window memory k=3, after 4000 percent inflation: half anchored after {n / 4:.1f} years")
