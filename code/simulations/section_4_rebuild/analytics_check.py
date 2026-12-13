"""Three closed-form results, checked against the numerical model.

1. Anchored band. With inflation steady at a distance d from target, the
   target rule keeps its followers if and only if k d^2 <= eps, that is
   |d| <= sqrt(eps / k).

2. Credibility decay. Outside the band the share on the target rule falls
   geometrically: theta_T = (1 - eta)^(T-1) theta_0 after T quarters, a
   half-life of ln 2 / -ln(1 - eta) quarters.

3. Taylor principle with credibility. With shares held fixed and a share theta
   of the boundedly rational agents on the target rule (the rest on last
   inflation), a permanent rise in inflation passes through to expectations
   one for B = 1 - (1 - lambda) theta. The model has a unique stable solution
   if and only if

       phi_pi + (1 - beta B) phi_y / kappa > B.

   Below the frontier there is either no stable solution or many.

   At theta = 0 this is the usual Taylor principle. Any policy rule is stable
   once theta exceeds theta* = (1 - B*) / (1 - lambda), with
   B* = (phi_y / kappa) / (1 + beta phi_y / kappa).

Run from the project root: python code/simulations/section_4_rebuild/analytics_check.py
"""
import sys
import math
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'code' / 'models'))
from parameters import get_default_params          # noqa: E402
from solver import WindowLearner                   # noqa: E402
from stability import classify                     # noqa: E402

P = get_default_params()
PS, EPS, K, ETA, G = P['pi_star'], P['epsilon'], P['k'], P['eta'], P['gamma']
beta, kappa, phi_y = P['beta'], P['kappa'], P['phi_y']

# 1. band
band = math.sqrt(EPS / K)
print(f"1. anchored band: +/- {400 * band:.2f} points (annual rate) around the target")
for d in (0.99 * band, 1.01 * band):
    lr = WindowLearner(K, ETA, EPS, PS, None, 1.0); lr.seed(PS + d)
    for _ in range(40):
        lr.update(PS + d)
    print(f"   steady inflation {400 * d:.3f} points from target: share on target after ten years {lr.theta:.2f}")

# 2. decay
th0 = 1.0 / (1.0 + math.exp(-G * EPS))
lr = WindowLearner(K, ETA, EPS, PS, G, th0); lr.seed(PS)
worst = 0.0
for T in range(1, 41):
    lr.update(0.025)
    worst = max(worst, abs(lr.theta - (1 - ETA) ** (T - 1) * th0))
print(f"2. decay at 10 percent inflation: largest gap between the learner and (1-eta)^(T-1) theta_0 over ten years {worst:.4f};"
      f" half-life {math.log(2) / -math.log(1 - ETA):.1f} quarters")

# 3. Taylor principle
def bk_frontier(th, lam, lo=0.0, hi=3.0, tol=1e-4):
    """Smallest phi_pi with a unique stable solution (Blanchard-Kahn count)."""
    f = lambda x: classify(P, (th, 1 - th, 0.0), x, lam=lam) == 'stable'
    if f(lo):
        return 0.0
    while hi - lo > tol:
        mid = 0.5 * (lo + hi)
        lo, hi = (lo, mid) if f(mid) else (mid, hi)
    return hi


rows, worst = [], 0.0
for lam in (0.0, 0.2, 0.35, 0.5, 0.8):
    for th in (0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.50):
        B = 1 - (1 - lam) * th
        formula = max(0.0, B - (1 - beta * B) * phi_y / kappa)
        num = bk_frontier(th, lam)
        worst = max(worst, abs(formula - num))
        rows.append(dict(rational_share=lam, share_on_target=th, formula=round(formula, 3), numerical=round(num, 3)))
df = pd.DataFrame(rows)
out = ROOT / 'output' / 'simulations' / 'section_4_rebuild'
out.mkdir(parents=True, exist_ok=True)
df.to_csv(out / 'taylor_principle_check.csv', index=False)
Bs = (phi_y / kappa) / (1 + beta * phi_y / kappa)
print("3. smallest stabilizing response to inflation, formula against the Blanchard-Kahn count")
print(df[df.rational_share == 0.35].to_string(index=False))
print(f"   largest gap over {len(df)} cells: {worst:.4f}")
print(f"   any rule is stable once the share on target exceeds {(1 - Bs) / (1 - P['lambda_fire']):.3f} (baseline rational share)")
