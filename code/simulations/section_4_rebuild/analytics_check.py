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

# 4. the same condition on random parameter draws (all structural and policy
#    parameters drawn at once; fixed seed)
import numpy as np                                   # noqa: E402
rng = np.random.default_rng(0)
n_draws = n_checked = n_wrong = n_none = n_many = 0
for _ in range(40000):
    Q = dict(beta=rng.uniform(0.95, 0.999), kappa=10 ** rng.uniform(-2.5, -0.3),
             sigma=rng.uniform(0.2, 5.0), phi_y=rng.uniform(0.0, 1.0))
    lam, th, phi = rng.uniform(0.01, 0.99), rng.uniform(0, 1), rng.uniform(0.0, 3.0)
    B = 1 - (1 - lam) * th
    margin = phi + (1 - Q['beta'] * B) * Q['phi_y'] / Q['kappa'] - B
    n_draws += 1
    if abs(margin) < 1e-3:          # too close to the frontier to classify numerically
        continue
    n_checked += 1
    kind = classify(Q, (th, 1 - th, 0.0), phi, phi_y=Q['phi_y'], lam=lam)
    stable = kind == 'stable'
    n_wrong += int(stable != (margin > 0))
    n_none += int(kind == 'explosive')
    n_many += int(kind == 'indeterminate')

# 4b. the two cases of the reversed inequality at the calibration, under a
#     rule with no response to inflation: no bounded solution at the lowest
#     shares, infinitely many between those and the bound
kinds = [classify(P, (x, 1 - x, 0.0), 0.0) for x in np.linspace(0.0, 1.0, 10001)]
grid_th = np.linspace(0.0, 1.0, 10001)
none_below = float(grid_th[next(i for i, kd in enumerate(kinds) if kd != 'explosive')])
many_below = float(grid_th[next(i for i, kd in enumerate(kinds) if kd == 'stable')])
assert kinds[0] == 'explosive' and all(kd == 'indeterminate' for x, kd in zip(grid_th, kinds) if none_below <= x < many_below)
assert all(kd == 'stable' for x, kd in zip(grid_th, kinds) if x >= many_below)
noy_all_many = all(classify(P, (x, 1 - x, 0.0), 0.0, phi_y=0.0) == 'indeterminate' for x in grid_th)
print(f"4b. no response to inflation: no bounded solution below a share of {none_below:.4f}, many up to {many_below:.4f};"
      f" without a response to output either, many at every share: {noy_all_many}")
# 5. the solver at lambda = 1 against the closed form of the textbook model
#    after a cost-push shock: inflation gap = A u_t with
#    A = 1 / (1 - beta rho + kappa sigma (phi_pi - rho) / (1 - rho + sigma phi_y))
from solver import solve                             # noqa: E402
textbook_gap = 0.0
for rho in (0.0, 0.5, 0.85):
    p1 = dict(P); p1['lambda_fire'] = 1.0
    eu = np.zeros(60); eu[1] = 0.005
    r = solve(p1, 60, eu=eu, rho_u=rho)
    A = 1.0 / (1 - P['beta'] * rho + P['kappa'] * P['sigma'] * (P['phi_pi'] - rho)
               / (1 - rho + P['sigma'] * P['phi_y']))
    exact = P['pi_star'] + A * r.u
    textbook_gap = max(textbook_gap, float(np.abs(400 * (r.pi[1:] - exact[1:])).max()))
print(f"5. solver at lambda = 1 against the closed form: largest gap {textbook_gap:.2e} points of annual inflation")
assert textbook_gap < 1e-6

# 6. the band with the smooth choice rule: share on the target when inflation
#    stays d points from the target for good, 1 / (1 + exp(gamma (k d^2 - eps)))
smooth = pd.DataFrame([dict(distance_points=d,
                            share=round(1.0 / (1.0 + math.exp(P['gamma'] * (P['k'] * (d / 400.0) ** 2 - EPS))), 2))
                       for d in (0.0, 0.25, 0.4, 0.5, round(400 * band, 2), 0.7, 1.0)])
smooth.to_csv(out / 'band_smooth.csv', index=False)
print("6. share on the target at a steady distance from it (smooth choice):")
print(smooth.to_string(index=False))

# 7. the share responds to inflation only at second order around the steady
#    state, because rules are compared on squared errors. Halving a small shock
#    should divide the largest movement of the share by four and the gap
#    between the full model and the model with the share fixed at rest by eight.
rows = []
for phi in (0.0, 0.5, 1.5):
    for kind in ('cost-push', 'demand'):
        prev = None
        for pts in (0.4, 0.2, 0.1, 0.05, 0.025, 0.0125):
            p7 = dict(P); p7['phi_pi'] = phi
            e7 = np.zeros(120); e7[4] = pts / 400.0
            kw = dict(eu=e7, rho_u=0.85) if kind == 'cost-push' else dict(er=e7, rho_r=0.9)
            full = solve(p7, 120, theta0=th0, **kw)
            fixed = solve(dict(p7), 120, learner=WindowLearner(P['k'], 0.0, EPS, P['pi_star'], P['gamma'], th0), **kw)
            cur = dict(dpi=400 * float(np.abs(full.pi - P['pi_star']).max()),
                       dshare=float(np.abs(full.theta - th0).max()),
                       gap=400 * float(np.abs(full.pi - fixed.pi).max()))
            rows.append(dict(phi_pi=phi, shock=kind, size_points=pts, converged=bool(full.converged and fixed.converged), **cur,
                             share_ratio=prev['dshare'] / cur['dshare'] if prev else np.nan,
                             gap_ratio=prev['gap'] / cur['gap'] if prev else np.nan))
            prev = cur
local = pd.DataFrame(rows)
local.to_csv(out / 'local_order.csv', index=False)
small = local[local.size_points <= 0.0125]
print("7. order of the share's response near the steady state (shock halved from 0.025 to 0.0125 points):")
print(f"   halving the shock divides the movement of the share by {small.share_ratio.min():.2f} to {small.share_ratio.max():.2f}"
      f" and the gap to the fixed-share model by {small.gap_ratio.min():.2f} to {small.gap_ratio.max():.2f}; all converged: {bool(local.converged.all())}")
assert local.converged.all() and abs(small.share_ratio - 4).max() < 0.05 and abs(small.gap_ratio - 8).max() < 0.1

# 8. the fixed point of the extended path does not depend on where the
#    iteration starts: the three main experiments from the resting share and
#    two from low credibility, each started from a path with nobody, half or
#    everybody on the target instead of the current share.
rows = []
CASES8 = (('demand rise', dict(er=0.02, rho_r=0.9), th0), ('demand fall', dict(er=-0.02, rho_r=0.9), th0),
          ('cost-push', dict(eu=0.005, rho_u=0.85), th0), ('cost-push, share 0.2', dict(eu=0.005, rho_u=0.85), 0.2),
          ('demand rise, share 0.2', dict(er=0.02, rho_r=0.9), 0.2))
for name, sh, start in CASES8:
    kw = {}
    for key in ('eu', 'er'):
        if key in sh:
            e8 = np.zeros(80); e8[4] = sh[key]; kw[key] = e8
    kw.update({k_: v_ for k_, v_ in sh.items() if k_.startswith('rho')})
    ref = solve(dict(P), 80, theta0=start, **kw)
    for guess in (0.0, 0.5, 1.0):
        p8 = dict(P); p8['start_guess'] = guess
        alt = solve(p8, 80, theta0=start, **kw)
        rows.append(dict(case=name, guess=guess, converged=bool(ref.converged and alt.converged),
                         max_gap_points=400 * float(np.abs(alt.pi - ref.pi).max())))
starts = pd.DataFrame(rows)
starts.to_csv(out / 'starting_guess.csv', index=False)
print(f"8. starting guess: {len(starts)} runs, all converged: {bool(starts.converged.all())}, "
      f"largest gap in inflation {starts.max_gap_points.max():.1e} points")
assert starts.converged.all() and starts.max_gap_points.max() < 1e-6

pd.DataFrame([dict(draws=n_draws, checked=n_checked, disagreements=n_wrong,
                   draws_none=n_none, draws_many=n_many, split_none_below=none_below,
                   split_many_below=many_below, split_noy_all_many=noy_all_many,
                   grid_cells=len(df), grid_largest_gap=round(worst, 4),
                   band_points=round(400 * band, 2),
                   half_life=round(math.log(2) / -math.log(1 - ETA), 1),
                   share_at_rest=round(th0, 3),
                   theta_star=round((1 - Bs) / (1 - P['lambda_fire']), 3),
                   textbook_gap=textbook_gap)]
             ).to_csv(out / 'analytics_summary.csv', index=False)
print(f"4. random draws: {n_checked} of {n_draws} classified, {n_wrong} disagreements with the formula")
