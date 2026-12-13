"""Section 5 of the rebuilt paper: two policy results.

A. The option to wait. A cost-push shock arrives and the central bank does not
   know whether it will last. "Respond" follows the baseline rule. "Wait"
   leaves inflation out of the rule for four or eight quarters (the response
   to the output gap stays), then returns to the baseline rule; the wait is
   known to rational agents. Loss is compared at three levels of initial
   credibility and in the textbook model.

B. Bringing inflation down. Inflation has been at 10 percent for ten years, so
   almost nobody forecasts with the target. No further shocks. Policies differ
   in the response to inflation: the baseline rule, a large response, a large
   response for two years, and a gradual increase. A second run of each policy
   freezes the shares, to show what re-anchoring contributes on the way down.

D. Should inflation be taken below the target? The same disinflation with an
   extra, announced tightening on top of the baseline rule: a policy shock of
   v points (annual rate) in the first quarter that decays at 0.9 per quarter.
   Small v brings inflation to the target sooner; large v takes it below. Run
   for the baseline learner, for an anchor drawn from experience, and for long
   memory.

Loss: sum over quarters of the squared inflation gap (points, annual rate)
plus W times the squared output gap (percent), W = 0.25 in the baseline and
W = 4 as the alternative (the weight used in the thesis version).

Run from the project root: python code/simulations/section_3/policy.py
"""
import sys
import math
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'code' / 'models'))
from parameters import get_default_params   # noqa: E402
from solver import solve, WindowLearner, ExperienceLearner, DiscountLearner   # noqa: E402

P = get_default_params()
PS, EPS, G = P['pi_star'], P['epsilon'], P['gamma']
REST = 1.0 / (1.0 + math.exp(-G * EPS))
T = 120


def loss(r, w=0.25):
    return float(((400 * (r.pi[1:] - PS)) ** 2).sum() + w * ((100 * r.y[1:]) ** 2).sum())


# ---------------------------------------------------------------- A
rows = []
SIZE = 0.005                      # two points at an annual rate
for shock, rho in (('transitory', 0.0), ('persistent', 0.85)):
    for label, lam, th0 in (('textbook', 1.0, REST), ('high', None, REST), ('medium', None, 0.5), ('low', None, 0.2)):
        p = dict(P)
        if lam is not None:
            p['lambda_fire'] = lam
        eu = np.zeros(T); eu[1] = SIZE
        res = {0: solve(p, T, eu=eu, rho_u=rho, theta0=th0)}
        for n in (4, 8):
            path = [0.0] * (n + 1) + [P['phi_pi']] * (T - n - 1)
            res[n] = solve(p, T, eu=eu, rho_u=rho, theta0=th0, phi_pi_path=path)
        assert all(r.converged for r in res.values())
        row = dict(shock=shock, economy=label, initial_share=round(th0, 2),
                   loss_respond=round(loss(res[0]), 1))
        for n in (4, 8):
            row[f'wait{n}_loss_change_pct'] = round(100 * (loss(res[n]) / loss(res[0]) - 1), 1)
            row[f'wait{n}_loss_change_pct_alt'] = round(100 * (loss(res[n], 4.0) / loss(res[0], 4.0) - 1), 1)
        row['trough_respond'] = round(100 * res[0].y.min(), 2)
        row['trough_wait4'] = round(100 * res[4].y.min(), 2)
        row['peak_respond'] = round(400 * res[0].pi.max(), 2)
        row['peak_wait4'] = round(400 * res[4].pi.max(), 2)
        rows.append(row)
A = pd.DataFrame(rows)

# ---------------------------------------------------------------- B
def start(frozen):
    lr = WindowLearner(P['k'], P['eta'], EPS, PS, G, REST)
    lr.seed(PS)
    for _ in range(40):
        lr.update(0.025)
    if frozen:
        lr.eta = 0.0
    return lr


POLICIES = (('baseline rule (1.5)', [1.5] * T),
            ('gradual (1.5 to 3.5 over five years)', [1.5 + 2.0 * min(1.0, t / 20) for t in range(T)]),
            ('large (3.5)', [3.5] * T),
            ('large for two years, then baseline', [3.5] * 9 + [1.5] * (T - 9)),
            ('very large (5)', [5.0] * T))
rows = []
for name, path in POLICIES:
    for frozen in (False, True):
        r = solve(dict(P), T, learner=start(frozen), pi0=0.025, seed=False, phi_pi_path=path)
        assert r.converged
        a = 400 * r.pi
        away = np.where(abs(a[1:] - 2.0) >= 0.5)[0]
        rows.append(dict(policy=name, shares='frozen' if frozen else 'free',
                         quarters_back=int(away[-1] + 2) if len(away) else 1,
                         output_lost=round(-100 * r.y[1:].sum() / 4, 2),
                         trough=round(100 * r.y.min(), 2),
                         quarters_to_half_share=next((t for t in range(T) if r.theta[t] > 0.5), None),
                         loss=round(loss(r), 0), loss_alt=round(loss(r, 4.0), 0)))
B = pd.DataFrame(rows)

# ---------------------------------------------------------------- C
# What the regained credibility is worth: the same persistent cost-push shock
# arrives five years into each disinflation. Extra loss relative to the run
# without it, and the share on the target when it arrives.
rows = []
for name, path in POLICIES:
    r0 = solve(dict(P), T, learner=start(False), pi0=0.025, seed=False, phi_pi_path=path)
    eu = np.zeros(T); eu[20] = SIZE
    r1 = solve(dict(P), T, eu=eu, rho_u=0.85, learner=start(False), pi0=0.025, seed=False, phi_pi_path=path)
    assert r0.converged and r1.converged
    a1 = 400 * r1.pi[20:]
    rows.append(dict(policy=name, share_when_shock_arrives=round(r0.theta[19], 2),
                     extra_loss=round(loss(r1) - loss(r0), 0),
                     extra_loss_alt=round(loss(r1, 4.0) - loss(r0, 4.0), 0),
                     peak_after_shock=round(a1.max(), 2),
                     quarters_above_3=int((a1 > 3.0).sum())))
C = pd.DataFrame(rows)

# ---------------------------------------------------------------- D
TD = 160
RHO_EXTRA = 0.9


def start_kind(kind):
    if kind == 'baseline':
        lr = WindowLearner(P['k'], P['eta'], EPS, PS, G, REST)
    elif kind == 'experience':
        lr = ExperienceLearner(P['k'], P['eta'], EPS, EPS, PS, 0.98, 0.01, 0.03, None, G)
    else:
        lr = DiscountLearner(0.9, P['eta'], EPS, PS, G, REST)
    lr.seed(PS)
    for _ in range(40):
        lr.update(0.025)
    return lr


rows = []
for kind, sizes in (('baseline', (0, 1, 2, 3, 4, 5, 6, 8)), ('experience', (0, 2, 4, 6, 8)),
                    ('long memory', (0, 2, 4, 6, 8))):
    for v in sizes:
        ev = np.zeros(TD); ev[1] = v / 400.0
        r = solve(dict(P), TD, ev=ev, rho_v=RHO_EXTRA, learner=start_kind(kind), pi0=0.025, seed=False)
        assert r.converged, (kind, v)
        a = 400 * r.pi
        away = np.where(abs(a[1:] - 2.0) >= 0.5)[0]
        rows.append(dict(learner=kind, extra_points=v,
                         first_quarter_within_half_point=next((t for t in range(1, TD) if a[t] < 2.5), None),
                         quarters_back=int(away[-1] + 2) if len(away) else 1,
                         lowest_inflation=round(a[1:].min(), 2),
                         quarters_below_1p5=int((a[1:] < 1.5).sum()),
                         quarters_to_half_share=next((t for t in range(TD) if r.theta[t] > 0.5), None),
                         share_after_five_years=round(r.theta[20], 2),
                         output_lost=round(-100 * r.y[1:].sum() / 4, 2),
                         trough=round(100 * r.y.min(), 2),
                         loss=round(loss(r), 0), loss_alt=round(loss(r, 4.0), 0)))
D = pd.DataFrame(rows)

# ---------------------------------------------------------------- E
# How large a shock does a policy rule survive? Proposition 1 holds the share
# fixed. Here the share is free and starts at rest. For each response to
# inflation, the shock is raised in steps of a quarter point until the model no
# longer returns to the target (no converged path, or inflation not back within
# half a point after thirty years). "fixed" repeats this with the share frozen.
TE = 120
STEP, CAP = 0.25, 12.0


def survives(phi, kind, size, frozen):
    p = dict(P); p['phi_pi'] = phi
    e = np.zeros(TE); e[1] = size / 400.0
    kw = dict(eu=e, rho_u=0.85) if kind == 'cost-push' else dict(er=e, rho_r=0.9)
    lr = WindowLearner(P['k'], 0.0 if frozen else P['eta'], EPS, PS, G, REST)
    with np.errstate(all='ignore'):
        r = solve(p, TE, learner=lr, **kw)
    ok = bool(r.converged and np.all(np.isfinite(r.pi)) and abs(400 * r.pi[-1] - 2.0) < 0.5)
    return ok, float(r.theta.min())


rows = []
for phi in (0.0, 0.25, 0.5, 0.75, 0.9, 1.0, 1.1, 1.25, 1.5):
    for kind in ('cost-push', 'demand'):
        row = dict(phi_pi=phi, shock=kind)
        for frozen in (False, True):
            largest, share = 0.0, np.nan
            size = STEP
            while size <= CAP + 1e-9:
                ok, sh = survives(phi, kind, size, frozen)
                if not ok:
                    break
                largest, share = size, sh
                size += STEP
            tag = 'fixed' if frozen else 'free'
            row[f'largest_shock_{tag}'] = largest
            row[f'capped_{tag}'] = bool(largest >= CAP - 1e-9)
            if not frozen:
                row['lowest_share_at_largest'] = round(share, 2)
        rows.append(row)
Ecor = pd.DataFrame(rows)

out = ROOT / 'output' / 'simulations' / 'section_3'
out.mkdir(parents=True, exist_ok=True)
A.to_csv(out / 'policy_wait.csv', index=False)
B.to_csv(out / 'policy_disinflation.csv', index=False)
C.to_csv(out / 'policy_second_shock.csv', index=False)
D.to_csv(out / 'policy_overshoot.csv', index=False)
Ecor.to_csv(out / 'policy_corridor.csv', index=False)
pd.set_option('display.width', 250)
print(A.to_string(index=False)); print(); print(B.to_string(index=False)); print(); print(C.to_string(index=False)); print(); print(D.to_string(index=False)); print(); print(Ecor.to_string(index=False))
