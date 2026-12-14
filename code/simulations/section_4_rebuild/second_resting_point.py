"""The second steady states under a policy rule that violates the Taylor principle.

Proposition 1 holds the share on the target fixed. With the share free, a
constant inflation gap d is a steady state when condition (9) of the paper holds
with equality at the share that a constant miss d implies:

    B*     = (phi_pi + phi_y / kappa) / (1 + beta phi_y / kappa)
    theta* = (1 - B*) / (1 - lambda)
    d*     = sqrt{ (eps / k) [ 1 + ln((1 - theta*) / theta*) / (gamma eps) ] }
    y*     = (1 - beta B*) d* / kappa

They exist when theta* lies strictly between zero and the resting share: the
rule satisfies (9) at rest and violates the Taylor principle. This script

1. evaluates the closed form on a grid of responses to inflation, checks it
   against the residuals of the model's equations and against a scan for sign
   changes that does not use the formula;
2. classifies each second steady state by the roots of the full model
   linearised there, where the share responds to inflation to first order
   (three predetermined variables with a window of three quarters);
3. asks from how far the economy comes back: inflation is held x points from
   the target until the share has settled, then every shock is removed, and x
   is raised until the solver no longer finds a path back to the target, at
   three rates of reconsideration;
   With credibility gone a rule that violates the Taylor principle leaves no
   bounded solution or many (Proposition 1). Which of the two depends on the
   rational share, and so does what the solver finds beyond the second steady
   state: this is recorded for the baseline and for a rational share of 0.6;
4. repeats the closed form under the behavioural variations of the sensitivity
   appendix and for other rational shares;
5. for contrast, records the largest cost-push impulse from rest after which
   the solver finds a path back, at the same three rates of reconsideration.
   That number is not robust and is reported only to say so.

Run from the project root: python code/simulations/section_4_rebuild/second_resting_point.py
Writes output/simulations/section_4_rebuild/second_*.csv
"""
import sys
import math
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.linalg import eig

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'code' / 'models'))
from parameters import get_default_params   # noqa: E402
from solver import solve, WindowLearner     # noqa: E402

P = get_default_params()
PS, BETA, KAPPA, SIGMA = P['pi_star'], P['beta'], P['kappa'], P['sigma']
LAM = P.get('lambda_fire', 0.35)
ETAS = (0.05, 0.10, 0.20)
PHIS = (0.0, 0.25, 0.5, 0.75, 0.9, 1.0, 1.5)


def rest_share(ge):
    return 1.0 / (1.0 + math.exp(-ge))


def second(phi, phi_y=P['phi_y'], lam=LAM, eps=P['epsilon'], gamma=P['gamma'], k=P['k']):
    """Closed form. Returns None when the target is the only steady state."""
    B = (phi + phi_y / KAPPA) / (1.0 + BETA * phi_y / KAPPA)
    th = (1.0 - B) / (1.0 - lam)
    if not (0.0 < th < rest_share(gamma * eps)):
        return None
    d = math.sqrt(eps / k * (1.0 + math.log((1.0 - th) / th) / (gamma * eps)))
    return dict(B=B, share=th, d=d, y=(1.0 - BETA * B) * d / KAPPA)


def share_at(d, eps=P['epsilon'], gamma=P['gamma'], k=P['k']):
    return 1.0 / (1.0 + math.exp(min(50.0, gamma * (k * d * d - eps))))


def residuals(phi, s, phi_y=P['phi_y'], lam=LAM):
    """Phillips curve, demand equation with the rule, and the choice rule at the point."""
    d, th, y = s['d'], s['share'], s['y']
    B = 1.0 - (1.0 - lam) * th
    return (abs(d - BETA * B * d - KAPPA * y), abs(phi * d + phi_y * y - B * d), abs(share_at(d) - th))


def scan(phi, phi_y=P['phi_y'], lam=LAM):
    """Non-target steady states found without the formula: sign changes of (9) along d > 0."""
    ds = np.linspace(1e-7, 0.02, 400001)                       # up to 8 points at an annual rate
    th = 1.0 / (1.0 + np.exp(np.minimum(50.0, P['gamma'] * (P['k'] * ds * ds - P['epsilon']))))
    B = 1.0 - (1.0 - lam) * th
    v = phi + (1.0 - BETA * B) / KAPPA * phi_y - B
    i = np.where(np.sign(v[1:]) != np.sign(v[:-1]))[0]
    return [float(ds[j]) for j in i]


def roots(phi, th, d, phi_y=P['phi_y'], lam=LAM, eta=P['eta'], k=P['k'], gamma=P['gamma']):
    """Moduli of the roots of the model linearised at a steady state with gap d and share th.

    Variables: the k - 1 lags of inflation that the window still holds, the
    share dated t - 1, and inflation and output in t. The last-inflation rule
    makes no error at a steady state, so its loss drops out to first order.
    """
    b = (1.0 - lam) * (1.0 - th)
    c = eta * gamma * th * (1.0 - th) * 2.0 * d
    nl = max(k - 1, 1)                      # the Phillips curve needs one lag whatever the window
    n = nl + 3
    it, ix, iy = nl, nl + 1, nl + 2
    A, B = np.zeros((n, n)), np.zeros((n, n))
    A[0, 0] = 1.0; B[0, ix] = 1.0           # lags of inflation
    for j in range(1, nl):
        A[j, j] = 1.0; B[j, j - 1] = 1.0
    A[it, it] = 1.0; B[it, it] = 1.0 - eta; B[it, ix] = -c      # the share
    for j in range(k - 1):
        B[it, j] = -c
    A[ix, ix] = BETA * lam                  # Phillips curve
    B[ix, ix] = 1.0; B[ix, iy] = -KAPPA; B[ix, 0] = -BETA * b; B[ix, it] = BETA * (1.0 - lam) * d
    A[iy, iy] = 1.0; A[iy, ix] = SIGMA * lam                    # demand equation with the rule
    B[iy, iy] = 1.0 + SIGMA * phi_y; B[iy, ix] = SIGMA * phi; B[iy, 0] = -SIGMA * b; B[iy, it] = SIGMA * (1.0 - lam) * d
    w = eig(B, A, right=False)
    return np.sort(np.abs(w)), nl + 1


# ---------------------------------------------------------------- 1 and 2
rows = []
for phi in PHIS:
    s = second(phi)
    found = scan(phi)
    row = dict(phi_pi=phi, exists=s is not None, steady_states_found_by_scan=len(found))
    if s is None:
        assert len(found) == 0
    else:
        assert len(found) == 1 and abs(found[0] - s['d']) < 1e-7
        res = residuals(phi, s)
        assert max(res) < 1e-12, res
        r, need = roots(phi, s['share'], s['d'])
        assert np.all(np.abs(r - 1.0) > 1e-3)
        row.update(distance_points=400 * s['d'], share=s['share'], B=s['B'], output_gap_pct=100 * s['y'],
                   band_ratio=s['d'] / math.sqrt(P['epsilon'] / P['k']),
                   stable_roots=int((r < 1.0).sum()), stable_needed=need,
                   smallest_unstable_modulus=float(r[r > 1.0].min()), max_residual=max(res))
    rows.append(row)
main = pd.DataFrame(rows)
# the target itself, under the weakest rule: locally determinate
r0, need0 = roots(0.0, rest_share(P['gamma'] * P['epsilon']), 0.0)
target_stable = int((r0 < 1.0).sum())
assert target_stable == need0
# the frontier of the Taylor principle given the response to output
tp_frontier = 1.0 - (1.0 - BETA) * P['phi_y'] / KAPPA

# with no response to output, for the footnote: local type along the branch
rows = []
for phi in (0.45, 0.5, 0.6, 0.75, 0.9):
    s = second(phi, phi_y=0.0)
    r, need = roots(phi, s['share'], s['d'], phi_y=0.0)
    rows.append(dict(phi_pi=phi, distance_points=400 * s['d'], share=s['share'],
                     stable_roots=int((r < 1.0).sum()), stable_needed=need))
noy = pd.DataFrame(rows)

# the whole branch, for the figure: baseline response to output and none
rows = []
for phi_y in (P['phi_y'], 0.0):
    for phi in np.round(np.arange(0.0, 1.2001, 0.0025), 4):
        s = second(float(phi), phi_y=phi_y)
        rows.append(dict(phi_y=phi_y, phi_pi=float(phi), distance_points=400 * s['d'] if s else np.nan,
                         share=s['share'] if s else np.nan,
                         target_determinate=bool(phi + (1 - BETA * (1 - (1 - LAM) * rest_share(P['gamma'] * P['epsilon']))) / KAPPA * phi_y
                                                 > 1 - (1 - LAM) * rest_share(P['gamma'] * P['epsilon']))))
branch = pd.DataFrame(rows)


# ---------------------------------------------------------------- 3
def back(phi, x, eta, T=240, H=300, lam=None):
    """Inflation has been x points above the target long enough for the share to settle. Is there a path back?"""
    lr = WindowLearner(P['k'], eta, P['epsilon'], PS, P['gamma'], rest_share(P['gamma'] * P['epsilon']))
    lr.seed(PS + x / 400.0)
    for _ in range(400):
        lr.update(PS + x / 400.0)
    p = dict(P); p['phi_pi'] = phi
    if lam is not None:
        p['lambda_fire'] = lam
    with np.errstate(all='ignore'):
        r = solve(p, T, learner=lr, pi0=PS + x / 400.0, seed=False, horizon=H)
    a = 400 * r.pi
    ok = bool(r.converged and np.all(np.isfinite(a)) and abs(a[-1] - 2.0) < 0.05)
    q = next((t for t in range(1, T) if np.all(np.abs(a[t:] - 2.0) < 0.5)), None) if ok else None
    return ok, q


rows = []
for phi in PHIS:
    s = second(phi)
    for eta in ETAS:
        row = dict(phi_pi=phi, eta=eta)
        if s is None:
            ok, q = back(phi, 8.0, eta)
            row.update(back_from_8_points=ok, quarters_from_8_points=q)
        else:
            d = 400 * s['d']
            lo, hi = 0.5 * d, 2.0 * d
            assert back(phi, lo, eta)[0] and not back(phi, hi, eta)[0]
            while hi - lo > 0.004:
                mid = 0.5 * (lo + hi)
                if back(phi, mid, eta)[0]:
                    lo = mid
                else:
                    hi = mid
            # the threshold is a threshold: a path back at every miss below it on a grid, none above
            assert all(back(phi, x, eta)[0] for x in np.linspace(0.3 * d, lo, 4))
            assert not any(back(phi, x, eta)[0] for x in np.linspace(hi + 0.02, 3.0 * d, 4))
            row.update(largest_miss_with_path=lo, ratio_to_second=lo / d)
        rows.append(row)
        print(row, flush=True)
thr = pd.DataFrame(rows)

# how far past the second steady state a path back is found, by the share of rational
# forecasters of inflation (output expectations are rational for everybody in the model)
MARGIN_ETA = 0.10
rows = []
for phi in (0.0, 0.5):
    for lam in (0.0, 0.2, LAM):
        d = 400 * second(phi, lam=lam)['d']
        lo, hi = 0.5 * d, 2.0 * d
        assert back(phi, lo, MARGIN_ETA, lam=lam)[0] and not back(phi, hi, MARGIN_ETA, lam=lam)[0]
        while hi - lo > 0.004:
            mid = 0.5 * (lo + hi)
            if back(phi, mid, MARGIN_ETA, lam=lam)[0]:
                lo = mid
            else:
                hi = mid
        rows.append(dict(phi_pi=phi, rational_share=lam, eta=MARGIN_ETA, distance_points=d,
                         largest_miss_with_path=lo, ratio_to_second=lo / d))
        print(rows[-1], flush=True)
margin = pd.DataFrame(rows)

# beyond the second steady state: stable roots of the model with the share fixed at zero
# (one is needed), and whether the solver finds a path back from MULT times the distance
MULT = 2.5
rows = []
for lam in (LAM, 0.6):
    for phi in (0.0, 0.5):
        r, need = roots(phi, 0.0, 0.0, lam=lam)        # d = 0 freezes the share; its own root and the spare lag are stable
        s = second(phi, lam=lam)
        ok, q = back(phi, MULT * 400 * s['d'], P['eta'], lam=lam)
        rows.append(dict(rational_share=lam, phi_pi=phi, stable_roots_no_credibility=int((r < 1.0).sum()) - (need - 1),
                         stable_needed=1, distance_points=400 * s['d'], multiple=MULT, path_back=ok, quarters=q))
beyond = pd.DataFrame(rows)
print(beyond.to_string(index=False), flush=True)

# ---------------------------------------------------------------- 4
CASES = [('baseline', {}),
         ('window of 1 quarter', dict(k=1)), ('window of 2 quarters', dict(k=2)), ('window of 6 quarters', dict(k=6)),
         ('a twentieth reconsider', dict(eta=0.05)), ('a fifth reconsider', dict(eta=0.20)),
         ('attention cost a quarter as large', dict(eps_scale=0.25)), ('attention cost four times as large', dict(eps_scale=4.0)),
         ('choice four times as sharp', dict(sharp=4.0)), ('choice ten times as sharp', dict(sharp=10.0)),
         ('no rational agents', dict(lam=0.0)), ('rational share 0.6', dict(lam=0.6))]
rows = []
for name, ch in CASES:
    ge = P['gamma'] * P['epsilon'] * ch.get('sharp', 1.0)
    eps = P['epsilon'] * ch.get('eps_scale', 1.0)
    k = ch.get('k', P['k'])
    row = dict(case=name, band_points=400 * math.sqrt(eps / k))
    for phi in (0.0, 0.5, 0.9):
        s = second(phi, lam=ch.get('lam', LAM), eps=eps, gamma=ge / eps, k=k)
        row[f'distance_{int(100 * phi)}'] = 400 * s['d']
        row[f'share_{int(100 * phi)}'] = s['share']
    rows.append(row)
sens = pd.DataFrame(rows)

# ---------------------------------------------------------------- 5
STEP, CAP, TE = 0.25, 12.0, 120


def shock_limit(phi, eta):
    largest, size = 0.0, STEP
    while size <= CAP + 1e-9:
        p = dict(P); p['phi_pi'] = phi
        e = np.zeros(TE); e[1] = size / 400.0
        lr = WindowLearner(P['k'], eta, P['epsilon'], PS, P['gamma'], rest_share(P['gamma'] * P['epsilon']))
        with np.errstate(all='ignore'):
            r = solve(p, TE, learner=lr, eu=e, rho_u=0.85)
        if not (r.converged and np.all(np.isfinite(r.pi)) and abs(400 * r.pi[-1] - 2.0) < 0.5):
            break
        largest = size
        size += STEP
    return largest


rows = []
for phi in (0.0, 0.5):
    for eta in ETAS:
        v = shock_limit(phi, eta)
        rows.append(dict(phi_pi=phi, eta=eta, largest_cost_push=v, capped=bool(v >= CAP - 1e-9)))
        print(rows[-1], flush=True)
shock = pd.DataFrame(rows)

out = ROOT / 'output' / 'simulations' / 'section_4_rebuild'
out.mkdir(parents=True, exist_ok=True)
main.to_csv(out / 'second_resting_point.csv', index=False)
noy.to_csv(out / 'second_no_output_response.csv', index=False)
branch.to_csv(out / 'second_branch.csv', index=False)
thr.to_csv(out / 'second_threshold.csv', index=False)
sens.to_csv(out / 'second_sensitivity.csv', index=False)
shock.to_csv(out / 'second_shock_contrast.csv', index=False)
beyond.to_csv(out / 'second_beyond.csv', index=False)
margin.to_csv(out / 'second_margin.csv', index=False)
pd.DataFrame([dict(tp_frontier=tp_frontier, target_stable_roots=target_stable, target_stable_needed=need0,
                   shock_cap=CAP)]).to_csv(out / 'second_summary.csv', index=False)
pd.set_option('display.width', 250)
for df in (main, noy, thr, sens, shock):
    print(df.round(3).to_string(index=False)); print()
