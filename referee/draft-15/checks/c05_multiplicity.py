"""c05. Is the perfect-foresight path unique in the experiments behind the policy tables?

The authors' uniqueness check starts their fixed-point iteration from three
share paths (0, 0.5, 1). A fixed-point iteration only finds fixed points that
are stable under the iteration. Here Newton on the stacked system (ref_model.py)
is started from the authors' path plus humps of several sizes, signs and
lengths. Any converged solution that differs from the authors' path and ends at
the target is a second equilibrium path from the same starting point.

Experiments:
 W. Waiting a year (phi_pi = 0 for four quarters) on a cost-push shock of two
    points, initial share 0.2 and 0.92, persistence 0, 0.5, 0.85  (Tables 10-12).
 A. Waiting after an inflation: the shock arrives 3 years into the return from
    five years at 10 percent (Table 13).
 D. Disinflation from ten years at 10 percent: baseline rule, extra tightening
    of 5 and 8 points (Table 16).
 S. Rise in demand of 8 points, persistence 0.9, from rest (Table 5).

Run from the project root:  python referee/draft-15/checks/c05_multiplicity.py
"""
import sys
import math
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / 'code' / 'models'))
sys.path.insert(0, str(HERE))
from parameters import get_default_params          # noqa: E402
from solver import solve, WindowLearner            # noqa: E402
import ref_model as rm                             # noqa: E402

P0 = get_default_params()
P = dict(rm.BASE)
ps = P['pi_star']
REST = rm.rest_share(P)
H = 160


def humps(H):
    t = np.arange(1, H + 1)
    out = []
    for size in (-4.0, -2.0, -1.0, 1.0, 2.0, 4.0, 8.0):
        for n in (8, 20, 40):
            out.append((f'{size:+.0f}pt/{n}q', size / 400.0 * np.clip(1 - t / n, 0, 1)))
            out.append((f'{size:+.0f}pt/{n}q late', size / 400.0 * np.exp(-0.5 * ((t - n) / (n / 3)) ** 2)))
    return out


def multistart(label, z_auth, hist, th0, **kw):
    res0 = np.max(np.abs(rm.residuals(z_auth, hist, th0, P, **kw)))
    sols = [('authors', z_auth)]
    n_conv = 0
    for name, hp in humps(H):
        z0 = z_auth.copy(); z0[:H] += hp
        z, res, ok = rm.newton(z0, hist, th0, P, **kw)
        if not ok:
            continue
        n_conv += 1
        if np.max(np.abs(400 * (z[H - 20:H] - ps))) > 1e-3:
            continue
        if not any(np.max(np.abs(400 * (z[:H] - w[:H]))) < 1e-6 for _, w in sols):
            sols.append((name, z))
    print(f"{label}: authors' path residual {res0:.1e}; Newton converged from {n_conv} of {len(humps(H))} starts; "
          f"distinct paths ending at the target: {len(sols)}", flush=True)
    for name, z in sols:
        th, _ = rm.theta_path(z[:H], hist, th0, P)
        fp = kw.get('phi_pi')
        loss = np.sum((400 * (z[:H] - ps)) ** 2) + 0.25 * np.sum((100 * z[H:]) ** 2)
        print(f"     [{name:14s}] peak {400 * z[:H].max():6.2f}  low {400 * z[:H].min():6.2f}  min share {th.min():.3f}  "
              f"cum y {100 * z[H:].sum() / 4:+7.2f}  loss(0.25) {loss:9.2f}", flush=True)
    return sols


# ---------------------------------------------------------------- W
for th0 in (0.2, REST):
    for rho in (0.0, 0.5, 0.85):
        for n in (4,):
            T = H + 1
            eu = np.zeros(T); eu[1] = 0.005
            lr = WindowLearner(P0['k'], P0['eta'], P0['epsilon'], ps, P0['gamma'], th0)
            path = [0.0] * (n + 1) + [1.5] * (T - n - 1)
            r = solve(dict(P0), T, eu=eu, rho_u=rho, learner=lr, phi_pi_path=path, horizon=H)
            z = np.concatenate([r.pi[1:], r.y[1:]])
            u = 0.005 * rho ** np.arange(H) if rho > 0 else np.r_[0.005, np.zeros(H - 1)]
            fp = np.array(path[1:H + 1])
            multistart(f"W wait {n}q, share {th0:.2f}, rho {rho}", z, [ps] * 5, th0, u=u, phi_pi=fp)

# ---------------------------------------------------------------- A
def start(q):
    lr = WindowLearner(P0['k'], P0['eta'], P0['epsilon'], ps, P0['gamma'], REST); lr.seed(ps)
    for _ in range(q):
        lr.update(0.025)
    return lr


s0 = 12
TE = s0 + H + 1
for rho in (0.0, 0.5):
    for n in (0, 4):
        eu = np.zeros(TE); eu[s0] = 0.005
        path = [1.5] * s0 + [0.0] * n + [1.5] * (TE - s0 - n)
        r = solve(dict(P0), TE, eu=eu, rho_u=rho, learner=start(20), pi0=0.025, seed=False, phi_pi_path=path, horizon=H)
        hist = list(r.pi[s0 - 5:s0]); th0 = r.theta[s0 - 1]
        z = np.concatenate([r.pi[s0:s0 + H], r.y[s0:s0 + H]])
        u = 0.005 * rho ** np.arange(H) if rho > 0 else np.r_[0.005, np.zeros(H - 1)]
        fp = np.array(path[s0:s0 + H])
        multistart(f"A after inflation, 3 years in, share {th0:.2f}, rho {rho}, wait {n}q", z, hist, th0, u=u, phi_pi=fp)

# ---------------------------------------------------------------- D
for v0 in (0.0, 5.0, 8.0):
    T = H + 1
    ev = np.zeros(T); ev[1] = v0 / 400.0
    lr = start(40)
    th0 = lr.theta
    r = solve(dict(P0), T, ev=ev, rho_v=0.9, learner=lr, pi0=0.025, seed=False, horizon=H)
    z = np.concatenate([r.pi[1:], r.y[1:]])
    multistart(f"D disinflation, extra tightening {v0:.0f}", z, [0.025] * 5, th0, v=v0 / 400.0 * 0.9 ** np.arange(H))

# ---------------------------------------------------------------- S
T = H + 1
er = np.zeros(T); er[1] = 0.02
lr = WindowLearner(P0['k'], P0['eta'], P0['epsilon'], ps, P0['gamma'], REST)
r = solve(dict(P0), T, er=er, rho_r=0.9, learner=lr, horizon=H)
z = np.concatenate([r.pi[1:], r.y[1:]])
multistart("S rise in demand of 8 points", z, [ps] * 5, REST, r=0.02 * 0.9 ** np.arange(H))
