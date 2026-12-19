"""Referee's own implementation of the model, independent of code/models/solver.py.

Used by the check scripts in this folder. It does two things the authors' solver
does not do:

1. residuals(): given ANY candidate path (pi, y) it evaluates the equilibrium
   conditions of the paper directly (Phillips curve, demand equation with the
   rule, share law of motion with the logit choice), under perfect foresight
   with the terminal condition pi = pi*, y = 0 after the horizon.
2. newton(): solves the stacked nonlinear perfect-foresight system with a
   Newton-type method (scipy hybr / least squares, finite-difference Jacobian).
   A fixed-point iteration can fail to converge where a solution exists, and
   can only find fixed points that are stable under the iteration. Newton has
   neither limit, so it is the right tool to test "no path back" and uniqueness.

Units: quarterly decimals, as in the authors' code. Baseline parameters are
typed here from Table 1 of the paper, not imported.
"""
import math
import numpy as np
from scipy.optimize import root, least_squares
from scipy.signal import lfilter

BASE = dict(beta=0.99, sigma=1.0, kappa=0.024, phi_pi=1.5, phi_y=0.125,
            pi_star=0.005, rn_bar=0.005, lam=0.35, eta=0.10, k=3,
            eps=(0.0025) ** 2, gamma=2.5 / (0.0025 ** 2))


def rest_share(P=BASE):
    return 1.0 / (1.0 + math.exp(-P['gamma'] * P['eps']))


def theta_path(pi, hist, theta0, P):
    """Shares theta_1..theta_H implied by inflation pi_1..pi_H.

    hist: inflation up to and including quarter 0, most recent last, at least
    k+1 values (pad with pi* when the economy starts at rest).
    theta_t = (1-eta) theta_{t-1} + eta p_t, p_t from losses over quarters t-k+1..t.
    """
    k, ps = P['k'], P['pi_star']
    full = np.concatenate([np.asarray(hist, float)[-(k + 1):], pi])
    n0 = len(full) - len(pi)
    e_t = (full - ps) ** 2
    e_l = np.zeros_like(full)
    e_l[1:] = (full[1:] - full[:-1]) ** 2
    c_t = np.cumsum(e_t)
    c_l = np.cumsum(e_l)
    idx = np.arange(n0, len(full))
    LT = c_t[idx] - c_t[idx - k]
    LL = c_l[idx] - c_l[idx - k]
    x = np.clip(P['gamma'] * (LT - LL - P['eps']), -50.0, 50.0)
    p = 1.0 / (1.0 + np.exp(x))
    eta = P['eta']
    if eta == 0.0:
        return np.full(len(pi), theta0), p
    th = lfilter([eta], [1.0, -(1.0 - eta)], p, zi=[(1.0 - eta) * theta0])[0]
    return th, p


def residuals(z, hist, theta0, P, u=None, r=None, v=None, phi_pi=None, theta_fixed=None):
    """Stacked equilibrium conditions. z = [pi_1..pi_H, y_1..y_H]. Returns 2H residuals
    in annual percentage points (x400) so that tolerances are easy to read."""
    H = len(z) // 2
    pi, y = z[:H], z[H:]
    ps, beta, kap, sig, lam = P['pi_star'], P['beta'], P['kappa'], P['sigma'], P['lam']
    u = np.zeros(H) if u is None else u
    r = np.zeros(H) if r is None else r
    v = np.zeros(H) if v is None else v
    fp = np.full(H, P['phi_pi']) if phi_pi is None else phi_pi
    if theta_fixed is None:
        th, _ = theta_path(pi, hist, theta0, P)
    else:
        th = np.full(H, theta_fixed)
    th_lag = np.concatenate([[theta0], th[:-1]])          # theta_{t-1}
    pi_lag = np.concatenate([[hist[-1]], pi[:-1]])        # pi_{t-1}
    pi_next = np.concatenate([pi[1:], [ps]])              # terminal condition
    y_next = np.concatenate([y[1:], [0.0]])
    ebar = lam * pi_next + (1 - lam) * (th_lag * ps + (1 - th_lag) * pi_lag)
    i = P['rn_bar'] + ps + fp * (pi - ps) + P['phi_y'] * y + v
    f1 = pi - (1 - beta) * ps - beta * ebar - kap * y - u
    f2 = y - y_next + sig * (i - ebar - (P['rn_bar'] + r))
    return 400.0 * np.concatenate([f1, f2])


def _jac(f, z, f0, h=1e-8):
    n = len(z)
    J = np.empty((n, n))
    for j in range(n):
        zz = z.copy(); zz[j] += h
        J[:, j] = (f(zz) - f0) / h
    return J


def newton(z0, hist, theta0, P, max_iter=80, tol=1e-10, **kw):
    """Damped Newton on the stacked system from the guess z0, forward-difference
    Jacobian, backtracking line search on the sum of squared residuals.
    Returns (z, max|residual| in annual points, success)."""
    f = lambda z: residuals(z, hist, theta0, P, **kw)
    z = np.array(z0, float)
    with np.errstate(all='ignore'):
        f0 = f(z)
        for _ in range(max_iter):
            res = np.max(np.abs(f0))
            if not np.isfinite(res):
                return z, np.inf, False
            if res < tol:
                break
            J = _jac(f, z, f0)
            try:
                step = np.linalg.solve(J, -f0)
            except np.linalg.LinAlgError:
                step = np.linalg.lstsq(J, -f0, rcond=None)[0]
            s, n0 = 1.0, np.sum(f0 ** 2)
            while s > 1e-6:
                f1 = f(z + s * step)
                if np.all(np.isfinite(f1)) and np.sum(f1 ** 2) < n0:
                    break
                s *= 0.5
            else:
                return z, res, False
            z, f0 = z + s * step, f1
        res = np.max(np.abs(f0))
    return z, res, bool(res < 1e-8)


def guess(H, P, pi0, kind='linear', n=20):
    """Starting guesses for Newton: inflation path from pi0, output at zero."""
    ps = P['pi_star']
    t = np.arange(1, H + 1)
    if kind == 'linear':
        pi = ps + (pi0 - ps) * np.clip(1 - t / n, 0, 1)
    elif kind == 'geom':
        pi = ps + (pi0 - ps) * (1 - 1.0 / n) ** t
    elif kind == 'jump':
        pi = np.full(H, ps)
    elif kind == 'stay':
        pi = ps + (pi0 - ps) * np.clip(2 - t / n, 0, 1)
    else:
        raise ValueError(kind)
    return np.concatenate([pi, np.zeros(H)])


def summary(z, hist, theta0, P):
    H = len(z) // 2
    pi, y = z[:H], z[H:]
    th, _ = theta_path(pi, hist, theta0, P)
    gap = 400 * (pi - P['pi_star'])
    away = np.where(np.abs(gap) >= 0.5)[0]
    return dict(back=int(away[-1] + 2) if len(away) else 1, cum_y=100 * y.sum() / 4,
                end_gap=gap[-1], min_share=th.min(), end_share=th[-1],
                max_gap=gap.max(), min_gap=gap.min())
