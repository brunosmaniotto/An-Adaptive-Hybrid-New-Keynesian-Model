"""Local stability of inflation for fixed rule shares.

With the shares on the forecasting rules held fixed, the boundedly rational
forecast is a + b pi_{t-1} + c pi_{t-2} and the model has a time-invariant
solution pi_t = P1 pi_{t-1} + P2 pi_{t-2} + P0. Inflation returns to target
after a shock if and only if the roots of z^2 - P1 z - P2 lie inside the unit
circle. `spectral_radius` returns the largest root in modulus, and
`threshold` the smallest Taylor coefficient that delivers stability.

Shares map to coefficients as in solver.py:
    target rule (CB)      : a = pi*, b = 0, c = 0
    last inflation (BL)   : a = 0,   b = 1, c = 0
    trend following (TF)  : a = 0,   b = 2, c = -1
"""
import numpy as np


def stationary_rule(params, b, c, phi_pi, phi_y=None, lam=None, n_iter=4000, tol=1e-13):
    """Iterate the backward recursion of solver._path_solve to its fixed point.

    Returns (P1, P2, Y1, Y2, converged).
    """
    beta, kappa, sigma = params['beta'], params['kappa'], params['sigma']
    lam = params.get('lambda_fire', 0.35) if lam is None else lam
    fy = params['phi_y'] if phi_y is None else phi_y
    P1 = P2 = Y1 = Y2 = 0.0
    for _ in range(n_iter):
        e1 = lam * P1
        e2 = lam * P2 + (1 - lam) * b
        e3 = (1 - lam) * c
        m11, m12 = 1.0 - beta * e1, -kappa
        m21, m22 = sigma * phi_pi - Y1 - sigma * e1, 1.0 + sigma * fy
        det = m11 * m22 - m12 * m21
        r11, r12 = beta * e2, beta * e3
        r21, r22 = Y2 + sigma * e2, sigma * e3
        n = ((m22 * r11 - m12 * r21) / det, (m22 * r12 - m12 * r22) / det,
             (-m21 * r11 + m11 * r21) / det, (-m21 * r12 + m11 * r22) / det)
        if not all(np.isfinite(n)) or max(abs(x) for x in n) > 1e8:
            return P1, P2, Y1, Y2, False
        d = max(abs(n[0] - P1), abs(n[1] - P2), abs(n[2] - Y1), abs(n[3] - Y2))
        P1, P2, Y1, Y2 = n
        if d < tol:
            return P1, P2, Y1, Y2, True
    return P1, P2, Y1, Y2, False


def spectral_radius(params, shares, phi_pi, phi_y=None, lam=None):
    """Largest root of the inflation process for fixed shares (cb, bl, tf)."""
    cb, bl, tf = shares
    b, c = bl + 2.0 * tf, -tf
    P1, P2, _, _, ok = stationary_rule(params, b, c, phi_pi, phi_y, lam)
    if not ok:
        return np.inf
    return float(max(abs(np.roots([1.0, -P1, -P2]))))


def threshold(params, shares, phi_y=None, lam=None, lo=0.0, hi=40.0, tol=1e-4):
    """Smallest phi_pi for which inflation is stable at the given shares.

    Returns 0.0 if stable for every phi_pi >= lo, inf if unstable even at hi.
    """
    f = lambda x: spectral_radius(params, shares, x, phi_y, lam) < 1.0
    if f(lo):
        return 0.0
    if not f(hi):
        return np.inf
    while hi - lo > tol:
        mid = 0.5 * (lo + hi)
        lo, hi = (lo, mid) if f(mid) else (mid, hi)
    return hi


def classify(params, shares, phi_pi, phi_y=None, lam=None):
    """Blanchard-Kahn classification for fixed shares (cb, bl, tf).

    Returns 'stable' (a unique non-explosive solution), 'explosive' (none) or
    'indeterminate' (many, so beliefs can be self-fulfilling).
    """
    beta, kappa, sigma = params['beta'], params['kappa'], params['sigma']
    lam = params.get('lambda_fire', 0.35) if lam is None else lam
    fy = params['phi_y'] if phi_y is None else phi_y
    cb, bl, tf = shares
    b, c = (1 - lam) * (bl + 2.0 * tf), (1 - lam) * (-tf)
    if lam > 1e-9:
        # z = [pi_t, y_t, pi_{t-1}, pi_{t-2}], two jump variables
        r1 = np.array([1.0, -kappa, -beta * b, -beta * c]) / (beta * lam)
        r2 = np.array([sigma * phi_pi, 1.0 + sigma * fy, -sigma * b, -sigma * c]) - sigma * lam * r1
        A = np.vstack([r1, r2, [1.0, 0, 0, 0], [0, 0, 1.0, 0]])
        n_jump = 2
    else:
        # pi_t = beta (b pi_{t-1} + c pi_{t-2}) + kappa y_t; z = [y_t, pi_{t-1}, pi_{t-2}]
        pi_row = np.array([kappa, beta * b, beta * c])
        r1 = np.array([1.0 + sigma * fy, -sigma * b, -sigma * c]) + sigma * phi_pi * pi_row
        A = np.vstack([r1, pi_row, [0, 1.0, 0]])
        n_jump = 1
    n_unstable = int(np.sum(np.abs(np.linalg.eigvals(A)) > 1.0 + 1e-9))
    if n_unstable == n_jump:
        return 'stable'
    return 'explosive' if n_unstable > n_jump else 'indeterminate'


def classify_experience(params, shares, phi_pi, gain=0.03, phi_y=None, lam=None):
    """Blanchard-Kahn classification with shares (cb, ex, bl) on the target,
    experience and last-inflation rules. The experience mean m_t is a state:
    m_{t+1} = (1 - gain) m_t + gain pi_t.
    """
    beta, kappa, sigma = params['beta'], params['kappa'], params['sigma']
    lam = params.get('lambda_fire', 0.35) if lam is None else lam
    fy = params['phi_y'] if phi_y is None else phi_y
    cb, ex, bl = shares
    wb, wm = (1 - lam) * bl, (1 - lam) * ex       # weights on pi_{t-1} and m_t
    if lam > 1e-9:
        # z = [pi_t, y_t, pi_{t-1}, m_t]
        r1 = np.array([1.0, -kappa, -beta * wb, -beta * wm]) / (beta * lam)
        r2 = np.array([sigma * phi_pi, 1.0 + sigma * fy, -sigma * wb, -sigma * wm]) - sigma * lam * r1
        A = np.vstack([r1, r2, [1.0, 0, 0, 0], [gain, 0, 0, 1 - gain]])
        n_jump = 2
    else:
        # pi_t = beta (wb pi_{t-1} + wm m_t) + kappa y_t; z = [y_t, pi_{t-1}, m_t]
        pi_row = np.array([kappa, beta * wb, beta * wm])
        r1 = np.array([1.0 + sigma * fy, -sigma * wb, -sigma * wm]) + sigma * phi_pi * pi_row
        A = np.vstack([r1, pi_row, gain * pi_row + np.array([0, 0, 1 - gain])])
        n_jump = 1
    n_unstable = int(np.sum(np.abs(np.linalg.eigvals(A)) > 1.0 + 1e-9))
    if n_unstable == n_jump:
        return 'stable'
    return 'explosive' if n_unstable > n_jump else 'indeterminate'
