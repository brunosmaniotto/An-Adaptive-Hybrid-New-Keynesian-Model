"""
Unified solver for the adaptive-hybrid New Keynesian model
==========================================================

One solution concept for every exhibit in the paper.

Model (quarterly decimal rates):

    PC:   pi_t = (1-beta) pi* + beta E_t[pi_{t+1}] + kappa y_t + u_t
    IS:   y_t  = E^R_t[y_{t+1}] - sigma (i_t - E_t[pi_{t+1}] - rn_t)
    Rule: i_t  = rn_bar + pi* + phi_pi,t (pi_t - pi*) + phi_y,t y_t + v_t

    E_t[pi_{t+1}] = lambda E^R_t[pi_{t+1}] + (1-lambda) BR_t
    BR_t          = a_t + b_t pi_{t-1} + c_t pi_{t-2}

BR_t is the boundedly rational forecast implied by the learner's rule shares
dated t-1 (two rules: a = theta pi*, b = 1 - theta, c = 0).

Expectations of rational agents (E^R) are model consistent in the following
sense. At each date t rational agents know the model, the current state
(lagged inflation, the learner's state) and the current shocks. They expect
future innovations to be zero, so shocks decay at their AR(1) rates, and they
know how rule shares will evolve along the resulting path. This is the
extended-path (certainty-equivalent, surprise-shock) solution. For lambda = 1
it reproduces the textbook rational expectations solution exactly; the standard
New Keynesian benchmark is therefore the same solver with lambda = 1.

Output-gap expectations in the IS curve are the rational ones for all agents,
as stated in the paper.

Algorithm at date t
-------------------
Given a guess for the path of BR coefficients (a_s, b_s, c_s), s = t..t+H-1,
the system is linear with time-varying coefficients. It is solved exactly by a
backward recursion for the decision rule

    [pi_s, y_s]' = F_s [pi_{s-1}, pi_{s-2}]' + g_s,

starting from the steady state at s = t+H. A forward pass then gives the
inflation path, the learner is run along that path, and the implied
coefficient path replaces the guess. Iterate to a fixed point.

When no innovation arrives at t+1 the path computed at t is still the
solution, so it is reused.

Two optional piecewise-linear features are solved by iterating on regimes
along the path, in the same loop: a zero lower bound on the nominal rate
(params['zlb'] = True; the exit date is endogenous), and a Phillips curve whose
slope is params['kappa_tight'] when the output gap exceeds params['y_kink']
(the kinked curve of Benigno and Eggertsson, 2023, in reduced form).
"""

from dataclasses import dataclass, field
from typing import Optional, Sequence, List
import math
import numpy as np


# =============================================================================
# Learners
# =============================================================================

class WindowLearner:
    """Two rules (target, last inflation); k-quarter loss window; Calvo updating.

    theta' = (1-eta) theta + eta * 1[L_CB <= L_BL + eps]   (hard switching)
    theta' = (1-eta) theta + eta / (1 + exp(gamma (L_CB - L_BL - eps)))  (softmax)
    """

    def __init__(self, k=3, eta=0.10, eps=6.25e-6, pi_star=0.005, gamma=None,
                 theta0=1.0, score_lag=1):
        self.k, self.eta, self.eps = int(k), eta, eps
        self.pi_star, self.gamma = pi_star, gamma
        self.theta = float(theta0)
        # score_lag = 1 scores the last-inflation rule on (pi_s - pi_{s-1})^2, as
        # in the paper; score_lag = 2 scores it on (pi_s - pi_{s-2})^2, the error
        # of the two-quarter-ahead forecast that the rule is used for.
        self.score_lag = int(score_lag)
        self.hist: List[float] = []

    def copy(self):
        c = WindowLearner(self.k, self.eta, self.eps, self.pi_star, self.gamma,
                          self.theta, self.score_lag)
        c.hist = list(self.hist)
        return c

    def seed(self, pi0):
        self.hist = [float(pi0)]

    def coeffs(self):
        return (self.theta * self.pi_star, 1.0 - self.theta, 0.0)

    def shares(self):
        return (self.theta, 1.0 - self.theta)

    def losses(self):
        h, n, ps = self.hist, len(self.hist), self.pi_star
        L_cb = sum((h[-(j + 1)] - ps) ** 2 for j in range(min(self.k, n)))
        g = self.score_lag
        L_bl = sum((h[-(j + 1)] - h[-(j + 1 + g)]) ** 2
                   for j in range(max(0, min(self.k, n - g))))
        return L_cb, L_bl

    def update(self, pi_t):
        self.hist.append(float(pi_t))
        if len(self.hist) > self.k + self.score_lag:
            del self.hist[0]
        L_cb, L_bl = self.losses()
        if self.gamma is None:
            p = 1.0 if L_cb <= L_bl + self.eps else 0.0
        else:
            x = max(-50.0, min(50.0, self.gamma * (L_cb - L_bl - self.eps)))
            p = 1.0 / (1.0 + math.exp(x))
        self.theta = min(1.0, max(0.0, (1 - self.eta) * self.theta + self.eta * p))


class DiscountLearner(WindowLearner):
    """Two rules; exponentially discounted losses with factor delta."""

    def __init__(self, delta=0.8, eta=0.10, eps=6.25e-6, pi_star=0.005,
                 gamma=None, theta0=1.0):
        super().__init__(1, eta, eps, pi_star, gamma, theta0)
        self.delta = delta
        self.L_cb = 0.0
        self.L_bl = 0.0

    def copy(self):
        c = DiscountLearner(self.delta, self.eta, self.eps, self.pi_star,
                            self.gamma, self.theta)
        c.hist, c.L_cb, c.L_bl = list(self.hist), self.L_cb, self.L_bl
        return c

    def losses(self):
        return self.L_cb, self.L_bl

    def update(self, pi_t):
        prev = self.hist[-1] if self.hist else None
        self.hist = [float(pi_t)]
        self.L_cb = self.delta * self.L_cb + (pi_t - self.pi_star) ** 2
        if prev is not None:
            self.L_bl = self.delta * self.L_bl + (pi_t - prev) ** 2
        if self.gamma is None:
            p = 1.0 if self.L_cb <= self.L_bl + self.eps else 0.0
        else:
            x = max(-50.0, min(50.0,
                               self.gamma * (self.L_cb - self.L_bl - self.eps)))
            p = 1.0 / (1.0 + math.exp(x))
        self.theta = min(1.0, max(0.0, (1 - self.eta) * self.theta + self.eta * p))


class ThreeRuleLearner:
    """Three rules: target (CB), last inflation (BL), trend (TF).

    TF forecast: pi_{t-1} + (pi_{t-1} - pi_{t-2}).
    The rule with the lowest loss plus complexity cost wins; ties go to the
    simpler rule. Costs: 0 for CB, eps_bl for BL, eps_tf for TF. With gamma
    set, choice is logit in loss plus cost.
    """

    def __init__(self, k=3, eta=0.10, eps_bl=6.25e-6, eps_tf=1.25e-5,
                 pi_star=0.005, cb0=1.0, bl0=0.0, gamma=None):
        self.k, self.eta = int(k), eta
        self.eps_bl, self.eps_tf, self.pi_star = eps_bl, eps_tf, pi_star
        self.cb, self.bl = float(cb0), float(bl0)
        self.tf = 1.0 - self.cb - self.bl
        self.gamma = gamma
        self.hist: List[float] = []

    def copy(self):
        c = ThreeRuleLearner(self.k, self.eta, self.eps_bl, self.eps_tf,
                             self.pi_star, self.cb, self.bl, self.gamma)
        c.hist = list(self.hist)
        return c

    def seed(self, pi0):
        self.hist = [float(pi0)]

    def coeffs(self):
        return (self.cb * self.pi_star, self.bl + 2.0 * self.tf, -self.tf)

    def shares(self):
        return (self.cb, self.bl, self.tf)

    def losses(self):
        h, n, ps = self.hist, len(self.hist), self.pi_star
        L_cb = sum((h[-(j + 1)] - ps) ** 2 for j in range(min(self.k, n)))
        L_bl = sum((h[-(j + 1)] - h[-(j + 2)]) ** 2
                   for j in range(min(self.k, n - 1)))
        L_tf = sum((h[-(j + 1)] - 2 * h[-(j + 2)] + h[-(j + 3)]) ** 2
                   for j in range(min(self.k, n - 2)))
        if n < 3:
            L_tf = L_bl  # not enough history to rank the trend rule
        return L_cb, L_bl, L_tf

    def update(self, pi_t):
        self.hist.append(float(pi_t))
        if len(self.hist) > self.k + 2:
            del self.hist[0]
        L_cb, L_bl, L_tf = self.losses()
        adj = (L_cb, L_bl + self.eps_bl, L_tf + self.eps_tf)
        if self.gamma is None:
            win = 0
            if adj[1] < adj[win]:
                win = 1
            if adj[2] < adj[win]:
                win = 2
            p = [float(win == j) for j in range(3)]
        else:   # logit choice over the three rules
            m = min(adj)
            w = [math.exp(-min(700.0, self.gamma * (a - m))) for a in adj]
            tot = sum(w)
            p = [x / tot for x in w]
        e = self.eta
        self.cb = (1 - e) * self.cb + e * p[0]
        self.bl = (1 - e) * self.bl + e * p[1]
        self.tf = 1.0 - self.cb - self.bl


class ExperienceLearner:
    """Three rules: target (CB), experience (EX), last inflation (BL).

    The experience rule forecasts a slow-moving average of past inflation,
    m_t = (1 - g) m_{t-1} + g pi_{t-1}, as in learning from experience. It is an
    anchor that agents built themselves: it does not respond to last quarter's
    inflation, but it drifts toward whatever inflation has been delivered.
    Losses over a k-quarter window; cost 0 for CB, eps_ex for EX, eps_bl for
    BL; logit choice if gamma is set, otherwise the lowest loss wins.
    """

    def __init__(self, k=3, eta=0.10, eps_ex=6.25e-6, eps_bl=6.25e-6,
                 pi_star=0.005, cb0=1.0, ex0=0.0, gain=0.03, m0=None, gamma=None):
        self.k, self.eta = int(k), eta
        self.eps_ex, self.eps_bl, self.pi_star = eps_ex, eps_bl, pi_star
        self.cb, self.ex = float(cb0), float(ex0)
        self.bl = 1.0 - self.cb - self.ex
        self.gain, self.gamma = gain, gamma
        self.m = pi_star if m0 is None else float(m0)
        self.last = None
        self.err = []            # per-period squared errors (cb, ex, bl)

    def copy(self):
        c = ExperienceLearner(self.k, self.eta, self.eps_ex, self.eps_bl,
                              self.pi_star, self.cb, self.ex, self.gain, self.m,
                              self.gamma)
        c.last, c.err = self.last, list(self.err)
        return c

    def seed(self, pi0):
        self.last = float(pi0)

    def coeffs(self):
        return (self.cb * self.pi_star + self.ex * self.m, self.bl, 0.0)

    def shares(self):
        return (self.cb, self.ex, self.bl)

    def update(self, pi_t):
        pi_t = float(pi_t)
        self.err.append(((pi_t - self.pi_star) ** 2, (pi_t - self.m) ** 2,
                         (pi_t - self.last) ** 2))
        if len(self.err) > self.k:
            del self.err[0]
        L = [sum(e[j] for e in self.err) for j in range(3)]
        adj = (L[0], L[1] + self.eps_ex, L[2] + self.eps_bl)
        if self.gamma is None:
            win = min(range(3), key=lambda j: (adj[j], j))
            p = [float(win == j) for j in range(3)]
        else:
            mn = min(adj)
            w = [math.exp(-min(700.0, self.gamma * (a - mn))) for a in adj]
            tot = sum(w)
            p = [x / tot for x in w]
        e = self.eta
        self.cb = (1 - e) * self.cb + e * p[0]
        self.ex = (1 - e) * self.ex + e * p[1]
        self.bl = 1.0 - self.cb - self.ex
        self.m = (1 - self.gain) * self.m + self.gain * pi_t
        self.last = pi_t


# =============================================================================
# Result container
# =============================================================================

@dataclass
class SolveResult:
    pi: np.ndarray
    y: np.ndarray
    i: np.ndarray
    theta: np.ndarray            # share on the target rule
    shares: np.ndarray           # all rule shares, T x n_rules
    u: np.ndarray
    converged: bool = True       # every extended-path solve converged
    n_solves: int = 0
    n_failed: int = 0
    max_resid: float = 0.0
    iterations: int = 0

    @property
    def T(self):
        return len(self.pi)


# =============================================================================
# Core
# =============================================================================

def _ar1(innov, rho, T):
    x = np.zeros(T)
    if innov is None:
        return x
    e = np.zeros(T)
    n = min(T, len(innov))
    e[:n] = np.asarray(innov, dtype=float)[:n]
    x[0] = e[0]
    for t in range(1, T):
        x[t] = rho * x[t - 1] + e[t]
    return x


def _path_solve(coef, pim1, pim2, u0, r0, v0, rho_u, rho_r, rho_v,
                phi_pi, phi_y, P, zlb=None, tight=None):
    """Exact solution of the linear system for a given BR-coefficient path.

    coef: list of (a, b, c) for s = 0..H-1 (relative to the current date)
    phi_pi, phi_y: lists of length H
    zlb: optional list of bools; where True the nominal rate is zero
    tight: optional list of bools; where True the Phillips curve has slope
        kappa_tight above the kink y_kink
    Returns lists pi[0..H-1], y[0..H-1].
    """
    beta, kappa, sigma, lam = P['beta'], P['kappa'], P['sigma'], P['lam']
    ps, rnb = P['pi_star'], P['rn_bar']
    H = len(coef)
    # decision rule for s+1: pi' = P1 pi_s + P2 pi_{s-1} + P0, y' likewise
    P1 = P2 = Y1 = Y2 = Y0 = 0.0
    P0 = ps
    rules = [None] * H
    us = [u0 * rho_u ** s for s in range(H)]
    rs = [r0 * rho_r ** s for s in range(H)]
    vs = [v0 * rho_v ** s for s in range(H)]
    for s in range(H - 1, -1, -1):
        a, b, c = coef[s]
        fp, fy = phi_pi[s], phi_y[s]
        # i_s - rn_s = gap_const + fp pi_s + fy y_s
        gap_const = ps * (1 - fp) + vs[s] - rs[s]
        if zlb is not None and zlb[s]:
            fp, fy = 0.0, 0.0
            gap_const = -rnb - rs[s]            # i_s = 0
        kap, pc_const = kappa, 0.0
        if tight is not None and tight[s]:
            kap = P['kappa_tight']
            pc_const = -(kap - kappa) * P['y_kink']
        e1 = lam * P1
        e2 = lam * P2 + (1 - lam) * b
        e3 = (1 - lam) * c
        e0 = lam * P0 + (1 - lam) * a
        m11 = 1.0 - beta * e1
        m12 = -kap
        m21 = sigma * fp - Y1 - sigma * e1
        m22 = 1.0 + sigma * fy
        det = m11 * m22 - m12 * m21
        r11, r12 = beta * e2, beta * e3
        r10 = (1 - beta) * ps + beta * e0 + us[s] + pc_const
        r21, r22 = Y2 + sigma * e2, sigma * e3
        # natural rate rn_s = rn_bar + rs[s]
        r20 = Y0 + sigma * e0 - sigma * gap_const
        nP1 = (m22 * r11 - m12 * r21) / det
        nP2 = (m22 * r12 - m12 * r22) / det
        nP0 = (m22 * r10 - m12 * r20) / det
        nY1 = (-m21 * r11 + m11 * r21) / det
        nY2 = (-m21 * r12 + m11 * r22) / det
        nY0 = (-m21 * r10 + m11 * r20) / det
        P1, P2, P0, Y1, Y2, Y0 = nP1, nP2, nP0, nY1, nY2, nY0
        rules[s] = (P1, P2, P0, Y1, Y2, Y0)
    pi, y = [0.0] * H, [0.0] * H
    l1, l2 = pim1, pim2
    for s in range(H):
        p1, p2, p0, y1, y2, y0 = rules[s]
        pi[s] = p1 * l1 + p2 * l2 + p0
        y[s] = y1 * l1 + y2 * l2 + y0
        l2, l1 = l1, pi[s]
    return pi, y


def _regimes(pi, y, v0, rho_v, phi_pi, phi_y, P):
    """Regimes implied by a path: zero lower bound binding, labour market tight."""
    H = len(pi)
    zlb = tight = None
    if P.get('zlb'):
        ps, rnb = P['pi_star'], P['rn_bar']
        zlb = [rnb + ps + phi_pi[s] * (pi[s] - ps) + phi_y[s] * y[s]
               + v0 * rho_v ** s < 0.0 for s in range(H)]
    if P.get('kappa_tight') is not None:
        tight = [y[s] > P['y_kink'] for s in range(H)]
    return zlb, tight


def _extended_path(learner, pim1, pim2, u0, r0, v0, rho_u, rho_r, rho_v,
                   phi_pi, phi_y, P, tol=1e-11, max_iter=400, freeze=False):
    """Fixed point on the path of BR coefficients and, if the model has a zero
    lower bound or a kinked Phillips curve, on the path of regimes.

    freeze=True plans as if the shares stayed where they are: the first pass of
    the iteration, with no fixed point on the share path."""
    H = len(phi_pi)
    piecewise = bool(P.get('zlb')) or P.get('kappa_tight') is not None
    rational = P['lam'] >= 1.0
    c0 = (P['pi_star'], 0.0, 0.0) if rational else learner.coeffs()
    coef = [c0] * H
    if P.get('start_guess') is not None and not rational:
        # start the iteration from another path of shares (two-rule learners
        # only); used to check that the fixed point does not depend on the start
        g = float(P['start_guess'])
        coef = [c0] + [(g * P['pi_star'], 1.0 - g, 0.0)] * (H - 1)
    zlb = [False] * H if P.get('zlb') else None
    tight = [False] * H if P.get('kappa_tight') is not None else None
    resid = 0.0
    for it in range(1, max_iter + 1):
        pi, y = _path_solve(coef, pim1, pim2, u0, r0, v0, rho_u, rho_r, rho_v,
                            phi_pi, phi_y, P, zlb, tight)
        if rational or freeze:
            new, resid = coef, 0.0
        else:
            L = learner.copy()
            new = [c0] * H
            for s in range(H - 1):
                L.update(pi[s])
                new[s + 1] = L.coeffs()
            resid = max(max(abs(n[0] - o[0]) / max(P['pi_star'], 1e-12),
                            abs(n[1] - o[1]), abs(n[2] - o[2]))
                        for n, o in zip(new, coef))
        same = True
        if piecewise:
            nz, nt = _regimes(pi, y, v0, rho_v, phi_pi, phi_y, P)
            same = (nz == zlb) and (nt == tight)
            zlb, tight = nz, nt
        if resid < tol and same:
            return pi, y, True, resid, it
        if it > 60:   # switching sequences can cycle: damp the update
            w = 0.5 if it <= 200 else 0.2
            coef = [tuple(w * n[j] + (1 - w) * o[j] for j in range(3))
                    for n, o in zip(new, coef)]
        else:
            coef = new
    return pi, y, False, max(resid, 0.0 if same else 1.0), max_iter


def _naive_step(learner, pim1, pim2, u0, r0, v0, rho_u, rho_r, rho_v,
                phi_pi, phi_y, P):
    """One quarter with naive rational agents.

    They forecast inflation and output as if everybody were rational: their
    forecasts are those of the textbook model for the shocks now present.
    Output expectations are these forecasts for everybody. The boundedly
    rational agents forecast inflation with their own rules as always.
    """
    if P.get('zlb') or P.get('kappa_tight') is not None:
        raise NotImplementedError('naive rational agents: linear model only')
    Q = dict(P); Q['lam'] = 1.0
    tb_pi, tb_y = _path_solve([(P['pi_star'], 0.0, 0.0)] * len(phi_pi), pim1, pim2,
                              u0, r0, v0, rho_u, rho_r, rho_v, phi_pi, phi_y, Q)
    a, b, c = learner.coeffs()
    lam, ps = P['lam'], P['pi_star']
    ebar = lam * tb_pi[1] + (1 - lam) * (a + b * pim1 + c * pim2)
    fp, fy = phi_pi[0], phi_y[0]
    m11, m12 = 1.0, -P['kappa']
    m21, m22 = P['sigma'] * fp, 1.0 + P['sigma'] * fy
    r1 = (1 - P['beta']) * ps + P['beta'] * ebar + u0
    r2 = tb_y[1] + P['sigma'] * ebar - P['sigma'] * (ps * (1 - fp) + v0 - r0)
    det = m11 * m22 - m12 * m21
    return (m22 * r1 - m12 * r2) / det, (-m21 * r1 + m11 * r2) / det


def solve(params, T, eu=None, er=None, ev=None, rho_u=None, rho_r=None,
          rho_v=None, learner=None, theta0=1.0, pi0=None, phi_pi_path=None,
          phi_y_path=None, horizon=160, always_resolve=False, seed=True,
          knowledge='switching'):
    """Simulate T quarters. Index 0 is the initial condition.

    knowledge : what the rational agents know.
        'switching' (the paper's model): the rules of the others and how the
            shares on them will move.
        'others': the rules of the others and the current shares, but they
            plan as if the shares stayed where they are, and plan again every
            quarter.
        'naive': nothing about the others. They forecast as if everybody were
            rational (the thesis's naive version).

    eu, er, ev : innovations to the cost-push, natural-rate and policy shocks.
        Shocks follow x_t = rho x_{t-1} + e_t. er is in deviations from rn_bar.
    learner : a learner instance; default is the two-rule window learner built
        from params with initial share theta0.
    pi0 : initial inflation (default: target).
    phi_pi_path, phi_y_path : announced policy paths (length T; last value is
        held beyond T). phi = 0 in both gives an interest-rate peg at neutral.
    seed : set False when the learner already carries an inflation history
        (for example after `learner.update` was fed a past episode).
    """
    P = dict(beta=params['beta'], kappa=params['kappa'], sigma=params['sigma'],
             lam=params.get('lambda_fire', 0.35), pi_star=params['pi_star'],
             rn_bar=params['rn_bar'], zlb=bool(params.get('zlb', False)),
             kappa_tight=params.get('kappa_tight'),
             y_kink=params.get('y_kink', 0.0),
             start_guess=params.get('start_guess'))
    ps = P['pi_star']
    rho_u = params.get('rho_u', 0.5) if rho_u is None else rho_u
    rho_r = params.get('rho_r', 0.9) if rho_r is None else rho_r
    rho_v = params.get('rho_v', 0.0) if rho_v is None else rho_v
    if learner is None:
        learner = WindowLearner(params['k'], params['eta'], params['epsilon'],
                                ps, params.get('gamma'), theta0)
    pi0 = ps if pi0 is None else pi0
    if seed:
        learner.seed(pi0)

    def _pad(path, default):
        if path is None:
            return [default] * (T + horizon)
        p = [float(x) for x in path][:T]
        p += [p[-1]] * (T + horizon - len(p))
        return p
    fpi = _pad(phi_pi_path, params['phi_pi'])
    fy = _pad(phi_y_path, params['phi_y'])

    u, r, v = _ar1(eu, rho_u, T), _ar1(er, rho_r, T), _ar1(ev, rho_v, T)
    inn = np.zeros(T, dtype=bool)
    for e in (eu, er, ev):
        if e is not None:
            n = min(T, len(e))
            inn[:n] |= np.asarray(e, dtype=float)[:n] != 0.0

    n_sh = len(learner.shares())
    pi, y, i = np.zeros(T), np.zeros(T), np.zeros(T)
    shares = np.zeros((T, n_sh))
    pi[0], y[0], i[0] = pi0, 0.0, P['rn_bar'] + ps
    shares[0] = learner.shares()
    plan_pi = plan_y = None
    plan_t0 = 0
    ok, n_solves, n_failed, max_resid, iters = True, 0, 0, 0.0, 0
    if knowledge not in ('switching', 'others', 'naive'):
        raise ValueError(knowledge)
    if knowledge == 'others':
        always_resolve = True
    for t in range(1, T):
        if knowledge == 'naive' and P['lam'] < 1.0:
            pim1 = pi[t - 1]
            pim2 = pi[t - 2] if t >= 2 else pi0
            pi[t], y[t] = _naive_step(learner, pim1, pim2, u[t], r[t], v[t],
                                      rho_u, rho_r, rho_v,
                                      fpi[t:t + horizon], fy[t:t + horizon], P)
            i[t] = P['rn_bar'] + ps + fpi[t] * (pi[t] - ps) + fy[t] * y[t] + v[t]
            learner.update(pi[t])
            shares[t] = learner.shares()
            n_solves += 1
            continue
        if (plan_pi is None or inn[t] or always_resolve
                or t - plan_t0 >= len(plan_pi)):
            pim1 = pi[t - 1]
            pim2 = pi[t - 2] if t >= 2 else pi0
            plan_pi, plan_y, conv, resid, it = _extended_path(
                learner, pim1, pim2, u[t], r[t], v[t], rho_u, rho_r, rho_v,
                fpi[t:t + horizon], fy[t:t + horizon], P,
                freeze=(knowledge == 'others'))
            plan_t0 = t
            n_solves += 1
            iters = max(iters, it)
            if not conv:
                ok = False
                n_failed += 1
                max_resid = max(max_resid, resid)
        j = t - plan_t0
        pi[t], y[t] = plan_pi[j], plan_y[j]
        i[t] = P['rn_bar'] + ps + fpi[t] * (pi[t] - ps) + fy[t] * y[t] + v[t]
        if P['zlb']:
            i[t] = max(0.0, i[t])
        learner.update(pi[t])
        shares[t] = learner.shares()
    return SolveResult(pi=pi, y=y, i=i, theta=shares[:, 0].copy(), shares=shares,
                       u=u, converged=ok, n_solves=n_solves, n_failed=n_failed,
                       max_resid=max_resid, iterations=iters)


def welfare(res: SolveResult, pi_star=0.005, weight_y=0.25, start=1):
    """Average quadratic loss (pi - pi*)^2 + weight_y y^2 from `start` on."""
    d = res.pi[start:] - pi_star
    return float(np.mean(d ** 2 + weight_y * res.y[start:] ** 2))


class BayesLearner:
    """Beta-Bernoulli weight on the target rule (Appendix E alternative)."""

    def __init__(self, alpha0=5.0, beta0=5.0, eps=6.25e-6, pi_star=0.005):
        self.alpha, self.beta = float(alpha0), float(beta0)
        self.eps, self.pi_star = eps, pi_star
        self.hist: List[float] = []

    def copy(self):
        c = BayesLearner(self.alpha, self.beta, self.eps, self.pi_star)
        c.hist = list(self.hist)
        return c

    def seed(self, pi0):
        self.hist = [float(pi0)]

    @property
    def w(self):
        return self.alpha / (self.alpha + self.beta)

    def coeffs(self):
        return (self.w * self.pi_star, 1.0 - self.w, 0.0)

    def shares(self):
        return (self.w, 1.0 - self.w)

    def update(self, pi_t):
        prev = self.hist[-1]
        self.hist = [float(pi_t)]
        if (pi_t - self.pi_star) ** 2 <= (pi_t - prev) ** 2 + self.eps:
            self.alpha += 1.0
        else:
            self.beta += 1.0


def innovations_for_levels(levels, rho):
    """Innovations that hold the shock at the given nonzero levels.

    Where `levels` is nonzero the shock equals that level; elsewhere it decays
    at rate rho. Agents still expect decay each quarter, so a sustained shock
    is a sequence of surprises.
    """
    L = np.asarray(levels, dtype=float)
    e, u = np.zeros(len(L)), 0.0
    for t in range(len(L)):
        if L[t] != 0.0:
            e[t] = L[t] - rho * u
        u = rho * u + e[t]
    return e
