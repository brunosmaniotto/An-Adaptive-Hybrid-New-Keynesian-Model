"""A variant in which output expectations switch too.

In the paper every agent forecasts output rationally and only inflation
forecasts are behavioural. Here the boundedly rational agents use their rule
for both variables, as in Hommes and Lustenhouwer (2019): an agent on the
target rule expects inflation at the target and a zero output gap, and an
agent on the last-observation rule expects last quarter's inflation and last
quarter's output gap. The share on each rule is chosen as in the paper, from
the inflation errors of the two rules. Rational agents know all of it.

With x_t = (inflation gap, output gap), b_t = (1 - lambda)(1 - theta_{t-1}) and
mu = lambda + (1 - omega)(1 - lambda):

  pi_t = beta [lambda E pi_{t+1} + b_t pi_{t-1}] + kappa y_t + u_t
  y_t  = mu E y_{t+1} + omega b_t y_{t-1}
         - sigma (phi_pi pi_t + phi_y y_t + v_t - r_t - lambda E pi_{t+1} - b_t pi_{t-1})

omega = 1 is the variant and omega = 0 the model of the paper, which this
module then reproduces (checked in output_switching.py). Linear model, two
rules, surprise shocks, perfect foresight afterwards, terminal condition at
the target, fixed point on the path of the share: the algorithm of solver.py
with a two-by-two matrix recursion in place of its scalar one.
"""
from dataclasses import dataclass
import numpy as np


@dataclass
class Result:
    pi: np.ndarray
    y: np.ndarray
    theta: np.ndarray
    converged: bool


def _plan(theta_path, x_prev, u0, r0, v0, rho_u, rho_r, rho_v, fpi, fy, P, omega):
    beta, kappa, sigma, lam = P['beta'], P['kappa'], P['sigma'], P['lambda_fire']
    H = len(theta_path)
    mu = lam + (1 - omega) * (1 - lam)
    A, c = np.zeros((2, 2)), np.zeros(2)
    rules = [None] * H
    for s in range(H - 1, -1, -1):
        b = (1 - lam) * (1 - theta_path[s])
        u, r, v = u0 * rho_u ** s, r0 * rho_r ** s, v0 * rho_v ** s
        M = np.array([[1 - beta * lam * A[0, 0], -beta * lam * A[0, 1] - kappa],
                      [sigma * fpi[s] - mu * A[1, 0] - sigma * lam * A[0, 0],
                       1 + sigma * fy[s] - mu * A[1, 1] - sigma * lam * A[0, 1]]])
        R = np.array([[beta * b, 0.0], [sigma * b, omega * b]])
        k = np.array([beta * lam * c[0] + u, mu * c[1] + sigma * lam * c[0] - sigma * (v - r)])
        Mi = np.linalg.inv(M)
        A, c = Mi @ R, Mi @ k
        rules[s] = (A, c)
    xs = np.zeros((H, 2))
    x = np.array(x_prev, dtype=float)
    for s in range(H):
        x = rules[s][0] @ x + rules[s][1]
        xs[s] = x
    return xs


def solve_both(P, T, learner, eu=None, er=None, ev=None, rho_u=0.0, rho_r=0.0, rho_v=0.0,
               pi0=None, phi_pi_path=None, omega=1.0, horizon=160, tol=1e-11, max_iter=400):
    """Simulate T quarters. `learner` is a solver.WindowLearner that already
    carries its inflation history (call learner.seed first)."""
    ps = P['pi_star']
    pi0 = ps if pi0 is None else pi0

    def pad(path, default):
        p = [default] * (T + horizon) if path is None else [float(z) for z in path][:T]
        return p + [p[-1]] * (T + horizon - len(p))
    fpi, fy = pad(phi_pi_path, P['phi_pi']), pad(None, P['phi_y'])
    sh = {}
    for name, e, rho in (('u', eu, rho_u), ('r', er, rho_r), ('v', ev, rho_v)):
        z, lvl = np.zeros(T), 0.0
        for t in range(T):
            lvl = rho * lvl + (float(e[t]) if e is not None and t < len(e) else 0.0)
            z[t] = lvl
        sh[name] = z
    inn = np.zeros(T, dtype=bool)
    for e in (eu, er, ev):
        if e is not None:
            n = min(T, len(e)); inn[:n] |= np.asarray(e, dtype=float)[:n] != 0.0
    pi, y, theta = np.zeros(T), np.zeros(T), np.zeros(T)
    pi[0], theta[0] = pi0, learner.theta
    plan, t0, ok = None, 0, True
    for t in range(1, T):
        if plan is None or inn[t] or t - t0 >= horizon:
            x_prev = (pi[t - 1] - ps, y[t - 1])
            path = [learner.theta] * horizon          # theta_{s-1} for s = t .. t+H-1
            for it in range(max_iter):
                xs = _plan(path, x_prev, sh['u'][t], sh['r'][t], sh['v'][t], rho_u, rho_r, rho_v,
                           fpi[t:t + horizon], fy[t:t + horizon], P, omega)
                L = learner.copy()
                new = [L.theta]
                for s in range(horizon - 1):
                    L.update(xs[s, 0] + ps)
                    new.append(L.theta)
                resid = max(abs(a - b) for a, b in zip(new, path))
                if resid < tol:
                    break
                w = 1.0 if it < 60 else 0.5
                path = [w * a + (1 - w) * b for a, b in zip(new, path)]
            else:
                ok = False
            plan, t0 = xs, t
        j = t - t0
        pi[t], y[t] = plan[j, 0] + ps, plan[j, 1]
        learner.update(pi[t])
        theta[t] = learner.theta
    return Result(pi=pi, y=y, theta=theta, converged=ok)
