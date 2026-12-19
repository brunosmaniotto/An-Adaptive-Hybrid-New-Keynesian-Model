"""c03. Proposition 1, checked without the authors' code (code/models/stability.py is not imported).

(a) The algebra of the proof, symbolically: the cubic's coefficients, identity (A.3),
    the bound S > R, and R at t = 1 + u.
(b) Root count by a generalized eigenvalue problem built from equations (1)-(3)
    and (7) of the paper, on random draws that include the boundary cases
    lambda = 0, lambda = 1, theta = 0, theta = 1, phi_y = 0, phi_pi = 0.
(c) The split of the reversed inequality into "none" and "many" at phi_pi = 0.
(d) The numbers quoted in the text: frontier at theta = 0, 0.1, 0.2; theta*; 2 percent.

Run:  python referee/draft-15/checks/c03_prop1.py
"""
import numpy as np
import sympy as sp
from scipy.linalg import eig

# ---------------------------------------------------------------- (a)
be, la, b, ka, si, fp, fy, z = sp.symbols('beta lambda b kappa sigma phi_pi phi_y z', positive=True)
a = 1 + si * fy + si * ka / be
poly = sp.expand(((be * la * z ** 2 - z + be * b) * (z - a) + ka * si * (fp - 1 / be) * z) / (be * la))
t, u, m = 1 / (be * la), b / la, 1 + si * fy + si * ka * fp
A2, A1, A0 = -(a + t), m * t + u, -a * u
assert sp.simplify(poly - (z ** 3 + A2 * z ** 2 + A1 * z + A0)) == 0
B = la + b
lhs = be * la * (1 + A2 + A1 + A0)
assert sp.simplify(lhs - si * (ka * (fp - B) + (1 - be * B) * fy)) == 0
S = A0 ** 2 - A0 * A2 + A1 - 1
aa, tt, uu, mm = sp.symbols('a t u m')
S2 = (aa * uu) ** 2 - aa * uu * (aa + tt) + mm * tt + uu - 1
R = -aa ** 2 * uu * (1 - uu) + tt * (1 - aa * uu) + (1 + uu) * (aa - 1) + uu - 1
# S - R = t*(m - 1) - (1+u)(a-1), positive exactly when (9) holds (m t > t + (1+u)(a-1))
assert sp.simplify(S2 - R - (mm * tt - tt - (1 + uu) * (aa - 1))) == 0
assert sp.simplify(R.subs(tt, 1 + uu) - (1 - uu) * (aa - 1) * (1 - aa * uu)) == 0
print("(a) algebra of the proof: cubic, identity (A.3), S - R, R at t = 1+u all verified symbolically")


# ---------------------------------------------------------------- (b)
def count(beta, sigma, kappa, lam, theta, phi_pi, phi_y):
    """Unstable roots and number of non-predetermined variables.
    State x_t = (pi_{t-1}, pi_t, y_t);  A E x_{t+1} = Bm x_t."""
    bb = (1 - lam) * (1 - theta)
    A = np.zeros((3, 3)); Bm = np.zeros((3, 3))
    A[0, 0] = 1; Bm[0, 1] = 1
    # PC: pi_t = beta(lam E pi_{t+1} + bb pi_{t-1}) + kappa y_t
    A[1, 1] = beta * lam; Bm[1, 1] = 1; Bm[1, 0] = -beta * bb; Bm[1, 2] = -kappa
    # IS: y_t = E y_{t+1} - sigma(phi_pi pi_t + phi_y y_t - lam E pi_{t+1} - bb pi_{t-1})
    A[2, 2] = 1; A[2, 1] = sigma * lam
    Bm[2, 2] = 1 + sigma * phi_y; Bm[2, 1] = sigma * phi_pi; Bm[2, 0] = -sigma * bb
    w = eig(Bm, A, right=False)
    mod = np.abs(w)
    mod[~np.isfinite(mod)] = np.inf
    return mod


rng = np.random.default_rng(20261214)
N = 60000
agree = skip = 0
kinds = {}
for n in range(N):
    beta = rng.uniform(0.9, 0.999); sigma = rng.uniform(0.1, 6.5); kappa = 10 ** rng.uniform(-2.5, 0)
    lam = rng.choice([0.0, 1.0, rng.uniform(0, 1)], p=[0.05, 0.05, 0.9])
    theta = rng.choice([0.0, 1.0, rng.uniform(0, 1)], p=[0.05, 0.05, 0.9])
    phi_pi = rng.choice([0.0, rng.uniform(0, 3)], p=[0.1, 0.9])
    phi_y = rng.choice([0.0, rng.uniform(0, 1)], p=[0.1, 0.9])
    Bc = 1 - (1 - lam) * theta
    margin = phi_pi + (1 - beta * Bc) / kappa * phi_y - Bc
    mod = count(beta, sigma, kappa, lam, theta, phi_pi, phi_y)
    if abs(margin) < 1e-6 or np.any(np.abs(mod[np.isfinite(mod)] - 1) < 1e-7):
        skip += 1
        continue
    # two non-predetermined variables (pi_t, y_t) need two roots outside the unit circle.
    # infinite roots (lambda = 0 makes A singular) count as outside.
    n_out = int((mod > 1).sum())
    unique = n_out == 2
    kind = 'unique' if n_out == 2 else ('many' if n_out < 2 else 'none')
    agree += int(unique == (margin > 0))
    kinds[(margin > 0, kind)] = kinds.get((margin > 0, kind), 0) + 1
print(f"(b) {N} draws, {skip} too close to the frontier, agreement in {agree} of {N - skip}")
print("    (condition holds, outcome): count ->", kinds)

# ---------------------------------------------------------------- (c), (d)
cal = dict(beta=0.99, sigma=1.0, kappa=0.024)
lam, phy = 0.35, 0.125
for th in (0.0, 0.1, 0.2):
    Bc = 1 - (1 - lam) * th
    print(f"(d) smallest stabilizing phi_pi at theta={th}: {Bc - (1 - cal['beta'] * Bc) / cal['kappa'] * phy:.3f}")
Bs = (phy / cal['kappa']) / (1 + cal['beta'] * phy / cal['kappa'])
print(f"(d) theta* = {(1 - Bs) / (1 - lam):.4f};  condition at phi_y=0 at the resting share: phi_pi > {1 - 0.65 / (1 + np.exp(-2.5)):.3f}")
prev = None
for th in np.arange(0.0, 0.2401, 0.005):
    mod = count(**cal, lam=lam, theta=th, phi_pi=0.0, phi_y=phy)
    n_out = int((mod > 1).sum())
    kind = 'unique' if n_out == 2 else ('many' if n_out < 2 else 'none')
    if kind != prev:
        print(f"(c) phi_pi=0, phi_y=0.125: from theta={th:.3f}: {kind}")
        prev = kind
prev = None
for th in np.arange(0.0, 1.0001, 0.01):
    mod = count(**cal, lam=lam, theta=th, phi_pi=0.0, phi_y=0.0)
    n_out = int((mod > 1).sum())
    kind = 'unique' if n_out == 2 else ('many' if n_out < 2 else 'none')
    if kind != prev:
        print(f"(c) phi_pi=0, phi_y=0: from theta={th:.2f}: {kind}")
        prev = kind
# how much of "any response to inflation will do" rests on the flat Phillips curve
for kappa in (0.024, 0.05, 0.1275, 0.172, 0.3):
    Bs = (phy / kappa) / (1 + 0.99 * phy / kappa)
    ths = (1 - Bs) / (1 - lam)
    print(f"    kappa={kappa}: theta* = {ths:.2f}  (resting share 0.92) -> phi_pi=0 determinate at rest: {ths < 0.924}")
