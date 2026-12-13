"""Wave 1 survival check: recompute every headline claim with the unified solver.

Run from the project root:

    python code/diagnostics/wave1_survival.py [epsilon] [g]

g, if given, switches the baseline to logit switching with intensity of choice
gamma = g / epsilon (so at equal losses the target rule is chosen with
probability 1 / (1 + exp(-g))). Without g the baseline is winner-takes-all.
"""
import sys, pickle
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'code' / 'models'))
from parameters import get_default_params
from solver import solve, innovations_for_levels, WindowLearner, DiscountLearner

EPS = float(sys.argv[1]) if len(sys.argv) > 1 else 6.25e-6
G = float(sys.argv[2]) if len(sys.argv) > 2 else None
GAMMA = None if G is None else G / EPS
A = lambda x: 400 * x
PS = 0.005
FAILS = []

def P(**kw):
    p = get_default_params(); p['epsilon'] = EPS; p['gamma'] = GAMMA; p.update(kw); return p

def S(name, p, T, **kw):
    r = solve(p, T, **kw)
    if not r.converged:
        FAILS.append((name, r.n_failed, r.n_solves, r.max_resid))
    return r

def loss(r, wy, start=1, end=None):
    d = r.pi[start:end] - PS
    return float(np.sum(d ** 2 + wy * r.y[start:end] ** 2))

print(f"=== epsilon = {EPS:g}, switching = {'hard' if G is None else f'logit g={G:g}'} ===")
# C. Oil shocks
for th in (0.2, 1.0):
    e = np.zeros(25); e[1] = 0.01
    r = S('oil', P(), 25, eu=e, rho_u=0.7, theta0=th)
    print(f"oil th0={th}: peak {A(r.pi.max()):.1f}%  min theta {r.theta.min():.2f}  quarters>3% {int((A(r.pi) > 3).sum())}")
# D. Great Moderation
np.random.seed(123); e = np.random.normal(0, 0.0006, 100)
a = S('gm', P(), 100, eu=e, rho_u=0.3, theta0=0.95); n = S('gm', P(lambda_fire=1.0), 100, eu=e, rho_u=0.3)
print(f"great moderation: corr {np.corrcoef(a.pi, n.pi)[0,1]:.2f}  sd AD {A(a.pi).std():.2f} NK {A(n.pi).std():.2f}  min theta {a.theta.min():.2f}  max gap {np.abs(A(a.pi-n.pi)).max():.2f}pp")
# E. Missing disinflation: cost-push (paper) and demand (natural-rate) versions
e = np.zeros(60); e[4] = -0.005
a = S('md', P(), 60, eu=e, rho_u=0.7, theta0=0.95); n = S('md', P(lambda_fire=1.0), 60, eu=e, rho_u=0.7)
print(f"missing disinflation, cost-push: min inflation AD {A(a.pi.min()):.1f}% NK {A(n.pi.min()):.1f}%  min theta {a.theta.min():.2f}")
for th in (0.95, 0.2):
    e = np.zeros(60); e[4] = -0.02
    a = S('md', P(), 60, er=e, rho_r=0.9, theta0=th); n = S('md', P(lambda_fire=1.0), 60, er=e, rho_r=0.9)
    print(f"missing disinflation, demand shock th0={th}: min inflation AD {A(a.pi.min()):.2f}% NK {A(n.pi.min()):.2f}%  min y AD {100*a.y.min():.1f}% NK {100*n.y.min():.1f}%  min theta {a.theta.min():.2f}")
# F. Post-pandemic
e = np.zeros(80); e[4] = 0.007; e[6] = 0.005; e[8] = 0.006
for th, phi in ((0.6, 1.1), (0.95, 1.1), (0.6, 1.5), (0.95, 1.5)):
    a = S('pp', P(phi_pi=phi), 80, eu=e, rho_u=0.84, theta0=th); n = S('pp', P(phi_pi=phi, lambda_fire=1.0), 80, eu=e, rho_u=0.84)
    d = A(a.pi - n.pi); cross = [t for t in range(10, 80) if d[t] > 0 and d[t-1] <= 0]
    print(f"post-pandemic th0={th} phi={phi}: peak AD {A(a.pi.max()):.1f}% NK {A(n.pi.max()):.1f}%  min theta {a.theta.min():.2f}  crossover q {cross[:1]}  quarters>3% AD {int((A(a.pi)>3).sum())} NK {int((A(n.pi)>3).sum())}")
# N. Lambda comparison
for nm, lev, rho in (('single 0.5% rho .8', [0.005], 0.8), ('0.75% x 12q', [0.0075]*12, 0.0)):
    L = np.zeros(60); L[5:5+len(lev)] = lev; e = innovations_for_levels(L, rho)
    out = []
    for lam in (0.0, 0.3, 1.0):
        r = S('lam', P(lambda_fire=lam), 60, eu=e, rho_u=rho, theta0=1.0)
        out.append(f"lam={lam}: peak {A(r.pi.max()):.1f}% min th {r.theta.min():.2f}")
    print(f"lambda comparison [{nm}]: " + " | ".join(out))
# J/K/I. Policy experiments under two loss weights (0.25 on quarterly rates; 0.25/16 = 0.25 relative to annualized inflation)
for wy, wl in ((0.25, 'w=0.25 (as coded)'), (0.25/16, 'w=0.25/16 (annualized-equivalent)')):
    print(f"-- loss weight {wl}")
    for th in (0.95, 0.15):
        res = {}
        for phi in (1.1, 2.0):
            e = np.zeros(16); e[1] = 0.0125
            r = S('t5', P(phi_pi=phi), 16, eu=e, rho_u=0.75, theta0=th)
            res[phi] = (A(r.pi.max()), loss(r, wy), r.theta[-1])
        ch = 100 * (res[2.0][1] / res[1.1][1] - 1)
        print(f"  Table 5 th0={th}: passive peak {res[1.1][0]:.1f}% loss {res[1.1][1]:.5f} end th {res[1.1][2]:.2f} | active peak {res[2.0][0]:.1f}% loss {res[2.0][1]:.5f} end th {res[2.0][2]:.2f} | active vs passive {ch:+.0f}%")
    T = 80; L = np.zeros(T); L[1:5] = 0.006; e = innovations_for_levels(L, 0.8)
    for nm, path in (('shock therapy', np.full(T, 3.5)), ('gradualism', np.minimum(1.5 + 2.0 * np.arange(T) / 20, 3.5)), ('constant 1.5', np.full(T, 1.5))):
        r = S('t6', P(), T, eu=e, rho_u=0.8, theta0=0.05, pi0=0.035, phi_pi_path=path)
        rec = next((t for t in range(T) if r.theta[t] > 0.5), None)
        print(f"  Table 6 {nm}: loss {loss(r, wy):.4f} recovery q {rec} end th {r.theta[-1]:.2f} cum y {100*r.y.sum():.0f}")
    phis = np.round(np.arange(1.05, 5.01, 0.05), 2)
    for gamma, gl in ((None, 'hard'), (25000.0 * 1e-4 / EPS, 'softmax')):
        opt = []
        for th in (0.05, 0.25, 0.5, 0.75, 0.95):
            ls = []
            for phi in phis:
                L = np.zeros(16); L[1:5] = 0.004; e = innovations_for_levels(L, 0.8)
                r = S('f12', P(phi_pi=phi, gamma=gamma), 16, eu=e, rho_u=0.8, theta0=th)
                ls.append(loss(r, wy))
            opt.append(phis[int(np.argmin(ls))])
        print(f"  Fig 12 optimal phi_pi ({gl}) for th0=.05,.25,.5,.75,.95: {opt}")
    for th in (0.95, 0.5):
        out = []
        for delay in (0, 8):
            T = 60; e = np.zeros(T); e[1] = 0.005
            fpi = np.full(T, 1.5); fy = np.full(T, 0.125); fpi[1:delay+1] = 0; fy[1:delay+1] = 0
            r = S('f13', P(), T, eu=e, rho_u=0.95, theta0=th, phi_pi_path=fpi, phi_y_path=fy)
            out.append(f"delay {delay}: peak {A(r.pi.max()):.1f}% loss {loss(r, wy):.4f} min th {r.theta.min():.2f}")
        print(f"  Fig 13 th0={th}: " + " | ".join(out))
# Baseline learning rule on constant inflation: where is the de-anchoring threshold?
out = []
for ann in (0.0, 1.0, 1.25, 1.5, 2.5, 2.75, 3.0, 4.0):
    lw = WindowLearner(3, 0.1, EPS, PS, GAMMA, 0.9); lw.seed(ann/400)
    ld = DiscountLearner(0.8, 0.1, EPS, PS, GAMMA, 0.9); ld.seed(ann/400)
    for _ in range(160): lw.update(ann/400); ld.update(ann/400)
    out.append(f"{ann}%: k3 {lw.theta:.2f} / d.8 {ld.theta:.2f}")
print("constant inflation vs 2% target, final theta (baseline k=3 / discount 0.8): " + "; ".join(out))
from collections import Counter
c = Counter(n for n, *_ in FAILS)
print("simulations with a non-converged solve, by exercise:", dict(c) if c else "none",
      "| largest residual:", round(max((f[3] for f in FAILS), default=0.0), 3))
