import sys
sys.path.insert(0, sys.argv[1] + '/code/models')
import numpy as np
from parameters import get_default_params
from solver import solve, ThreeRuleLearner, innovations_for_levels
EPS = 6.25e-6; G = 2.5 / EPS
def run(phi, lr, pi0, lam, T=40, levels=None, horizon=160, phi_y=None):
    p = get_default_params(); p['phi_pi'] = phi; p['lambda_fire'] = lam
    if phi_y is not None: p['phi_y'] = phi_y
    L = np.zeros(T) if levels is None else levels; e = innovations_for_levels(L, 0.0)
    with np.errstate(all='ignore'):
        return solve(p, T, eu=e, rho_u=0.0, learner=lr, pi0=pi0, horizon=horizon)
T = 40; sh = np.zeros(T); sh[1:5] = 0.01
print("Passive policy, start anchored at target, shock 1% x 4 quarters (4% annualized cost-push)")
for lam in (0.0, 0.35):
    for phi in (0.0, 0.5, 0.8):
        for cb0 in (1.0, 0.5, 0.1):
            for H in (80, 160, 320):
                lr = ThreeRuleLearner(3, 0.1, EPS, 2 * EPS, 0.005, cb0, (1 - cb0) * 0.5, G)
                r = run(phi, lr, 0.005, lam, levels=sh, horizon=H)
                q = (2, 4, 8, 12, 20, 30, 39)
                print(f"lam={lam} phi={phi} CB0={cb0} H={H:3d}: pi %/q " + " ".join(f"{100*r.pi[t]:9.2f}" for t in q) + f" | CB share q39 {r.shares[39,0]:.2f} TF {r.shares[39,2]:.2f} | y q4 {100*r.y[4]:8.1f} | conv {r.converged}")
