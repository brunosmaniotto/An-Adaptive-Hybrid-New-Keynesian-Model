import sys, time
sys.path.insert(0, sys.argv[1] + '/code/models')
import numpy as np
from parameters import get_default_params
from solver import solve, ThreeRuleLearner, innovations_for_levels
EPS = 6.25e-6; G = 2.5 / EPS
def run(phi, cb0, bl0, pi0, lam=0.35, T=60, levels=None, eta=0.1, horizon=160, gamma=G, phi_path=None, learner=None):
    p = get_default_params(); p['phi_pi'] = phi; p['lambda_fire'] = lam; p['eta'] = eta
    L = np.zeros(T) if levels is None else levels; e = innovations_for_levels(L, 0.0)
    lr = learner or ThreeRuleLearner(3, eta, EPS, 2 * EPS, 0.005, cb0, bl0, gamma)
    with np.errstate(all='ignore'):
        return solve(p, T, eu=e, rho_u=0.0, learner=lr, pi0=pi0, horizon=horizon, phi_pi_path=phi_path)
def line(nm, r, q=(1, 2, 4, 8, 12, 20, 40)):
    T = len(r.pi)
    return (f"{nm:34s} pi %/q at q{list(q)}: " + " ".join(f"{100*r.pi[t]:8.2f}" for t in q) +
            f" | CB/TF share q8 {r.shares[8,0]:.2f}/{r.shares[8,2]:.2f} q40 {r.shares[40,0]:.2f}/{r.shares[40,2]:.2f} | sum y(40q) {100*r.y[1:41].sum():8.1f} min y {100*r.y.min():6.1f} | conv {r.converged} ({r.n_failed}/{r.n_solves})")
T = 60; sh = np.zeros(T); sh[1:5] = 0.02
print("A. Inherited state: inflation 10%/quarter, shares CB .05 BL .15 TF .80. Shock 2% x 4 quarters. Logit three-rule learner.")
for phi in (1.2, 1.5, 2.0, 2.5, 3.0, 3.5, 5.0):
    print(line(f"orthodox, phi_pi={phi}", run(phi, 0.05, 0.15, 0.10, levels=sh)))
print("B. Same, no shock")
for phi in (1.5, 2.5, 3.5, 5.0):
    print(line(f"orthodox no shock, phi_pi={phi}", run(phi, 0.05, 0.15, 0.10)))
print("C. Unit-of-account reset: lagged inflation at target; shares after n quarters of on-target inflation in the new unit")
for n in (0, 1, 2, 4, 8):
    lr = ThreeRuleLearner(3, 0.1, EPS, 2 * EPS, 0.005, 0.05, 0.15, G); lr.seed(0.005)
    for _ in range(n): lr.update(0.005)
    for phi in (1.5,):
        r = run(phi, None, None, 0.005, levels=sh, learner=lr)
        print(line(f"reset, {n}q transition, phi_pi={phi} (CB0 {lr.cb:.2f})", r))
