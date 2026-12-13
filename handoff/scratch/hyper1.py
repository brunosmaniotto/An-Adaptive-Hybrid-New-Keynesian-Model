import sys, time
sys.path.insert(0, sys.argv[1] + '/code/models')
import numpy as np
from parameters import get_default_params
from solver import solve, ThreeRuleLearner, innovations_for_levels
A = lambda x: 400 * x
def run(phi, cb0, bl0, pi0, lam=0.35, T=60, shock=0.02, nshock=4, eta=0.1, horizon=160, rho=0.0):
    p = get_default_params(); p['phi_pi'] = phi; p['lambda_fire'] = lam; p['eta'] = eta
    L = np.zeros(T); L[1:1+nshock] = shock; e = innovations_for_levels(L, rho)
    lr = ThreeRuleLearner(3, eta, 6.25e-6, 1.25e-5, 0.005, cb0, bl0)
    with np.errstate(all='ignore'):
        r = solve(p, T, eu=e, rho_u=rho, learner=lr, pi0=pi0, horizon=horizon)
    return r
print("start: inflation 10%/quarter, shares CB .05 BL .15 TF .80, shock 2% x 4q; lambda .35")
for phi in (0.8, 1.2, 1.5, 2.5, 3.5, 5.0):
    for H in (160, 240):
        t0 = time.time(); r = run(phi, 0.05, 0.15, 0.10, horizon=H)
        q = [4, 8, 12, 20, 40, 59]
        print(f"phi={phi} H={H}: pi/quarter % at q{q}: " + " ".join(f"{100*r.pi[t]:9.2f}" for t in q) + f" | TF share q8/q20/q59 {r.shares[8,2]:.2f}/{r.shares[20,2]:.2f}/{r.shares[59,2]:.2f} CB end {r.shares[59,0]:.2f} | sum y {100*r.y[1:41].sum():8.1f} | conv {r.converged} fails {r.n_failed}/{r.n_solves} ({time.time()-t0:.1f}s)")
