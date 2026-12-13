import sys, math
import numpy as np
sys.path.insert(0, '/home/user/An-Adaptive-Hybrid-New-Keynesian-Model/code/models')
from parameters import get_default_params
from solver import solve, WindowLearner
P = get_default_params(); PS=P['pi_star']; EPS=P['epsilon']; G=P['gamma']
REST = 1/(1+math.exp(-G*EPS))
T = 100
def loss(r):
    return float((( 400*(r.pi[1:]-PS))**2).sum() + 0.25*((100*r.y[1:])**2).sum())
def stats(r):
    a = 400*r.pi
    return f"loss {loss(r):8.1f} peak {a.max():5.2f} q>3 {(a>3).sum():3d} ymin {100*r.y.min():6.2f} cumy {100*r.y[1:].sum()/4:6.2f} minth {r.theta.min():.2f} conv {r.converged}"
print("A. waiting")
for size in (0.001, 0.0025, 0.005):
  for rho in (0.0, 0.85):
    for th0 in (REST, 0.5, 0.2):
        eu = np.zeros(T); eu[1] = size
        base = solve(dict(P), T, eu=eu, rho_u=rho, theta0=th0)
        print(f"size {size} rho {rho} th0 {th0:.2f} respond: {stats(base)}")
        for N in (4, 8):
            for lowphi in (0.0, 1.0):
                path = [lowphi]*(N+1) + [P['phi_pi']]*(T-N-1)
                w = solve(dict(P), T, eu=eu, rho_u=rho, theta0=th0, phi_pi_path=path)
                print(f"      wait {N} (phi {lowphi}): {stats(w)}  dloss {100*(loss(w)/loss(base)-1):+.0f}%")
