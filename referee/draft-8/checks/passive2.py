import sys, math
sys.path.insert(0, 'REPO/code/models')
import numpy as np
from solver import solve
from parameters import get_default_params
P = get_default_params(); REST = 1/(1+math.exp(-P['gamma']*P['epsilon']))
def imp(size, at=4, n=200):
    e = np.zeros(n); e[at] = size; return e
for phi in (0.5, 0.9):
    for size in (0.2, 0.4, 0.6, 0.8, 1.0, 1.5, 2.0):
        p = dict(P); p['phi_pi'] = phi
        r = solve(p, 200, theta0=REST, eu=imp(size/400), rho_u=0.85)
        a = 400*r.pi
        print(f'phi_pi {phi} cost-push {size:3.1f}pt rho .85: peak {a.max():6.2f} min share {r.theta.min():.2f} converged {r.converged}')
