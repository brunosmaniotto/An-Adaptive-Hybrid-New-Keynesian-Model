import sys, math
sys.path.insert(0, 'REPO/code/models')
import numpy as np
from solver import solve
from parameters import get_default_params
P = get_default_params(); REST = 1/(1+math.exp(-P['gamma']*P['epsilon']))
def imp(size, at=4, n=200):
    e = np.zeros(n); e[at] = size; return e
print('Full model (share free), passive rules. Frozen-share frontier: phi_pi > 0.95 at share 0, 0 once share > 0.24')
for phi in (0.0, 0.3, 0.6, 0.9, 1.0, 1.5):
    for name, kw in (('cost-push 2pt rho.85', dict(eu=imp(0.005), rho_u=0.85)), ('cost-push 4pt rho.85', dict(eu=imp(0.01), rho_u=0.85)), ('demand 8pt rho.9', dict(er=imp(0.02), rho_r=0.9))):
        p = dict(P); p['phi_pi'] = phi
        r = solve(p, 200, theta0=REST, **kw)
        a = 400*r.pi
        print(f'phi_pi {phi:3.1f} {name:22s} peak {a.max():7.2f} end {a[-1]:8.2f} min share {r.theta.min():.2f} end share {r.theta[-1]:.2f} max|y| {100*abs(r.y).max():6.1f} converged {r.converged} failed {r.n_failed}/{r.n_solves}')
