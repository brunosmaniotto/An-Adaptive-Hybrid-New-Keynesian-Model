"""Table 8 (waiting) with the share frozen: does the one-year result need switching? REPO = checkout path."""
import sys, math
import numpy as np
REPO = sys.argv[1]
sys.path.insert(0, REPO + '/code/models')
from parameters import get_default_params
from solver import solve, WindowLearner
P = get_default_params()
PS, EPS, G = P['pi_star'], P['epsilon'], P['gamma']
REST = 1/(1+math.exp(-G*EPS)); T = 120
def loss(r, w=0.25):
    return float(((400*(r.pi[1:]-PS))**2).sum() + w*((100*r.y[1:])**2).sum())
for shock, rho in (('transitory', 0.0), ('persistent', 0.85)):
    for th0 in (REST, 0.5, 0.2):
        for frozen in (False, True):
            res = {}
            for n in (0, 4, 8):
                eu = np.zeros(T); eu[1] = 0.005
                lr = WindowLearner(P['k'], 0.0 if frozen else P['eta'], EPS, PS, G, th0)
                path = None if n == 0 else [0.0]*(n+1) + [P['phi_pi']]*(T-n-1)
                res[n] = solve(dict(P), T, eu=eu, rho_u=rho, learner=lr, phi_pi_path=path)
            c = [r.converged for r in res.values()]
            print(f'{shock:10s} share0={th0:.2f} frozen={frozen!s:5s} conv={c} loss0={loss(res[0]):7.1f} '
                  f'wait4 {100*(loss(res[4])/loss(res[0])-1):+6.1f}% wait8 {100*(loss(res[8])/loss(res[0])-1):+6.1f}% | W=4: '
                  f'wait4 {100*(loss(res[4],4)/loss(res[0],4)-1):+6.1f}% wait8 {100*(loss(res[8],4)/loss(res[0],4)-1):+6.1f}% '
                  f'theta_min {res[0].theta.min():.2f}/{res[4].theta.min():.2f}/{res[8].theta.min():.2f}')
# what coefficient on inflation minimises the loss for the persistent shock, anchored economy?
print('loss by constant phi_pi, persistent shock, share at rest (free):')
for phi in (0.0, 0.5, 1.0, 1.1, 1.5, 2.0, 3.0):
    p = dict(P); p['phi_pi'] = phi
    eu = np.zeros(T); eu[1] = 0.005
    r = solve(p, T, eu=eu, rho_u=0.85, theta0=REST)
    print(f'  phi={phi}: conv={r.converged} loss W.25={loss(r):.1f} W4={loss(r,4):.1f} theta_min={r.theta.min():.2f}')
