"""Does the Table 4 criterion detect a violated Taylor principle where we know it is violated? REPO = checkout path."""
import sys, math
import numpy as np
REPO = sys.argv[1]
sys.path.insert(0, REPO + '/code/models')
from parameters import get_default_params
from solver import solve, WindowLearner
P = get_default_params(); PS, EPS, G = P['pi_star'], P['epsilon'], P['gamma']
REST = 1/(1+math.exp(-G*EPS)); TE = 120
def run(phi, size, lam, th0, eta, kind='cost-push', phi_y=None):
    p = dict(P); p['phi_pi'] = phi; p['lambda_fire'] = lam
    if phi_y is not None: p['phi_y'] = phi_y
    e = np.zeros(TE); e[1] = size/400
    kw = dict(eu=e, rho_u=0.85) if kind == 'cost-push' else dict(er=e, rho_r=0.9)
    lr = WindowLearner(P['k'], eta, EPS, PS, G, th0)
    with np.errstate(all='ignore'):
        r = solve(p, TE, learner=lr, **kw)
    ok = bool(r.converged and np.all(np.isfinite(r.pi)) and abs(400*r.pi[-1]-2) < 0.5)
    return ok, r
print('Textbook model (lambda = 1), passive rules: criterion of Table 4')
for phi in (0.0, 0.5, 0.9):
    for size in (2.0, 12.0):
        ok, r = run(phi, size, 1.0, REST, 0.1)
        print(f'  phi={phi} size={size}: survives={ok} peak={400*r.pi.max():.2f} end={400*r.pi[-1]:.2f}')
print('Our model, share FROZEN at zero (B = 1, proposition says not determinate for phi < 0.95):')
for phi in (0.0, 0.5, 0.9):
    for size in (2.0, 12.0):
        ok, r = run(phi, size, 0.35, 0.0, 0.0)
        print(f'  phi={phi} size={size}: survives={ok} peak={400*r.pi.max():.2f} end={400*r.pi[-1]:.2f}')
print('Our model, share frozen at 0.10 (below theta* = 0.24 for phi = 0):')
for phi in (0.0, 0.5):
    ok, r = run(phi, 2.0, 0.35, 0.10, 0.0)
    print(f'  phi={phi}: survives={ok} peak={400*r.pi.max():.2f} end={400*r.pi[-1]:.2f}')
print('lambda = 0.6, share free:')
for phi in (0.0, 0.5):
    ok, r = run(phi, 12.0, 0.6, REST, 0.1)
    a = 400*r.pi
    print(f'  phi={phi} size=12: survives={ok} peak={a.max():.2f} theta_min={r.theta.min():.2f} quarters with theta<theta*: {(r.theta < (1-(phi+P["phi_y"]/P["kappa"])/(1+P["beta"]*P["phi_y"]/P["kappa"]))/0.4).sum()} pi[8,20,40,80]={a[[8,20,40,80]].round(2)}')
