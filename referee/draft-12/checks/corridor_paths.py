import sys, math
import numpy as np
REPO = sys.argv[1]
sys.path.insert(0, REPO + '/code/models')
from parameters import get_default_params
from solver import solve, WindowLearner
P = get_default_params(); PS, EPS, G = P['pi_star'], P['epsilon'], P['gamma']
REST = 1/(1+math.exp(-G*EPS)); TE = 120
def run(phi, size, lam=0.35, eta=0.1, rho=0.85, kind='cost-push'):
    p = dict(P); p['phi_pi'] = phi; p['lambda_fire'] = lam
    e = np.zeros(TE); e[1] = size/400
    kw = dict(eu=e, rho_u=rho) if kind == 'cost-push' else dict(er=e, rho_r=rho)
    lr = WindowLearner(P['k'], eta, EPS, PS, G, REST)
    with np.errstate(all='ignore'):
        r = solve(p, TE, learner=lr, **kw)
    a = 400*r.pi
    thstar = (1-(phi+P['phi_y']/P['kappa'])/(1+P['beta']*P['phi_y']/P['kappa']))/(1-lam)
    print(f'phi={phi} size={size} lam={lam} eta={eta} rho={rho} {kind}: conv={r.converged} peak={a.max():.2f} trough={a.min():.2f} theta_min={r.theta.min():.2f} theta*={thstar:.2f} quarters below theta*={(r.theta<thstar).sum()} y range [{100*r.y.min():.1f},{100*r.y.max():.1f}]')
run(0.0, 5.75, eta=0.05); run(0.0, 2.0, eta=0.05); run(0.5, 12.0, eta=0.05); run(0.9, 12.0, eta=0.05)
run(0.0, 12.0, rho=0.5); run(0.0, 2.0, rho=0.5); run(0.5, 12.0, rho=0.5)
run(0.0, 2.0, lam=0.6); run(0.0, 0.75, lam=0.6); run(0.0, 4.5, kind='demand', rho=0.9); run(0.9, 2.75); run(0.5, 1.0); run(0.0, 0.5)
run(1.0, 12.0); run(1.0, 2.0); run(1.1, 12.0); run(1.5, 12.0)
