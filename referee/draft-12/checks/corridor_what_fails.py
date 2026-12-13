"""What happens when a weak rule 'does not survive' (Table 4)? REPO = checkout path."""
import sys, math
import numpy as np
REPO = sys.argv[1]
sys.path.insert(0, REPO + '/code/models')
from parameters import get_default_params
from solver import solve, WindowLearner
P = get_default_params()
PS, EPS, G = P['pi_star'], P['epsilon'], P['gamma']
REST = 1/(1+math.exp(-G*EPS))
TE = 120

def run(phi, size, kind='cost-push', horizon=160, guess=None, T=TE, rho=None):
    p = dict(P); p['phi_pi'] = phi
    if guess is not None: p['start_guess'] = guess
    e = np.zeros(T); e[1] = size/400
    kw = dict(eu=e, rho_u=0.85 if rho is None else rho) if kind == 'cost-push' else dict(er=e, rho_r=0.9 if rho is None else rho)
    lr = WindowLearner(P['k'], P['eta'], EPS, PS, G, REST)
    with np.errstate(all='ignore'):
        r = solve(p, T, learner=lr, horizon=horizon, **kw)
    return r

# non-target steady states implied by (9) with equality
beta, kappa, lam, phy = P['beta'], P['kappa'], P['lambda_fire'] if 'lambda_fire' in P else 0.35, P['phi_y']
print('lambda', lam)
for phi in (0.0, 0.25, 0.5, 0.75, 0.9):
    B = (phi + phy/kappa)/(1 + beta*phy/kappa)
    th = (1-B)/(1-lam)
    x = math.log((1-th)/th)/(G*EPS)   # k d^2/eps - 1
    d = math.sqrt((1+x)*EPS/P['k'])*400
    print(f'phi={phi}: B*={B:.3f} theta*={th:.3f} second steady state at target +/- {d:.2f} points')

for phi, sizes in ((0.0, (0.5, 0.75, 1.0, 2.0)), (0.5, (1.0, 1.25, 2.0)), (0.9, (2.75, 3.0, 5.0))):
    for s in sizes:
        for H in (160, 320):
            for g in (None, 0.0):
                r = run(phi, s, horizon=H, guess=g)
                a = 400*r.pi
                print(f'phi={phi} size={s} H={H} guess={g}: conv={r.converged} iters={r.iterations} resid={r.max_resid:.2e} '
                      f'pi[4,8,20,40,80,119]={a[[4,8,20,40,80,119]].round(2)} theta_min={r.theta.min():.2f} theta_end={r.theta[-1]:.2f} maxabs={np.nanmax(abs(a)):.1f}')
