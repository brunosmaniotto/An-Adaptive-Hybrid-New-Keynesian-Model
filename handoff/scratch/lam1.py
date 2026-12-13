import sys, math
import numpy as np
sys.path.insert(0, '/home/user/An-Adaptive-Hybrid-New-Keynesian-Model/code/models')
from parameters import get_default_params
from solver import solve
P = get_default_params(); PS = P['pi_star']; REST = 1/(1+math.exp(-P['gamma']*P['epsilon'])); T = 100
def stats(r):
    a = 400*r.pi
    away = np.where(abs(a[1:]-2) >= 0.5)[0]
    return f"peak {a.max():5.1f} low {a.min():5.1f} minshare {r.theta.min():.2f} q>half-pt-away {len(away):3d} ytrough {100*r.y.min():5.1f} ypeak {100*r.y.max():5.1f} conv {r.converged}"
for name, kw in (('cost-push 2pt rho .85', dict(eu=0.005, rho_u=0.85)), ('demand +8 rho .9', dict(er=0.02, rho_r=0.9)), ('demand -8 rho .9', dict(er=-0.02, rho_r=0.9))):
    print(name)
    for lam in (0.0, 0.2, 0.35, 0.6, 0.8, 1.0):
        p = dict(P); p['lambda_fire'] = lam
        k = {}
        if 'eu' in kw:
            e = np.zeros(T); e[1] = kw['eu']; k = dict(eu=e, rho_u=kw['rho_u'])
        else:
            e = np.zeros(T); e[4] = kw['er']; k = dict(er=e, rho_r=kw['rho_r'])
        r = solve(p, T, theta0=REST, **k)
        print(f"  lambda {lam:.2f}: {stats(r)}")
