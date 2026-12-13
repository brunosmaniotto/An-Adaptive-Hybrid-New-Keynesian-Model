import sys, math
import numpy as np
sys.path.insert(0, '/home/user/An-Adaptive-Hybrid-New-Keynesian-Model/code/models')
from parameters import get_default_params
from solver import solve, WindowLearner
P = get_default_params(); PS=P['pi_star']; EPS=P['epsilon']; G=P['gamma']; REST = 1/(1+math.exp(-G*EPS)); T=80
def imp(x, at=4):
    e = np.zeros(T); e[at] = x; return e
def st(r):
    a = 400*r.pi
    return f"peak {a.max():5.2f} trough {a.min():5.2f} off {int((abs(a-2)>.5).sum()):2d} above3 {int((a>3).sum()):2d} conv {r.converged}"
print("F3: frozen share vs switching")
for name, kw in (('demand up', dict(er=imp(0.02), rho_r=.9)), ('demand down', dict(er=imp(-0.02), rho_r=.9)), ('cost-push .85', dict(eu=imp(0.005), rho_u=.85))):
    fz = WindowLearner(P['k'], 0.0, EPS, PS, G, REST)
    print(' ', name, '| frozen:', st(solve(dict(P), T, learner=fz, **kw)), '| switching:', st(solve(dict(P), T, theta0=REST, **kw)))
print("F2: passive rules with moving share, start at rest")
for phi in (0.0, 0.5, 0.9, 1.0, 1.5):
    out = []
    for size in (0.00125, 0.0025, 0.005, 0.01):
        p = dict(P); p['phi_pi'] = phi
        with np.errstate(all='ignore'):
            r = solve(p, T, eu=imp(size), rho_u=.85, theta0=REST)
        out.append(f"{400*size:.1f}pt:{'ok' if r.converged and np.isfinite(r.pi).all() and abs(400*r.pi[-1]-2)<.5 else 'FAIL'}(min share {r.theta.min():.2f})")
    print(f"  phi {phi}: " + ' '.join(out))
