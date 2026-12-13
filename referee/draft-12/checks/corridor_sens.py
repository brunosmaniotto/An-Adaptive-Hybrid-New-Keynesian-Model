"""Table 4 under other behavioural parameters, persistence, and output response. REPO = checkout path."""
import sys, math
import numpy as np
REPO = sys.argv[1]
sys.path.insert(0, REPO + '/code/models')
from parameters import get_default_params
from solver import solve, WindowLearner
P = get_default_params()
PS = P['pi_star']
TE, STEP, CAP = 120, 0.25, 12.0

def largest(phi, kind, k=3, eta=0.10, epsm=1.0, rho=None, phi_y=None, lam=None):
    eps = P['epsilon']*epsm; G = 2.5/eps
    rest = 1/(1+math.exp(-2.5))
    best, sh_best = 0.0, float('nan')
    size = STEP
    while size <= CAP + 1e-9:
        p = dict(P); p['phi_pi'] = phi
        if phi_y is not None: p['phi_y'] = phi_y
        if lam is not None: p['lambda_fire'] = lam
        e = np.zeros(TE); e[1] = size/400
        kw = dict(eu=e, rho_u=0.85 if rho is None else rho) if kind == 'cost-push' else dict(er=e, rho_r=0.9 if rho is None else rho)
        lr = WindowLearner(k, eta, eps, PS, G, rest)
        with np.errstate(all='ignore'):
            r = solve(p, TE, learner=lr, **kw)
        ok = bool(r.converged and np.all(np.isfinite(r.pi)) and abs(400*r.pi[-1]-2) < 0.5)
        if not ok: break
        best, sh_best = size, r.theta.min(); size += STEP
    return best, sh_best

cases = [('baseline', {}), ('attention cost x4', dict(epsm=4)), ('attention cost /4', dict(epsm=0.25)),
         ('eta 0.05', dict(eta=0.05)), ('eta 0.20', dict(eta=0.2)), ('window 1', dict(k=1)), ('window 6', dict(k=6)),
         ('persistence 0.5', dict(rho=0.5)), ('persistence 0', dict(rho=0.0)), ('phi_y 0', dict(phi_y=0.0)),
         ('lambda 0.2', dict(lam=0.2)), ('lambda 0.6', dict(lam=0.6))]
for name, kw in cases:
    out = []
    for phi in (0.0, 0.5, 0.9):
        for kind in ('cost-push', 'demand'):
            b, s = largest(phi, kind, **kw)
            out.append(f'{b:5.2f}({s:.2f})')
    print(f'{name:22s} phi=0: cp {out[0]} dem {out[1]} | phi=.5: cp {out[2]} dem {out[3]} | phi=.9: cp {out[4]} dem {out[5]}', flush=True)
