import sys
sys.path.insert(0, sys.argv[1] + '/code/models')
import numpy as np
from parameters import get_default_params
from solver import solve
A = lambda x: 400 * x
def P(**kw):
    p = get_default_params(); p.update(kw); return p
T = 120
for rho, size in ((0.9, -0.03), (0.93, -0.025), (0.95, -0.02), (0.95, -0.015)):
    er = np.zeros(T); er[1] = size
    for nm, kw in (("NK", dict(lambda_fire=1.0)), ("ours", dict()), ("ours hard", dict(gamma=None)), ("ours lam=.2", dict(lambda_fire=0.2)), ("ours lam=0", dict(lambda_fire=0.0))):
        r = solve(P(zlb=True, **kw), T, er=er, rho_r=rho, theta0=0.92)
        nz = int((r.i[1:] <= 1e-12).sum())
        back = next((t for t in range(1, T) if np.all(A(r.pi[t:]) > 1.5)), None)
        print(f"rho={rho} size={400*size:+.0f} {nm:12s}: min pi {A(r.pi.min()):8.2f} min y {100*r.y.min():7.1f} at zero {nz:3d}q | back above 1.5% for good at q{back} | theta min {r.theta.min():.2f} | conv {r.converged} fails {r.n_failed}/{r.n_solves} resid {r.max_resid:.3g} it {r.iterations}")
