import sys
sys.path.insert(0, sys.argv[1] + '/code/models')
import numpy as np
from parameters import get_default_params
from solver import solve, ExperienceLearner
A = lambda x: 400 * x
def P(**kw):
    p = get_default_params(); p.update(kw); return p
# regression check: nothing changes without the new features
e = np.zeros(25); e[1] = 0.01
r = solve(P(), 25, eu=e, rho_u=0.7, theta0=1.0); print("oil check (expect ~6.9, .42):", round(A(r.pi.max()), 2), round(r.theta.min(), 2))
print("LIQUIDITY TRAP: natural-rate shock, rho .9; standard model vs ours; with ZLB")
for size in (-0.01, -0.02, -0.03):
    er = np.zeros(80); er[1] = size
    for nm, kw in (("NK", dict(lambda_fire=1.0)), ("ours th0=.92", dict()), ("ours lam=0", dict(lambda_fire=0.0))):
        for z in (False, True):
            r = solve(P(zlb=z, **kw), 80, er=er, rho_r=0.9, theta0=0.92)
            nz = int((r.i[1:] <= 1e-12).sum())
            print(f"  shock {400*size:+.0f}pp {nm:13s} zlb={z!s:5s}: min pi {A(r.pi.min()):7.2f} min y {100*r.y.min():7.1f} quarters at zero {nz:2d} | pi at q8/q20/q40 {A(r.pi[8]):6.2f} {A(r.pi[20]):6.2f} {A(r.pi[40]):6.2f} | theta min {r.theta.min():.2f} end {r.theta[-1]:.2f} | conv {r.converged} it {r.iterations}")
