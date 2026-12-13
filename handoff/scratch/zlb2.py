import sys
sys.path.insert(0, sys.argv[1] + '/code/models')
import numpy as np
from parameters import get_default_params
from solver import solve, ExperienceLearner, WindowLearner
A = lambda x: 400 * x
EPS = 6.25e-6; G = 2.5 / EPS
def P(**kw):
    p = get_default_params(); p.update(kw); return p
T = 160
print("LONG TRAP: natural-rate innovation at q1, persistence rho; ZLB on")
for rho, size in ((0.95, -0.02), (0.97, -0.015), (0.98, -0.0125)):
    er = np.zeros(T); er[1] = size
    runs = [("NK", dict(lambda_fire=1.0), None),
            ("ours, two rules", dict(), None),
            ("ours, + experience", dict(), "ex"),
            ("ours lam=0, two rules", dict(lambda_fire=0.0), None)]
    for nm, kw, lr in runs:
        learner = ExperienceLearner(3, 0.1, EPS, EPS, 0.005, 0.92, 0.04, 0.03, 0.005, G) if lr else None
        with np.errstate(all='ignore'):
            r = solve(P(zlb=True, **kw), T, er=er, rho_r=rho, theta0=0.92, learner=learner)
        nz = int((r.i[1:] <= 1e-12).sum())
        qs = (4, 12, 24, 40, 60, 80, 120, 159)
        sh = "/".join(f"{x:.2f}" for x in r.shares[60]) + " -> " + "/".join(f"{x:.2f}" for x in r.shares[-1])
        print(f"  rho={rho} {nm:22s}: pi at q{list(qs)}: " + " ".join(f"{A(r.pi[t]):6.2f}" for t in qs) + f" | min pi {A(r.pi.min()):7.2f} min y {100*r.y.min():6.1f} | quarters at zero {nz:3d} | shares q60 -> end {sh} | conv {r.converged}")
