import sys
sys.path.insert(0, sys.argv[1] + '/code/models')
import numpy as np
from parameters import get_default_params
from solver import solve
A = lambda x: 400 * x
def P(**kw):
    p = get_default_params(); p.update(kw); return p
T = 60
def scen(dem, sup, rho_r=0.8, rho_u=0.84):
    er = np.zeros(T); eu = np.zeros(T)
    er[2] = dem; er[4] = dem * 0.5
    eu[4] = 0.7 * sup; eu[6] = 0.5 * sup; eu[8] = 0.6 * sup
    return er, eu, rho_r, rho_u
def stats(r):
    a = A(r.pi); pk = int(a.argmax())
    below3 = next((t - pk for t in range(pk, T) if np.all(a[t:] < 3.0)), None)
    below25 = next((t - pk for t in range(pk, T) if np.all(a[t:] < 2.5)), None)
    return f"peak {a.max():5.1f} at q{pk:2d} | quarters from peak to stay <3%: {below3}, <2.5%: {below25} | y max {100*r.y.max():5.1f} min {100*r.y.min():5.1f} | theta min {r.theta.min():.2f} | conv {r.converged}"
models = (("standard", dict(lambda_fire=1.0)),
          ("standard + kinked PC", dict(lambda_fire=1.0, kappa_tight=0.24, y_kink=0.01)),
          ("ours", dict()),
          ("ours + kinked PC", dict(kappa_tight=0.24, y_kink=0.01)))
for lab, dem, sup, phi in (("demand + supply, slow policy (phi 1.1)", 0.012, 0.0035, 1.1), ("demand only, slow policy", 0.02, 0.0, 1.1), ("supply only, slow policy", 0.0, 0.0035, 1.1), ("demand + supply, phi 1.5", 0.012, 0.0035, 1.5)):
    er, eu, rr, ru = scen(dem, sup)
    print(lab)
    for nm, kw in models:
        r = solve(P(phi_pi=phi, **kw), T, er=er, eu=eu, rho_r=rr, rho_u=ru, theta0=0.92)
        print(f"   {nm:22s} {stats(r)}")
        if lab.startswith("demand + supply, slow"):
            print("        path q4..q28 step 2: " + " ".join(f"{A(r.pi[t]):5.1f}" for t in range(4, 30, 2)))
