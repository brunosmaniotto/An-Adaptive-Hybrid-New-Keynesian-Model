import sys
sys.path.insert(0, sys.argv[1] + '/code/models')
import numpy as np
from parameters import get_default_params
from solver import solve
A = lambda x: 400 * x
def P(**kw):
    p = get_default_params(); p.update(kw); return p
print("gamma default:", get_default_params()['gamma'])
print("POST-PANDEMIC: shocks at q4, q6, q8 scaled; rho .84")
base = np.zeros(80); base[4] = 0.007; base[6] = 0.005; base[8] = 0.006
for phi in (1.1, 1.5):
    for sc in (1.0, 0.5, 0.35, 0.25):
        for th in (0.6, 0.92):
            e = base * sc
            a = solve(P(phi_pi=phi), 80, eu=e, rho_u=0.84, theta0=th); n = solve(P(phi_pi=phi, lambda_fire=1.0), 80, eu=e, rho_u=0.84)
            d = A(a.pi - n.pi); cross = [t for t in range(10, 80) if d[t] > 0 and d[t-1] <= 0][:1]
            print(f"  phi={phi} scale={sc} th0={th}: peak AD {A(a.pi.max()):5.1f} NK {A(n.pi.max()):5.1f} | q>3%: AD {int((A(a.pi)>3).sum()):2d} NK {int((A(n.pi)>3).sum()):2d} | min theta {a.theta.min():.2f} | crossover {cross} | conv {a.converged}")
print("BUFFER: one cost-push innovation at q1, rho .95; policy unresponsive for 8 quarters (delay) or not; loss with w=0.25/16")
def loss(r, wy=0.25/16): return float(np.sum((r.pi[1:] - .005) ** 2 + wy * r.y[1:] ** 2))
for rho in (0.95, 0.8):
    for size in (0.005, 0.0025, 0.0015, 0.001, 0.0005):
        out = []
        for th in (0.92, 0.5):
            for delay in (0, 8):
                T = 60; e = np.zeros(T); e[1] = size
                fpi = np.full(T, 1.5); fy = np.full(T, 0.125); fpi[1:delay+1] = 0; fy[1:delay+1] = 0
                r = solve(P(), T, eu=e, rho_u=rho, theta0=th, phi_pi_path=fpi, phi_y_path=fy)
                out.append(f"th0={th} d={delay}: peak {A(r.pi.max()):4.1f} loss {1e4*loss(r):6.2f} minth {r.theta.min():.2f}")
        print(f"  rho={rho} size={size}: " + " | ".join(out))
