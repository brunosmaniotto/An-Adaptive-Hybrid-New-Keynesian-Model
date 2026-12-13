"""Is non-convergence in Table 4 non-existence, or the iteration? Try harder: continuation in the shock size, heavy damping, Anderson-free."""
import sys, math
import numpy as np
REPO = sys.argv[1]
sys.path.insert(0, REPO + '/code/models')
from parameters import get_default_params
from solver import _path_solve, WindowLearner
P0 = get_default_params()
PS, EPS, G = P0['pi_star'], P0['epsilon'], P0['gamma']
REST = 1/(1+math.exp(-G*EPS))
H = 240

def mapT(theta_path, phi, size, rho=0.85, kind='u'):
    P = dict(beta=P0['beta'], kappa=P0['kappa'], sigma=P0['sigma'], lam=0.35, pi_star=PS, rn_bar=P0['rn_bar'])
    coef = [(th*PS, 1-th, 0.0) for th in theta_path]
    u0 = size/400 if kind == 'u' else 0.0
    r0 = size/400 if kind == 'r' else 0.0
    pi, y = _path_solve(coef, PS, PS, u0, r0, 0.0, rho, 0.9, 0.0, [phi]*H, [P0['phi_y']]*H, P)
    L = WindowLearner(P0['k'], P0['eta'], EPS, PS, G, REST); L.seed(PS)
    new = [REST]*H
    for s in range(H-1):
        L.update(pi[s]); new[s+1] = L.theta
    return np.array(new), np.array(pi)

def solve_fp(phi, size, start, w=0.05, iters=20000, tol=1e-10):
    th = np.array(start, float)
    for it in range(iters):
        new, pi = mapT(th, phi, size)
        res = np.abs(new-th).max()
        if res < tol:
            return th, pi, True, it, res
        th = w*new + (1-w)*th
    return th, pi, False, iters, res

for phi, lo, hi in ((0.0, 0.5, 1.5), (0.5, 1.0, 2.0), (0.9, 2.75, 3.5)):
    th = np.full(H, REST)
    size = lo
    th, pi, ok, it, res = solve_fp(phi, size, th)
    print(phi, size, ok, it, f'{res:.1e}', 'theta_min', th.min().round(3))
    while size < hi - 1e-9:
        size += 0.05
        th2, pi, ok, it, res = solve_fp(phi, size, th)
        print(f'phi={phi} size={size:.2f} conv={ok} it={it} res={res:.1e} theta_min={th2.min():.3f} peak={400*pi.max():.2f} pi40={400*pi[40]:.2f} pi_end={400*pi[-1]:.3f}')
        if not ok: break
        th = th2
