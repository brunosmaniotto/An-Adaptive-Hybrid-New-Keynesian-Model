"""Is the second steady state the threshold for a weak rule, whatever the reconsideration rate?
Inflation is held x points above target long enough for the share to settle at its level for that miss; then no shocks.
REPO = checkout path."""
import sys, math
import numpy as np
REPO = sys.argv[1]
sys.path.insert(0, REPO + '/code/models')
from parameters import get_default_params
from solver import solve, WindowLearner
P = get_default_params(); PS, EPS, G = P['pi_star'], P['epsilon'], P['gamma']
REST = 1/(1+math.exp(-G*EPS)); beta, kappa, lam, phy = P['beta'], P['kappa'], 0.35, P['phi_y']
def dstar(phi):
    B = (phi + phy/kappa)/(1 + beta*phy/kappa); th = (1-B)/(1-lam)
    return math.sqrt((1 + math.log((1-th)/th)/(G*EPS))*EPS/P['k'])*400, th
def back(phi, x, eta, T=240, H=300):
    lr = WindowLearner(P['k'], eta, EPS, PS, G, REST); lr.seed(PS + x/400)
    for _ in range(400): lr.update(PS + x/400)
    th0 = lr.theta
    p = dict(P); p['phi_pi'] = phi
    with np.errstate(all='ignore'):
        r = solve(p, T, learner=lr, pi0=PS + x/400, seed=False, horizon=H)
    a = 400*r.pi
    ok = bool(r.converged and np.all(np.isfinite(a)) and abs(a[-1]-2) < 0.05)
    q = next((t for t in range(1, T) if abs(a[t]-2) < 0.1), None)
    return ok, th0, q, r.converged
for phi in (0.0, 0.5, 0.9, 1.5):
    if phi < 0.95:
        d, th = dstar(phi); print(f'phi_pi={phi}: second steady state at +/-{d:.3f} points (share {th:.3f})')
        xs = [round(d*f, 3) for f in (0.5, 0.8, 0.9, 0.95, 0.98, 1.02, 1.05, 1.1, 1.5)]
    else:
        print(f'phi_pi={phi}: no second steady state'); xs = [0.5, 1.0, 3.0, 8.0]
    for eta in (0.05, 0.10, 0.20):
        out = []
        for x in xs:
            ok, th0, q, conv = back(phi, x, eta)
            out.append(f'{x}:{"back in "+str(q) if ok else ("no path" if not conv else "not back")}')
        print(f'   eta={eta}: ' + ' | '.join(out), flush=True)
