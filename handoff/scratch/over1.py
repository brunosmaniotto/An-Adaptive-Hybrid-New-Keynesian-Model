import sys, math
import numpy as np
sys.path.insert(0, '/home/user/An-Adaptive-Hybrid-New-Keynesian-Model/code/models')
from parameters import get_default_params
from solver import solve, WindowLearner, ExperienceLearner, DiscountLearner
P = get_default_params(); PS=P['pi_star']; EPS=P['epsilon']; G=P['gamma']
REST = 1/(1+math.exp(-G*EPS)); T = 140
def loss(r, w=0.25): return float(((400*(r.pi[1:]-PS))**2).sum() + w*((100*r.y[1:])**2).sum())
def start(kind):
    if kind == 'base': lr = WindowLearner(P['k'], P['eta'], EPS, PS, G, REST)
    elif kind == 'exp': lr = ExperienceLearner(P['k'], P['eta'], EPS, EPS, PS, 0.98, 0.01, 0.03, None, G)
    elif kind == 'disc': lr = DiscountLearner(0.9, P['eta'], EPS, PS, G, REST)
    lr.seed(PS)
    for _ in range(40): lr.update(0.025)
    return lr
def run(kind, phi_path, vsize=0.0, rho_v=0.9):
    ev = np.zeros(T); ev[1] = vsize
    lr = start(kind)
    r = solve(dict(P), T, ev=ev, rho_v=rho_v, learner=lr, pi0=0.025, seed=False, phi_pi_path=phi_path)
    a = 400*r.pi; away = np.where(abs(a[1:]-2) >= 0.5)[0]
    back = int(away[-1]+2) if len(away) else 1
    first = next((t for t in range(1,T) if a[t] < 2.5), None)
    half = next((t for t in range(T) if r.theta[t] > 0.5), None)
    return f"first<2.5 {first:3d} back {back:3d} half {half} low pi {a.min():5.2f} q<1.5 {(a<1.5).sum():3d} trough {100*r.y.min():6.2f} cumy {100*r.y[1:].sum()/4:6.2f} loss {loss(r):6.0f} lossalt {loss(r,4):6.0f} th20 {r.theta[20]:.2f} conv {r.converged}"
for kind in ('base', 'exp', 'disc'):
    print(kind)
    for nm, path in (('1.5', [1.5]*T), ('3.5 for 8q', [3.5]*9+[1.5]*(T-9))):
        for rho_v in (0.8, 0.9):
            for v in (0.0, 0.005, 0.01, 0.02):
                if v == 0 and rho_v == 0.9: continue
                print(f"  rule {nm:10s} extra {400*v:3.0f}pp rho {rho_v}: {run(kind, path, v, rho_v)}")
