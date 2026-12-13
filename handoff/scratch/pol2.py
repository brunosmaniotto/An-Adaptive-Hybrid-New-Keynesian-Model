import sys, math
import numpy as np
sys.path.insert(0, '/home/user/An-Adaptive-Hybrid-New-Keynesian-Model/code/models')
from parameters import get_default_params
from solver import solve, WindowLearner
P = get_default_params(); PS=P['pi_star']; EPS=P['epsilon']; G=P['gamma']
REST = 1/(1+math.exp(-G*EPS)); T = 120
def loss(r): return float(((400*(r.pi[1:]-PS))**2).sum() + 0.25*((100*r.y[1:])**2).sum())
def start(level, quarters, eta):
    lr = WindowLearner(P['k'], P['eta'], EPS, PS, G, REST); lr.seed(PS)
    for _ in range(quarters): lr.update(level/400)
    lr.eta = eta
    return lr
def run(level, quarters, path, frozen=False, lam=None):
    p = dict(P)
    if lam is not None: p['lambda_fire'] = lam
    lr = start(level, quarters, 0.0 if frozen else P['eta'])
    r = solve(p, T, learner=lr, pi0=level/400, seed=False, phi_pi_path=path)
    a = 400*r.pi; away = np.where(abs(a[1:]-2) >= 0.5)[0]
    back = int(away[-1]+2) if len(away) else 1
    re = next((t for t in range(T) if r.theta[t] > 0.5), None)
    return f"back {back:3d}q cumy {100*r.y[1:].sum()/4:7.2f} trough {100*r.y.min():6.2f} loss {loss(r):7.0f} reanch(>.5) {re} low pi {a.min():5.2f} conv {r.converged}"
ramp = lambda n: [1.5 + (3.5-1.5)*min(1, t/n) for t in range(T)]
pols = {'1.5': [1.5]*T, '2.5': [2.5]*T, '3.5': [3.5]*T, '5.0':[5.0]*T, 'gradual 1.5->3.5 over 20q': ramp(20), '3.5 for 8q then 1.5': [3.5]*9+[1.5]*(T-9)}
for level, quarters in ((10, 40), (10, 12)):
    print(f"after {quarters} quarters at {level} percent")
    for nm, path in pols.items():
        print(f"  {nm:28s} {run(level, quarters, path)}")
        print(f"  {'   shares frozen':28s} {run(level, quarters, path, frozen=True)}")
    print(f"  textbook 1.5: {run(level, quarters, [1.5]*T, lam=1.0)}")
