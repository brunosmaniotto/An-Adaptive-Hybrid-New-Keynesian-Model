import sys, math
import numpy as np
sys.path.insert(0, '/home/user/An-Adaptive-Hybrid-New-Keynesian-Model/code/models')
from solver import solve, WindowLearner, ExperienceLearner, ThreeRuleLearner, DiscountLearner
from parameters import get_default_params
P = get_default_params()
PS, EPS, G = P['pi_star'], P['epsilon'], P['gamma']
TH0 = 1/(1+math.exp(-G*EPS))

def run(level, T, kind='two', horizon=200, phi=None, lam=None, rising=0.0):
    p = dict(P)
    if phi: p['phi_pi'] = phi
    if lam is not None: p['lambda_fire'] = lam
    x = level/400.0
    if kind == 'two':
        lr = WindowLearner(p['k'], p['eta'], EPS, PS, G, TH0)
    elif kind == 'ex':
        lr = ExperienceLearner(p['k'], p['eta'], EPS, EPS, PS, 0.98, 0.01, 0.03, None, G)
    elif kind == 'tf':
        lr = ThreeRuleLearner(p['k'], p['eta'], EPS, 2*EPS, PS, 0.98, 0.01, G)
    elif kind == 'disc':
        lr = DiscountLearner(0.9, p['eta'], EPS, PS, G, TH0)
    lr.seed(PS)
    path = [PS + (x-PS)*min(1.0, (j+1)/max(1.0, rising*T)) if rising else x for j in range(T)]
    for v in path: lr.update(v)
    cb = lr.shares()[0]
    lr.seed = lambda pi0: None
    if T == 0: path=[PS]
    res = solve(p, horizon, learner=lr, pi0=path[-1])
    gap = (res.pi - PS)*400
    out = np.where(np.abs(gap) >= 0.5)[0]
    back = (out[-1]+1) if len(out) else 0
    half = next((t for t in range(len(gap)) if abs(gap[t]) <= abs(gap[0])/2), None)
    cum = res.y[1:].sum()*100/4
    return cb, back, half, cum, res.y[1:].min()*100 if level>2 else res.y[1:].max()*100, res.converged, res

if __name__ == '__main__':
    for kind in ('two','ex','tf','disc'):
        for level in (10.0, 0.0):
            print(kind, 'level', level)
            for T in (0,1,2,4,8,12,20,40,80):
                cb, back, half, cum, ext, ok, _ = run(level, T, kind)
                print(f"  T={T:3d} cb={cb:.2f} back(<0.5pp)={back:4d}q half={half} cumY={cum:7.2f} ptyr  ext y={ext:6.2f} conv={ok}")
