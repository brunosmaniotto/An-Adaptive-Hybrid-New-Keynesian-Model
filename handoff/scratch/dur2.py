import sys, math
import numpy as np
sys.path.insert(0, '/tmp/run/scripts')
from dur1 import *
# fixed-theta sacrifice ratio and persistence
print("fixed share on target: cumulative output loss per pp of inflation above target, half-life")
for th in (0.92, 0.8, 0.6, 0.4, 0.2, 0.1, 0.0):
    for lam in (0.35,):
        p = dict(P)
        lr = WindowLearner(3, 0.0, EPS, PS, G, th); lr.seed = lambda pi0: None; lr.hist=[0.025]
        res = solve(p, 300, learner=lr, pi0=0.025)
        gap = (res.pi-PS)*400
        half = next(t for t in range(300) if gap[t] <= gap[0]/2)
        rho = gap[6]/gap[5] if gap[5] > 1e-9 else float('nan')
        print(f"  theta={th:.2f} sacrifice={-res.y[1:].sum()*100/4/8:6.3f} ptyr/pp  half-life={half}q root={rho:.3f} conv={res.converged}")
print("policy strength, two rules, after 40q at level")
for level in (10.0, 0.0):
    for phi in (1.1, 1.5, 2.0, 3.0):
        cb, back, half, cum, ext, ok, _ = run(level, 40, 'two', phi=phi)
        print(f"  level={level} phi={phi}: back={back}q cumY={cum:.2f} ext={ext:.2f} conv={ok}")
print("level dependence (two rules), T=8 and T=40")
for level in (4.0, 6.0, 10.0, 20.0, 50.0, 0.0, -2.0):
    for T in (8, 40):
        cb, back, half, cum, ext, ok, _ = run(level, T, 'two')
        print(f"  level={level} T={T}: cb={cb:.2f} back={back}q cumY/pp={cum/(level-2):.3f} conv={ok}")
print("rising history, three rules with trend: +1pp annual per quarter for T quarters")
for kind in ('two','tf'):
    for T in (2,4,8,12,20):
        for phi in (1.5, 3.0):
            cb, back, half, cum, ext, ok, res = run(2.0+T, T, kind, rising=1.0, phi=phi, horizon=120)
            print(f"  {kind} T={T} start={2.0+T}% phi={phi}: shares={np.round(res.shares[0],2)} peak={res.pi.max()*400:.1f} back={back}q cumY={cum:.2f} conv={ok} resid={res.max_resid:.1e}")
