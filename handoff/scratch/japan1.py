import sys
sys.path.insert(0, sys.argv[1] + '/code/models')
import numpy as np
from parameters import get_default_params
from solver import solve, ExperienceLearner, WindowLearner
from stability import classify, classify_experience
p = get_default_params(); EPS = 6.25e-6; G = 2.5 / EPS
sym = {'stable': '.', 'explosive': 'X', 'indeterminate': '~'}
print("Unresponsive policy (phi_pi = phi_y = 0): classification by shares, lambda=.35 then lambda=0")
for lam in (0.35, 0.0):
    for nm, f in (("backward share b, rest target   ", lambda b: classify(p, (1 - b, b, 0), 0.0, phi_y=0.0, lam=lam)),
                  ("backward share b, rest experience", lambda b: classify_experience(p, (0, 1 - b, b), 0.0, phi_y=0.0, lam=lam)),
                  ("experience share, rest target    ", lambda b: classify_experience(p, (1 - b, b, 0), 0.0, phi_y=0.0, lam=lam))):
        print(f"  lam={lam} {nm}: " + " ".join(f"{b:.1f}{sym[f(b)]}" for b in np.arange(0, 1.01, 0.1)))
print("gain sensitivity (all experience, peg):", {g: classify_experience(p, (0, 1, 0), 0.0, gain=g, phi_y=0.0) for g in (0.01, 0.03, 0.1, 0.3, 0.6, 1.0)})
# Trap experiment: demand shock, policy unresponsive for N quarters, then normal rule
def run(kind, N=24, T=120, shock=-0.01, rho=0.9, lam=0.35, cb0=0.9, gain=0.03):
    q = dict(p); q['lambda_fire'] = lam
    er = np.zeros(T); er[1] = shock
    fpi = np.full(T, 1.5); fy = np.full(T, 0.125); fpi[1:N+1] = 0; fy[1:N+1] = 0
    if kind == 'two':
        lr = WindowLearner(3, 0.1, EPS, 0.005, G, cb0)
    else:
        lr = ExperienceLearner(3, 0.1, EPS, EPS, 0.005, cb0, (1 - cb0) / 2, gain, 0.005, G)
    with np.errstate(all='ignore'):
        r = solve(q, T, er=er, rho_r=rho, learner=lr, phi_pi_path=fpi, phi_y_path=fy)
    return r, lr
for N in (8, 24, 40):
    for kind in ('two', 'three'):
        for lam in (0.35, 0.0):
            r, lr = run(kind, N=N, lam=lam)
            qs = (2, 4, 8, 16, 24, 40, 60, 100, 119)
            ext = f" m end {400*lr.m:.2f}" if kind == 'three' else ""
            print(f"peg {N:2d}q {kind:5s} lam={lam}: pi ann% at q{list(qs)}: " + " ".join(f"{400*r.pi[t]:7.2f}" for t in qs) + " | shares end " + "/".join(f"{x:.2f}" for x in r.shares[-1]) + f" | min y {100*r.y.min():6.1f} | conv {r.converged}{ext}")
