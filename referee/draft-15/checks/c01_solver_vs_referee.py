"""c01. Do the paths of the authors' solver satisfy the equilibrium conditions, as
written independently in ref_model.py? And does Newton from other starting
guesses find the same path or another one?

Experiments: return from 10 percent after 4, 20 and 40 quarters there (Table 2),
baseline rule. Run from the project root:
    python referee/draft-15/checks/c01_solver_vs_referee.py
"""
import sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / 'code' / 'models'))
sys.path.insert(0, str(HERE))
from parameters import get_default_params          # noqa: E402
from solver import solve, WindowLearner            # noqa: E402
import ref_model as rm                             # noqa: E402

P0 = get_default_params()
P = dict(rm.BASE)
REST = rm.rest_share(P)
H = 240

for Tq in (4, 20, 40):
    lr = WindowLearner(P0['k'], P0['eta'], P0['epsilon'], P0['pi_star'], P0['gamma'], REST)
    lr.seed(P0['pi_star'])
    for _ in range(Tq):
        lr.update(0.025)
    th0 = lr.theta
    hist = [0.005] * 4 + [0.025] * Tq
    r = solve(dict(P0), H + 1, learner=lr, pi0=0.025, seed=False, horizon=H)
    z = np.concatenate([r.pi[1:], r.y[1:]])
    res = np.max(np.abs(rm.residuals(z, hist, th0, P)))
    s = rm.summary(z, hist, th0, P)
    print(f"T={Tq:2d} share0={th0:.3f} authors' path: max residual {res:.2e} points; back {s['back']}, "
          f"output lost {-s['cum_y']:.3f}")
    for kind, n in (('linear', 10), ('linear', 60), ('geom', 30), ('jump', 1), ('stay', 40)):
        zn, rn, ok = rm.newton(rm.guess(H, P, 0.025, kind, n), hist, th0, P)
        sn = rm.summary(zn, hist, th0, P)
        print(f"      Newton from {kind:6s}/{n:2d}: ok={ok} resid {rn:.1e} back {sn['back']} "
              f"output lost {-sn['cum_y']:.3f} max|diff to authors| {400*np.max(np.abs(zn[:H]-z[:H])):.2e} pts")
