"""c02. Table 4, last three columns: "largest miss with a path back".

The authors read non-convergence of their fixed-point iteration as "no path
back". Here the same question is put to a Newton solver on the stacked system
(ref_model.py), from many starting guesses, and with different horizons.
If Newton finds a path that satisfies every equilibrium condition and ends at
the target from a miss beyond the authors' edge, the edge is a property of the
iteration and not of the model.

Run from the project root:  python referee/draft-15/checks/c02_edge_newton.py
"""
import sys
import math
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ref_model as rm                             # noqa: E402

ARGS = sys.argv[1:]
PHI = float(ARGS[0]) if ARGS else 0.0
ETA = float(ARGS[1]) if len(ARGS) > 1 else 0.10
LAM = float(ARGS[2]) if len(ARGS) > 2 else 0.35

P = dict(rm.BASE); P['phi_pi'] = PHI; P['eta'] = ETA; P['lam'] = LAM
ps = P['pi_star']
B = (PHI + P['phi_y'] / P['kappa']) / (1 + P['beta'] * P['phi_y'] / P['kappa'])
ths = (1 - B) / (1 - LAM)
dstar = 400 * math.sqrt(P['eps'] / P['k'] * (1 + math.log((1 - ths) / ths) / (P['gamma'] * P['eps'])))
print(f"phi_pi={PHI} eta={ETA} lambda={LAM}: theta*={ths:.3f} d*={dstar:.3f} points")


def settled_share(x):
    return 1.0 / (1.0 + math.exp(min(50.0, P['gamma'] * (P['k'] * (x / 400) ** 2 - P['eps']))))


def try_from(x, H, prev=None):
    hist = [ps + x / 400.0] * 5
    th0 = settled_share(x)
    found = []
    starts = [('linear', 8), ('linear', 20), ('linear', 60), ('geom', 10), ('geom', 40), ('jump', 1), ('stay', 20)]
    cands = [(f'{k}/{n}', rm.guess(H, P, ps + x / 400.0, k, n)) for k, n in starts]
    if prev is not None and len(prev) == 2 * H:
        cands.insert(0, ('continuation', prev))
    for name, z0 in cands:
        z, res, ok = rm.newton(z0, hist, th0, P)
        if ok:
            s = rm.summary(z, hist, th0, P)
            tail = np.max(np.abs(400 * (z[H - 20:H] - ps)))
            if tail < 1e-3:
                found.append((name, z, s))
    return th0, found


for H in (160, 300):
    print(f"\nhorizon H={H}")
    prev = None
    for mult in (0.9, 1.0, 1.05, 1.1, 1.15, 1.2, 1.3, 1.5, 2.0, 3.0, 5.0, 8.0):
        x = mult * dstar
        th0, found = try_from(x, H, prev)
        if found:
            # distinct solutions
            sols = []
            for name, z, s in found:
                if not any(np.max(np.abs(z - w)) < 1e-9 for _, w, _ in sols):
                    sols.append((name, z, s))
            prev = sols[0][1]
            desc = '; '.join(f"[{n}] back {s['back']}q, cum y {s['cum_y']:+.2f}, peak gap {s['max_gap']:.2f}, "
                             f"trough gap {s['min_gap']:.2f}, min share {s['min_share']:.3f}" for n, _, s in sols)
            print(f"  miss {x:5.2f} ({mult:.2f} d*) share0 {th0:.3f}: {len(sols)} path(s) back: {desc}")
        else:
            print(f"  miss {x:5.2f} ({mult:.2f} d*) share0 {th0:.3f}: Newton found no path ending at the target")
