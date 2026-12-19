"""c07. Table 13 and Figure 5 ("Waiting on a cost-push shock after an inflation").

The text: a shock arrives some years into the return, and the bank "either
follows its rule or leaves inflation out of it for a year"; waiting is "the four
quarters from the arrival of the shock".

The code (by_credibility.py, section E) passes the whole path of the policy
coefficient to solve() at quarter 1. solve() treats phi_pi_path as an ANNOUNCED
path: the rational agents' plan made in quarter 1 already contains the four
quarters without a response to inflation that will start s0 quarters later.
The shock is a surprise. The wait is not.

This script
 (1) shows that the authors' "wait" run differs from their "rule" run BEFORE
     the shock arrives (share and inflation in the quarter before the shock);
 (2) recomputes the table with the wait decided when the shock arrives: the
     economy follows the baseline path up to the quarter before the shock, and
     the shock and the four-quarter suspension are learned together;
 (3) splits the authors' number into the part incurred before the shock
     arrives and the part after.

Run from the project root:  python referee/draft-15/checks/c07_wait_after_anticipation.py
"""
import sys
import math
from pathlib import Path
import numpy as np
import pandas as pd
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'code' / 'models'))
from parameters import get_default_params          # noqa: E402
from solver import solve, WindowLearner            # noqa: E402

P = get_default_params()
PS, EPS, G = P['pi_star'], P['epsilon'], P['gamma']
REST = 1.0 / (1.0 + math.exp(-G * EPS))
pd.set_option('display.width', 250)
W = float(sys.argv[1]) if len(sys.argv) > 1 else 0.25


def lossv(pi, y, w=W):
    return float(((400 * (np.asarray(pi) - PS)) ** 2).sum() + w * ((100 * np.asarray(y)) ** 2).sum())


def start(q=20):
    lr = WindowLearner(P['k'], P['eta'], EPS, PS, G, REST); lr.seed(PS)
    for _ in range(q):
        lr.update(0.025)
    return lr


TE = 200
base = solve(dict(P), TE, learner=start(), pi0=0.025, seed=False)
rows = []
for rho, tag in ((0.0, 'transitory'), (0.5, 'half'), (0.85, 'persistent')):
    for s0 in (4, 8, 12, 16, 20, 28, 40):
        # ---- the authors' runs
        res = {}
        for n in (0, 4):
            eu = np.zeros(TE); eu[s0] = 0.005
            path = None if n == 0 else [P['phi_pi']] * s0 + [0.0] * n + [P['phi_pi']] * (TE - s0 - n)
            res[n] = solve(dict(P), TE, eu=eu, rho_u=rho, learner=start(), pi0=0.025, seed=False, phi_pi_path=path)
        cost = lossv(res[0].pi[1:], res[0].y[1:]) - lossv(base.pi[1:], base.y[1:])
        extra_auth = lossv(res[4].pi[1:], res[4].y[1:]) - lossv(res[0].pi[1:], res[0].y[1:])
        pre = lossv(res[4].pi[1:s0], res[4].y[1:s0]) - lossv(res[0].pi[1:s0], res[0].y[1:s0])
        # ---- the wait decided at the arrival of the shock
        sur = {}
        for n in (0, 4):
            lr = start()
            head = solve(dict(P), s0, learner=lr, pi0=0.025, seed=False)      # quarters 0 .. s0-1, baseline rule; lr is advanced
            T2 = TE - s0 + 1
            eu = np.zeros(T2); eu[1] = 0.005
            path = None if n == 0 else [0.0] * (n + 1) + [P['phi_pi']] * (T2 - n - 1)
            tail = solve(dict(P), T2, eu=eu, rho_u=rho, learner=lr, pi0=head.pi[-1], seed=False, phi_pi_path=path)
            sur[n] = (np.r_[head.pi[1:], tail.pi[1:]], np.r_[head.y[1:], tail.y[1:]], head.converged and tail.converged)
        assert np.max(np.abs(sur[0][0] - res[0].pi[1:])) < 1e-9          # the rule run is the same either way
        extra_sur = lossv(sur[4][0], sur[4][1]) - lossv(sur[0][0], sur[0][1])
        rows.append(dict(shock=tag, years=s0 // 4,
                         share_before_shock_rule=res[0].theta[s0 - 1], share_before_shock_authors_wait=res[4].theta[s0 - 1],
                         infl_before_rule=400 * res[0].pi[s0 - 1], infl_before_authors_wait=400 * res[4].pi[s0 - 1],
                         cost_of_shock=cost, authors_wait_pct=100 * extra_auth / cost,
                         of_which_before_arrival_pct=100 * pre / cost,
                         surprise_wait_pct=100 * extra_sur / cost,
                         conv=res[0].converged and res[4].converged and sur[4][2]))
df = pd.DataFrame(rows)
print(f"weight on output {W}")
print(df.round(2).to_string(index=False))
df.to_csv(Path(__file__).resolve().parent / f'c07_wait_after_w{W}.csv', index=False)
