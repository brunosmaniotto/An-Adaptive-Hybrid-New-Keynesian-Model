"""The policy experiments of Section 5 without foresight of the switching.

Every experiment of Section 5 is run twice with the same solver: with rational
agents who foresee the path of the share (knowledge='switching', the paper's
model) and with rational agents who know the two rules and the current share
but plan as if the share stayed where it is, with a new plan each quarter
(knowledge='others'). The 'switching' runs repeat the runs of by_credibility.py
and of section_3/policy.py, and make_numbers.py checks that they give the same
numbers.

W. Waiting a year or two on a cost-push shock, by size, persistence and share.
D. Waiting a year on a rise in demand.
E. Waiting a year on a shock that arrives during the return from an inflation.
P. Bringing inflation down from ten years at 10 percent, by policy.
N. The same with the next shock arriving after 2 to 15 years.
O. An extra tightening on top of the baseline rule.
L. The gap between the two versions by share of rational agents.

gap_pi is the largest distance between the two paths of inflation, in points
at an annual rate, over the quarters and the runs of the row. gap_share is the
same for the share on the target.

Run from the project root:
    python code/simulations/section_4_rebuild/knowledge_policy.py
Writes output/simulations/section_4_rebuild/kp_*.csv
"""
import sys
import math
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'code' / 'models'))
from parameters import get_default_params          # noqa: E402
from solver import solve, WindowLearner             # noqa: E402

P = get_default_params()
PS, EPS, G = P['pi_star'], P['epsilon'], P['gamma']
REST = 1.0 / (1.0 + math.exp(-G * EPS))
KINDS = ('others', 'switching')
T = 120


def loss(r, w=0.25):
    return float(((400 * (r.pi[1:] - PS)) ** 2).sum() + w * ((100 * r.y[1:]) ** 2).sum())


def parts(r):
    return float(((400 * (r.pi[1:] - PS)) ** 2).sum()), float(((100 * r.y[1:]) ** 2).sum())


def turning_weight(d_infl, d_out):
    """As in by_credibility.py: the weight on output above which the second of
    two policies has the lower loss. inf: never. 0: at every weight."""
    if d_infl > 0 and d_out >= 0:
        return math.inf
    if d_infl <= 0 and d_out <= 0:
        return 0.0
    assert d_infl > 0 > d_out, (d_infl, d_out)
    return -d_infl / d_out


def gaps(a, b):
    """Largest distance between two lists of runs, in inflation (points) and in the share."""
    return (max(float(400 * np.abs(x.pi - y.pi).max()) for x, y in zip(a, b)),
            max(float(np.abs(x.theta - y.theta).max()) for x, y in zip(a, b)))


def more(a, b):
    """For two lists of runs, without foresight (a) and with it (b): the highest
    inflation of the run with the largest gap, and the range across runs of the
    loss without foresight as a ratio to the loss with it."""
    g = [float(400 * np.abs(x.pi - y.pi).max()) for x, y in zip(a, b)]
    j = int(np.argmax(g))
    ratio = [loss(x) / loss(y) for x, y in zip(a, b)]
    return dict(peak_at_gap=float(400 * b[j].pi.max()), loss_ratio_min=min(ratio), loss_ratio_max=max(ratio))


def back(r):
    gap = 400 * (r.pi - PS)
    away = np.where(np.abs(gap[1:]) >= 0.5)[0]
    return int(away[-1] + 2) if len(away) else 1


def start(quarters=40):
    lr = WindowLearner(P['k'], P['eta'], EPS, PS, G, REST); lr.seed(PS)
    for _ in range(quarters):
        lr.update(0.025)
    return lr


def wait_path(n, length):
    return None if n == 0 else [0.0] * (n + 1) + [P['phi_pi']] * (length - n - 1)


ok = True

# ---------------------------------------------------------------- W
rows = []
for rho in (0.0, 0.5, 0.85):
    for size in (0.5, 1.0, 2.0, 4.0):
        for th0 in (REST, 0.5, 0.2):
            res = {}
            for kn in KINDS:
                for n in (0, 4, 8):
                    eu = np.zeros(T); eu[1] = size / 400.0
                    res[kn, n] = solve(dict(P), T, eu=eu, rho_u=rho, learner=WindowLearner(P['k'], P['eta'], EPS, PS, G, th0),
                                       phi_pi_path=wait_path(n, T), knowledge=kn)
            ok &= all(r.converged for r in res.values())
            row = dict(persistence=rho, size_points=size, share0=round(th0, 2))
            for kn in KINDS:
                pt = {n: parts(res[kn, n]) for n in (0, 4, 8)}
                la = loss(res[kn, 0])
                row.update({f'loss_rule_{kn}': la,
                            f'pct_wait4_{kn}': 100 * (loss(res[kn, 4]) / la - 1),
                            f'pct_wait8_{kn}': 100 * (loss(res[kn, 8]) / la - 1),
                            f'extra_wait4_{kn}': loss(res[kn, 4]) - la,
                            f'turn_wait4_{kn}': turning_weight(pt[4][0] - pt[0][0], pt[4][1] - pt[0][1]),
                            f'turn_wait8_{kn}': turning_weight(pt[8][0] - pt[0][0], pt[8][1] - pt[0][1]),
                            f'peak_{kn}': max(400 * res[kn, n].pi.max() for n in (0, 4, 8))})
            for n in (0, 4, 8):
                row[f'gap_pi_wait{n}'], row[f'gap_share_wait{n}'] = gaps([res['others', n]], [res['switching', n]])
            row['gap_pi'] = max(row[f'gap_pi_wait{n}'] for n in (0, 4, 8))
            row['gap_share'] = max(row[f'gap_share_wait{n}'] for n in (0, 4, 8))
            row.update(more([res['others', n] for n in (0, 4, 8)], [res['switching', n] for n in (0, 4, 8)]))
            rows.append(row)
W = pd.DataFrame(rows)

# ---------------------------------------------------------------- D
rows = []
for rho in (0.5, 0.9):
    for size in (2.0, 4.0, 8.0):
        for th0 in (REST, 0.5, 0.2):
            res = {}
            for kn in KINDS:
                for n in (0, 4):
                    er = np.zeros(T); er[1] = size / 400.0
                    res[kn, n] = solve(dict(P), T, er=er, rho_r=rho, learner=WindowLearner(P['k'], P['eta'], EPS, PS, G, th0),
                                       phi_pi_path=wait_path(n, T), knowledge=kn)
            ok &= all(r.converged for r in res.values())
            row = dict(persistence=rho, size_points=size, share0=round(th0, 2))
            for kn in KINDS:
                la = loss(res[kn, 0])
                row.update({f'loss_rule_{kn}': la, f'pct_wait4_{kn}': 100 * (loss(res[kn, 4]) / la - 1),
                            f'peak_{kn}': max(400 * res[kn, n].pi.max() for n in (0, 4))})
            row['gap_pi'], row['gap_share'] = gaps([res['others', n] for n in (0, 4)], [res['switching', n] for n in (0, 4)])
            row.update(more([res['others', n] for n in (0, 4)], [res['switching', n] for n in (0, 4)]))
            rows.append(row)
D = pd.DataFrame(rows)

# ---------------------------------------------------------------- E
# As in by_credibility.py: the economy follows its path without the shock up to
# the quarter before, and the shock and the year of waiting become known together.
TE = 200
base = {kn: solve(dict(P), TE, learner=start(20), pi0=0.025, seed=False, knowledge=kn) for kn in KINDS}
ok &= all(r.converged for r in base.values())


def at_arrival(kn, s0):
    lr = start(20)
    for x in base[kn].pi[1:s0]:
        lr.update(x)
    return lr


rows = []
for rho, tag in ((0.0, 'transitory'), (0.5, 'half'), (0.85, 'persistent')):
    for s0 in (4, 8, 12, 16, 20, 28, 40, 60, 80):
        n_left = TE - s0 + 1
        res = {}
        row = dict(shock=tag, quarters_since_start=s0)
        for kn in KINDS:
            for n in (0, 4):
                eu = np.zeros(n_left); eu[1] = 0.005
                res[kn, n] = solve(dict(P), n_left, eu=eu, rho_u=rho, learner=at_arrival(kn, s0),
                                   pi0=base[kn].pi[s0 - 1], seed=False, phi_pi_path=wait_path(n, n_left), knowledge=kn)
            b = base[kn]
            base_loss = float(((400 * (b.pi[s0:] - PS)) ** 2).sum() + 0.25 * ((100 * b.y[s0:]) ** 2).sum())
            pt = {n: parts(res[kn, n]) for n in (0, 4)}
            row.update({f'share_at_arrival_{kn}': b.theta[s0 - 1], f'inflation_at_arrival_{kn}': 400 * b.pi[s0 - 1],
                        f'cost_of_shock_{kn}': loss(res[kn, 0]) - base_loss,
                        f'extra_wait4_{kn}': loss(res[kn, 4]) - loss(res[kn, 0]),
                        f'pct_of_shock_cost_{kn}': 100 * (loss(res[kn, 4]) - loss(res[kn, 0])) / (loss(res[kn, 0]) - base_loss),
                        f'turn_wait4_{kn}': turning_weight(pt[4][0] - pt[0][0], pt[4][1] - pt[0][1]),
                        f'peak_{kn}': max(400 * res[kn, n].pi[1:].max() for n in (0, 4))})
        ok &= all(r.converged for r in res.values())
        row['gap_pi'], row['gap_share'] = gaps([res['others', n] for n in (0, 4)], [res['switching', n] for n in (0, 4)])
        row.update(more([res['others', n] for n in (0, 4)], [res['switching', n] for n in (0, 4)]))
        rows.append(row)
E = pd.DataFrame(rows)
E['gap_pi_no_shock'], E['gap_share_no_shock'] = gaps([base['others']], [base['switching']])

# ---------------------------------------------------------------- P
POLICIES = (('baseline rule (1.5)', [1.5] * T),
            ('gradual (1.5 to 3.5 over five years)', [1.5 + 2.0 * min(1.0, t / 20) for t in range(T)]),
            ('large (3.5)', [3.5] * T),
            ('large for two years, then baseline', [3.5] * 9 + [1.5] * (T - 9)),
            ('very large (5)', [5.0] * T))
rows = []
for name, path in POLICIES:
    row = dict(policy=name)
    res = {}
    for kn in KINDS:
        r0 = solve(dict(P), T, learner=start(), pi0=0.025, seed=False, phi_pi_path=path, knowledge=kn)
        eu = np.zeros(T); eu[20] = 0.005
        r1 = solve(dict(P), T, eu=eu, rho_u=0.85, learner=start(), pi0=0.025, seed=False, phi_pi_path=path, knowledge=kn)
        res[kn] = (r0, r1)
        a, b = parts(r0)
        row.update({f'quarters_back_{kn}': back(r0), f'output_lost_{kn}': -100 * r0.y[1:].sum() / 4,
                    f'quarters_to_half_share_{kn}': next((t for t in range(T) if r0.theta[t] > 0.5), None),
                    f'loss_{kn}': loss(r0), f'infl_part_{kn}': a, f'out_part_{kn}': b,
                    f'share_when_shock_arrives_{kn}': r0.theta[19], f'extra_loss_{kn}': loss(r1) - loss(r0),
                    f'peak_after_shock_{kn}': 400 * r1.pi[20:].max()})
    ok &= all(r.converged for pair in res.values() for r in pair)
    row['gap_pi'], row['gap_share'] = gaps([res['others'][0]], [res['switching'][0]])
    row['gap_pi_next_shock'], row['gap_share_next_shock'] = gaps([res['others'][1]], [res['switching'][1]])
    row.update(more([res['others'][0]], [res['switching'][0]]))
    rows.append(row)
PD_ = pd.DataFrame(rows)

# ---------------------------------------------------------------- N
TF = 200
rows = []
total = {}
for name, path in (('baseline rule', [1.5] * TF), ('large for two years', [3.5] * 9 + [1.5] * (TF - 9))):
    r0 = {kn: solve(dict(P), TF, learner=start(), pi0=0.025, seed=False, phi_pi_path=path, knowledge=kn) for kn in KINDS}
    ok &= all(r.converged for r in r0.values())
    for kn in KINDS:
        total[name, 0, kn] = parts(r0[kn])
    for yrs in (2, 3, 4, 5, 6, 7, 8, 10, 15):
        q = 4 * yrs
        row = dict(policy=name, years=yrs)
        r1 = {}
        for kn in KINDS:
            eu = np.zeros(TF); eu[q] = 0.005
            r1[kn] = solve(dict(P), TF, eu=eu, rho_u=0.85, learner=start(), pi0=0.025, seed=False, phi_pi_path=path, knowledge=kn)
            total[name, yrs, kn] = parts(r1[kn])
            row.update({f'share_at_arrival_{kn}': r0[kn].theta[q - 1], f'extra_loss_{kn}': loss(r1[kn]) - loss(r0[kn]),
                        f'peak_{kn}': 400 * r1[kn].pi[q:].max()})
        ok &= all(r.converged for r in r1.values())
        row['gap_pi'], row['gap_share'] = gaps([r1['others']], [r1['switching']])
        row.update(more([r1['others']], [r1['switching']]))
        rows.append(row)
N_ = pd.DataFrame(rows)
rows = []
for yrs in (0, 2, 3, 4, 5, 6, 7, 8, 10, 15):
    row = dict(next_shock_year=yrs)
    for kn in KINDS:
        (ab, bb), (al, bl) = total['baseline rule', yrs, kn], total['large for two years', yrs, kn]
        assert al < ab, (yrs, kn)
        row[f'sharp_wins_below_{kn}'] = math.inf if bl <= bb else (ab - al) / (bl - bb)
        row[f'total_baseline_{kn}'] = ab + 0.25 * bb; row[f'total_large_{kn}'] = al + 0.25 * bl
    rows.append(row)
N2 = pd.DataFrame(rows)

# ---------------------------------------------------------------- O
TD = 160
rows = []
for v in (0, 1, 2, 3, 4, 5, 6, 8):
    row = dict(extra_points=v)
    res = {}
    for kn in KINDS:
        ev = np.zeros(TD); ev[1] = v / 400.0
        r = solve(dict(P), TD, ev=ev, rho_v=0.9, learner=start(), pi0=0.025, seed=False, knowledge=kn)
        res[kn] = r
        a = 400 * r.pi
        row.update({f'quarters_back_{kn}': back(r), f'lowest_inflation_{kn}': a[1:].min(),
                    f'quarters_below_1p5_{kn}': int((a[1:] < 1.5).sum()),
                    f'quarters_to_half_share_{kn}': next((t for t in range(TD) if r.theta[t] > 0.5), None),
                    f'share_after_five_years_{kn}': r.theta[20], f'output_lost_{kn}': -100 * r.y[1:].sum() / 4,
                    f'loss_{kn}': loss(r), f'loss_alt_{kn}': loss(r, 4.0)})
    ok &= all(r.converged for r in res.values())
    row['gap_pi'], row['gap_share'] = gaps([res['others']], [res['switching']])
    row.update(more([res['others']], [res['switching']]))
    rows.append(row)
O = pd.DataFrame(rows)

# ---------------------------------------------------------------- L
rows = []
for lam in (0.2, 0.35, 0.6, 0.8):
    p = dict(P); p['lambda_fire'] = lam
    for name, kw in (('cost-push, 2 points', dict(eu=0.005, rho_u=0.85)), ('cost-push, 4 points', dict(eu=0.01, rho_u=0.85)),
                     ('demand, 8 points', dict(er=0.02, rho_r=0.9))):
        res = {}
        for kn in KINDS:
            k2 = {}
            for key, val in kw.items():
                if key in ('eu', 'er'):
                    e = np.zeros(T); e[1] = val; k2[key] = e
                else:
                    k2[key] = val
            res[kn] = solve(p, T, learner=WindowLearner(P['k'], P['eta'], EPS, PS, G, REST), knowledge=kn, **k2)
        ok &= all(r.converged for r in res.values())
        g = gaps([res['others']], [res['switching']])
        rows.append(dict(rational_share=lam, experiment=name, gap_pi=g[0], gap_share=g[1],
                         loss_others=loss(res['others']), loss_switching=loss(res['switching']),
                         peak_others=400 * res['others'].pi.max(), peak_switching=400 * res['switching'].pi.max(),
                         lowest_share_others=res['others'].theta.min(), lowest_share_switching=res['switching'].theta.min()))
L = pd.DataFrame(rows)

assert ok, 'a run did not converge'
out = ROOT / 'output' / 'simulations' / 'section_4_rebuild'
out.mkdir(parents=True, exist_ok=True)
for name, df in (('wait', W), ('wait_demand', D), ('wait_after', E), ('disinflation', PD_), ('next_shock', N_),
                 ('sharp_turning_weight', N2), ('overshoot', O), ('by_rational_share', L)):
    df.to_csv(out / f'kp_{name}.csv', index=False)
pd.set_option('display.width', 260); pd.set_option('display.max_rows', 400); pd.set_option('display.max_columns', 60)
for name, df in (('W', W), ('D', D), ('E', E), ('P', PD_), ('N', N_), ('N2', N2), ('O', O), ('L', L)):
    print(f"\n{name}"); print(df.round(2).to_string(index=False))
