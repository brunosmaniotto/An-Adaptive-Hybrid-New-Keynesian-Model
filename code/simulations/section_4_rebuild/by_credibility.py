"""Results stated by the level of credibility, and what moves with the clock.

A. Waiting a year, by size and persistence of the cost-push shock and by the
   share on the target when it arrives. The central bank leaves inflation out
   of its rule for four (or eight) quarters and then returns to it. Reported
   for the model, for the model with the share frozen, and for the textbook
   model, in which the history does not matter and the size does not either.

B. The cost of bringing inflation back from 10 percent after T quarters there,
   for three rates of reconsideration. The cost in years moves with the rate.
   Against the share that the history leaves on the target it does not.

   A second run starts every economy from the same share on the target, with
   inflation at 10 percent, so that the rate is the only difference.

C. The policy tables of Section 5 at three rates of reconsideration, and with
   the window and the attention cost changed.

D. Waiting a year on a rise in demand, by size, persistence and credibility.

E. When the room to wait comes back. Inflation has been at 10 percent for
   five years and the central bank brings it down with its usual rule. The
   same cost-push shock arrives s quarters after the start of the return, and
   the central bank either follows its rule or leaves inflation out of it for
   a year. What waiting adds to the loss, by s, with the share free and with
   the share held from the quarter of the shock at its value on arrival.

F. The disinflation of Section 5 with the next shock arriving at other dates.

Run from the project root:
    python code/simulations/section_4_rebuild/by_credibility.py
Writes output/simulations/section_4_rebuild/cred_*.csv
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
T = 120
ETAS = (0.05, 0.10, 0.20)


def loss(r, w=0.25):
    return float(((400 * (r.pi[1:] - PS)) ** 2).sum() + w * ((100 * r.y[1:]) ** 2).sum())


def parts(pi, y):
    """The two parts of the loss: squared inflation gaps and squared output gaps."""
    return float(((400 * (pi - PS)) ** 2).sum()), float(((100 * y) ** 2).sum())


def turning_weight(d_infl, d_out):
    """Weight on output above which the second of two policies has the lower loss,
    when it has more of the inflation part (d_infl > 0) and less of the output
    part (d_out < 0). The loss is the inflation part plus the weight times the
    output part, so the difference is linear in the weight and changes sign once.
    inf: the second policy has more of both parts, so no weight favours it.
    0: it has less of both parts."""
    if d_infl > 0 and d_out >= 0:
        return math.inf
    if d_infl <= 0 and d_out <= 0:
        return 0.0
    assert d_infl > 0 > d_out, (d_infl, d_out)
    return -d_infl / d_out


def wait_run(size, rho, th0, n, eta=None, frozen=False, lam=None):
    p = dict(P)
    if lam is not None:
        p['lambda_fire'] = lam
    eu = np.zeros(T); eu[1] = size / 400.0
    e = 0.0 if frozen else (P['eta'] if eta is None else eta)
    lr = WindowLearner(P['k'], e, EPS, PS, G, th0)
    path = None if n == 0 else [0.0] * (n + 1) + [P['phi_pi']] * (T - n - 1)
    return solve(p, T, eu=eu, rho_u=rho, learner=lr, phi_pi_path=path)


# ---------------------------------------------------------------- A
rows = []
for rho in (0.0, 0.5, 0.85):
    for size in (0.5, 1.0, 2.0, 4.0):
        for model, th0, kw in (('switching', REST, {}), ('switching', 0.5, {}), ('switching', 0.2, {}),
                               ('frozen', REST, dict(frozen=True)), ('frozen', 0.5, dict(frozen=True)),
                               ('frozen', 0.2, dict(frozen=True)), ('textbook', REST, dict(lam=1.0))):
            res = {n: wait_run(size, rho, th0, n, **kw) for n in (0, 4, 8)}
            la = loss(res[0])
            pt = {n: parts(res[n].pi[1:], res[n].y[1:]) for n in res}
            rows.append(dict(persistence=rho, size_points=size, model=model, share0=round(th0, 2),
                             converged=all(r.converged for r in res.values()),
                             loss_rule=la, extra_wait4=loss(res[4]) - la, extra_wait8=loss(res[8]) - la,
                             d_infl_wait4=pt[4][0] - pt[0][0], d_out_wait4=pt[4][1] - pt[0][1],
                             turn_wait4=turning_weight(pt[4][0] - pt[0][0], pt[4][1] - pt[0][1]),
                             turn_wait8=turning_weight(pt[8][0] - pt[0][0], pt[8][1] - pt[0][1]),
                             pct_wait4=100 * (loss(res[4]) / la - 1), pct_wait8=100 * (loss(res[8]) / la - 1),
                             pct_wait4_alt=100 * (loss(res[4], 4.0) / loss(res[0], 4.0) - 1),
                             inflation_after_year_rule=400 * res[0].pi[5],
                             inflation_after_year_wait=400 * res[4].pi[5],
                             share_after_2_years_rule=res[0].theta[8], share_after_2_years_wait=res[4].theta[8]))
A = pd.DataFrame(rows)
assert A.converged.all()

# ---------------------------------------------------------------- B
H = 240
rows = []
for eta in ETAS:
    for Tq in (2, 4, 8, 12, 16, 20, 30, 40):
        lr = WindowLearner(P['k'], eta, EPS, PS, G, REST); lr.seed(PS)
        for _ in range(Tq):
            lr.update(0.025)
        s0 = lr.theta
        r = solve(dict(P), H, learner=lr, pi0=0.025, seed=False)
        gap = (r.pi - PS) * 400
        away = np.where(np.abs(gap[1:]) >= 0.5)[0]
        rows.append(dict(eta=eta, quarters_at_10=Tq, share_left=s0, converged=r.converged,
                         output_cost=-r.y[1:].sum() * 100 / 4,
                         quarters_back=int(away[-1] + 2) if len(away) else 1))
B = pd.DataFrame(rows)
assert B.converged.all()

rows = []
for eta in ETAS:
    for s0 in (0.8, 0.6, 0.4, 0.3, 0.2, 0.1, 0.05):
        lr = WindowLearner(P['k'], eta, EPS, PS, G, s0)
        lr.hist = [0.025] * (P['k'] + 2)
        r = solve(dict(P), H, learner=lr, pi0=0.025, seed=False)
        gap = (r.pi - PS) * 400
        away = np.where(np.abs(gap[1:]) >= 0.5)[0]
        rows.append(dict(eta=eta, share_left=s0, converged=r.converged,
                         output_cost=-r.y[1:].sum() * 100 / 4,
                         quarters_back=int(away[-1] + 2) if len(away) else 1,
                         lowest_share=r.theta.min()))
B2 = pd.DataFrame(rows)
assert B2.converged.all()

def start(eta, quarters=40):
    """Baseline learner after the stated number of quarters at 10 percent."""
    lr = WindowLearner(P['k'], eta, EPS, PS, G, REST); lr.seed(PS)
    for _ in range(quarters):
        lr.update(0.025)
    return lr


# ---------------------------------------------------------------- C
def policy_block(tag, k=None, eta=None, eps_scale=1.0):
    """The policy experiments of Section 5 with one behavioural parameter changed.
    gamma * epsilon is held fixed, so the resting share is the same."""
    k = P['k'] if k is None else k
    eta = P['eta'] if eta is None else eta
    eps = EPS * eps_scale
    gam = G * EPS / eps

    def mk(th0=REST, quarters=0):
        lr = WindowLearner(k, eta, eps, PS, gam, th0); lr.seed(PS)
        for _ in range(quarters):
            lr.update(0.025)
        return lr

    rows = []

    def add(experiment, case, value, unit, ok):
        rows.append(dict(variant=tag, eta=eta, k=k, eps_scale=eps_scale, experiment=experiment, case=case,
                         converged=ok, value=value, unit=unit))
    # waiting, two-point shock
    for shock, rho in (('transitory', 0.0), ('persistent', 0.85)):
        for th0 in (REST, 0.5, 0.2):
            res = {}
            for n in (0, 4):
                eu = np.zeros(T); eu[1] = 0.005
                path = None if n == 0 else [0.0] * (n + 1) + [P['phi_pi']] * (T - n - 1)
                res[n] = solve(dict(P), T, eu=eu, rho_u=rho, learner=mk(th0), phi_pi_path=path)
            add(f'wait {shock}', f'share {th0:.2f}', 100 * (loss(res[4]) / loss(res[0]) - 1),
                'change in loss, percent', all(r.converged for r in res.values()))
    # what a sharp tightening leaves five years on, and what the next shock then costs
    for name, path in (('baseline rule', [1.5] * T), ('large for two years', [3.5] * 9 + [1.5] * (T - 9))):
        r0 = solve(dict(P), T, learner=mk(quarters=40), pi0=0.025, seed=False, phi_pi_path=path)
        eu = np.zeros(T); eu[20] = 0.005
        r1 = solve(dict(P), T, eu=eu, rho_u=0.85, learner=mk(quarters=40), pi0=0.025, seed=False, phi_pi_path=path)
        ok = r0.converged and r1.converged
        add('disinflation', f'{name}: share five years on', r0.theta[19], 'share', ok)
        add('disinflation', f'{name}: extra loss from the next shock', loss(r1) - loss(r0), 'loss', ok)
        add('disinflation', f'{name}: output lost', -100 * r0.y[1:].sum() / 4, 'percent of a year', ok)
    # taking inflation below the target
    for v in (0, 2, 4, 6, 8, 10):
        ev = np.zeros(160); ev[1] = v / 400.0
        r = solve(dict(P), 160, ev=ev, rho_v=0.9, learner=mk(quarters=40), pi0=0.025, seed=False)
        a = 400 * r.pi
        away = np.where(abs(a[1:] - 2.0) >= 0.5)[0]
        add('undershoot', f'extra {v}: quarters below 1.5', int((a[1:] < 1.5).sum()), 'quarters', r.converged)
        add('undershoot', f'extra {v}: share five years on', r.theta[20], 'share', r.converged)
        add('undershoot', f'extra {v}: loss', loss(r), 'loss', r.converged)
        add('undershoot', f'extra {v}: lowest inflation', a[1:].min(), 'percent', r.converged)
        add('undershoot', f'extra {v}: quarters back', int(away[-1] + 2) if len(away) else 1, 'quarters', r.converged)
    return rows


rows = []
for eta in ETAS:
    rows += policy_block(f'eta {eta:.2f}', eta=eta)
C = pd.DataFrame(rows)
rows = []
for tag, kw in (('window 1', dict(k=1)), ('window 6', dict(k=6)), ('cost quarter', dict(eps_scale=0.25)),
                ('cost four times', dict(eps_scale=4.0))):
    rows += policy_block(tag, **kw)
C2 = pd.DataFrame(rows)

# ---------------------------------------------------------------- D
def wait_demand(size, rho, th0, n, lam=None):
    p = dict(P)
    if lam is not None:
        p['lambda_fire'] = lam
    er = np.zeros(T); er[1] = size / 400.0
    lr = WindowLearner(P['k'], P['eta'], EPS, PS, G, th0)
    path = None if n == 0 else [0.0] * (n + 1) + [P['phi_pi']] * (T - n - 1)
    return solve(p, T, er=er, rho_r=rho, learner=lr, phi_pi_path=path)


rows = []
for rho in (0.5, 0.9):
    for size in (2.0, 4.0, 8.0):
        for model, th0, lam in (('switching', REST, None), ('switching', 0.5, None), ('switching', 0.2, None),
                                ('textbook', REST, 1.0)):
            res = {n: wait_demand(size, rho, th0, n, lam) for n in (0, 4)}
            la = loss(res[0])
            rows.append(dict(persistence=rho, size_points=size, model=model, share0=round(th0, 2),
                             converged=all(r.converged for r in res.values()),
                             loss_rule=la, extra_wait4=loss(res[4]) - la,
                             pct_wait4=100 * (loss(res[4]) / la - 1),
                             pct_wait4_alt=100 * (loss(res[4], 4.0) / loss(res[0], 4.0) - 1),
                             peak_rule=400 * res[0].pi.max(), peak_wait=400 * res[4].pi.max(),
                             lowest_share_rule=res[0].theta.min(), lowest_share_wait=res[4].theta.min()))
D = pd.DataFrame(rows)

# ---------------------------------------------------------------- E
# The wait is decided when the shock arrives. The economy follows the baseline
# path up to the quarter before, and the shock and the year without a response
# to inflation become known together. (Passing the whole path of the policy
# coefficient to one call of solve() would announce the wait from the first
# quarter, and the rational agents would act on it years ahead.)
TE = 200
rows = []
base = solve(dict(P), TE, learner=start(P['eta'], 20), pi0=0.025, seed=False)


def at_arrival(s0):
    """Learner as it stands at the end of quarter s0 - 1 of the baseline path."""
    lr = start(P['eta'], 20)
    for x in base.pi[1:s0]:
        lr.update(x)
    return lr


restart_gap = 0.0
for rho, tag in ((0.0, 'transitory'), (0.5, 'half'), (0.85, 'persistent')):
    for s0 in (4, 8, 12, 16, 20, 28, 40, 60, 80):
        n_left = TE - s0 + 1
        res = {}
        for n in (0, 4):
            eu = np.zeros(n_left); eu[1] = 0.005
            path = None if n == 0 else [0.0] * (n + 1) + [P['phi_pi']] * (n_left - n - 1)
            res[n] = solve(dict(P), n_left, eu=eu, rho_u=rho, learner=at_arrival(s0), pi0=base.pi[s0 - 1],
                           seed=False, phi_pi_path=path)
        # the restart reproduces a single run in which the shock is a surprise at s0
        eu = np.zeros(TE); eu[s0] = 0.005
        one = solve(dict(P), TE, eu=eu, rho_u=rho, learner=start(P['eta'], 20), pi0=0.025, seed=False)
        restart_gap = max(restart_gap, float(np.abs(one.pi[s0:] - res[0].pi[1:]).max()),
                          float(np.abs(one.theta[s0:] - res[0].theta[1:]).max()))
        base_loss = float(((400 * (base.pi[s0:] - PS)) ** 2).sum() + 0.25 * ((100 * base.y[s0:]) ** 2).sum())
        shock_cost = loss(res[0]) - base_loss
        pt = {n: parts(res[n].pi[1:], res[n].y[1:]) for n in res}
        # the same three runs with the share held, from the quarter of the shock, at its value on arrival
        fz = {}
        for key, size, n in (('none', 0.0, 0), ('rule', 0.005, 0), ('wait', 0.005, 4)):
            eu = np.zeros(n_left); eu[1] = size
            path = None if n == 0 else [0.0] * (n + 1) + [P['phi_pi']] * (n_left - n - 1)
            lr = at_arrival(s0); lr.eta = 0.0
            fz[key] = solve(dict(P), n_left, eu=eu, rho_u=rho, learner=lr, pi0=base.pi[s0 - 1], seed=False,
                            phi_pi_path=path)
            assert float(np.abs(fz[key].theta[1:] - base.theta[s0 - 1]).max()) < 1e-12
        res['fz_none'], res['fz_rule'], res['fz_wait'] = fz['none'], fz['rule'], fz['wait']
        rows.append(dict(shock=tag, quarters_since_start=s0, converged=all(r.converged for r in res.values()),
                         share_at_arrival=base.theta[s0 - 1], inflation_at_arrival=400 * base.pi[s0 - 1],
                         cost_of_shock=shock_cost, extra_wait4=loss(res[4]) - loss(res[0]),
                         pct_of_shock_cost=100 * (loss(res[4]) - loss(res[0])) / shock_cost,
                         peak_rule=400 * res[0].pi[1:].max(), peak_wait=400 * res[4].pi[1:].max(),
                         d_infl_wait4=pt[4][0] - pt[0][0], d_out_wait4=pt[4][1] - pt[0][1],
                         turn_wait4=turning_weight(pt[4][0] - pt[0][0], pt[4][1] - pt[0][1]),
                         cost_of_shock_frozen=loss(fz['rule']) - loss(fz['none']),
                         pct_of_shock_cost_frozen=100 * (loss(fz['wait']) - loss(fz['rule'])) / (loss(fz['rule']) - loss(fz['none'])),
                         restart_gap=restart_gap))
E = pd.DataFrame(rows)
assert restart_gap < 1e-8, restart_gap

# ---------------------------------------------------------------- F
# The date of the next shock. Section 5 lets it arrive five years into the
# disinflation from ten years at 10 percent. Here it arrives after 2 to 15.
def start40():
    lr = WindowLearner(P['k'], P['eta'], EPS, PS, G, REST); lr.seed(PS)
    for _ in range(40):
        lr.update(0.025)
    return lr


TF = 200
rows = []
total = {}                # the two parts of the total loss, disinflation and shock, by policy and date (0: no shock)
for name, path in (('baseline rule', [1.5] * TF), ('large for two years', [3.5] * 9 + [1.5] * (TF - 9))):
    r0 = solve(dict(P), TF, learner=start40(), pi0=0.025, seed=False, phi_pi_path=path)
    total[(name, 0)] = parts(r0.pi[1:], r0.y[1:])
    for yrs in (2, 3, 4, 5, 6, 7, 8, 10, 15):
        q = 4 * yrs
        eu = np.zeros(TF); eu[q] = 0.005
        r1 = solve(dict(P), TF, eu=eu, rho_u=0.85, learner=start40(), pi0=0.025, seed=False, phi_pi_path=path)
        total[(name, yrs)] = parts(r1.pi[1:], r1.y[1:])
        rows.append(dict(policy=name, years=yrs, converged=r0.converged and r1.converged,
                         share_at_arrival=r0.theta[q - 1], inflation_at_arrival=400 * r0.pi[q - 1],
                         extra_loss=loss(r1) - loss(r0), peak=400 * r1.pi[q:].max()))
F = pd.DataFrame(rows)
assert F.converged.all()

# The weight on output below which the large response has the lower total loss.
# It has less of the inflation part. Where it also has less of the output part
# it wins at every weight (inf).
rows = []
for yrs in (0, 2, 3, 4, 5, 6, 7, 8, 10, 15):
    (ab, bb), (al, bl) = total[('baseline rule', yrs)], total[('large for two years', yrs)]
    assert al < ab, yrs
    rows.append(dict(next_shock_year=yrs, infl_part_baseline=ab, out_part_baseline=bb,
                     infl_part_large=al, out_part_large=bl,
                     sharp_wins_below=math.inf if bl <= bb else (ab - al) / (bl - bb)))
F2 = pd.DataFrame(rows)

out = ROOT / 'output' / 'simulations' / 'section_4_rebuild'
out.mkdir(parents=True, exist_ok=True)
A.to_csv(out / 'cred_wait_grid.csv', index=False)
B.to_csv(out / 'cred_cost_of_return.csv', index=False)
B2.to_csv(out / 'cred_cost_by_share.csv', index=False)
D.to_csv(out / 'cred_wait_demand.csv', index=False)
E.to_csv(out / 'cred_wait_after_inflation.csv', index=False)
C.to_csv(out / 'cred_policy_by_rate.csv', index=False)
C2.to_csv(out / 'cred_policy_by_window_cost.csv', index=False)
F.to_csv(out / 'cred_next_shock_date.csv', index=False)
F2.to_csv(out / 'cred_sharp_turning_weight.csv', index=False)
pd.set_option('display.width', 220); pd.set_option('display.max_rows', 400)
print(A[A.model != 'frozen'].round(2).to_string(index=False))
print(B.round(2).to_string(index=False))
print(B2.pivot(index='share_left', columns='eta', values='output_cost').round(2).to_string())
print(D.round(2).to_string(index=False))
print(E.round(2).to_string(index=False))
print(C.pivot_table(index=['experiment', 'case'], columns='eta', values='value', sort=False).round(2).to_string())
print(C2.pivot_table(index=['experiment', 'case'], columns='variant', values='value', sort=False).round(2).to_string())
print('not converged (C2):', C2[~C2.converged][['variant', 'experiment', 'case']].to_string(index=False) if (~C2.converged).any() else 'none')
print(F.round(2).to_string(index=False))
print(F2.round(2).to_string(index=False))
print('not converged:', C[~C.converged][['eta', 'experiment', 'case']].to_string(index=False) if (~C.converged).any() else 'none')
