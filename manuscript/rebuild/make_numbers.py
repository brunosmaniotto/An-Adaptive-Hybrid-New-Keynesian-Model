"""Write numbers.tex and the table bodies of the rebuilt paper from result files.

No result is typed in paper.tex. The text writes \\N{key}; this script defines
every key from the CSV files under output/simulations/. An unknown key stops
the LaTeX run. Run the pipeline first (python code/run_all.py), then from the
project root:  python manuscript/rebuild/make_numbers.py
"""
from pathlib import Path
import math
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
R4 = ROOT / 'output' / 'simulations' / 'section_4_rebuild'
HERE = Path(__file__).resolve().parent
N = {}


def f(x, d=2):
    t = f"{abs(x):.{d}f}"
    return ("$-$" + t) if (x < 0 and float(t) != 0) else t


s = pd.read_csv(R4 / 'analytics_summary.csv').iloc[0]
N['band'] = f(s.band_points)
N['halflife'] = f(s.half_life, 1)
N['thetarest'] = f(s.share_at_rest)
N['thetastar'] = f(s.theta_star)
N['thetastarpct'] = f(100 * s.theta_star, 0)
N['draws'] = f"{int(s.checked):,}".replace(',', '{,}')
N['drawswrong'] = str(int(s.disagreements))
N['gridcells'] = str(int(s.grid_cells))
N['drawsall'] = f"{int(s.draws):,}".replace(',', '{,}')
N['drawsskip'] = str(int(s.draws - s.checked))
assert int(s.disagreements) == 0
# the two cases of the reversed inequality under a rule with no response to inflation
N['split.none.pct'] = f(100 * s.split_none_below, 0)
assert 0 < s.split_none_below < s.split_many_below and abs(s.split_many_below - s.theta_star) < 2e-3
assert bool(s.split_noy_all_many)
assert s.draws_none > 0 and s.draws_many > 0

tp = pd.read_csv(R4 / 'taylor_principle_check.csv')
base = tp[tp.rational_share == 0.35].set_index('share_on_target')
for th in (0.0, 0.1, 0.2):
    N[f'frontier{int(round(100 * th))}'] = f(base.loc[th, 'formula'])

c = pd.read_csv(R4 / 'disinflation_cost_by_credibility.csv')
N['costanchored'] = f(c.output_cost_per_point.iloc[0], 3)
N['costgone'] = f(c.output_cost_per_point.iloc[-1])
N['costratio'] = f(c.output_cost_per_point.iloc[-1] / c.output_cost_per_point.iloc[0], 0)
N['persistanchored'] = f(c.persistence.iloc[0])
N['persistgone'] = f(c.persistence.iloc[-1])
(HERE / 'tab_cost.tex').write_text(''.join(
    f"{r.share_on_target:.2f} & {r.output_cost_per_point:.3f} & {r.persistence:.2f} & {int(r.half_life_quarters)} \\\\\n"
    for r in c.itertuples()) + "\\bottomrule\n")

a = pd.read_csv(R4 / 'time_away.csv')
hi, lo = a[a.inflation == 10.0].set_index('quarters_away'), a[a.inflation == 0.0].set_index('quarters_away')
rows = []
for T in (1, 4, 8, 12, 20, 40, 80):
    rows.append(f"{T} & {hi.loc[T, 'baseline_share_on_target']:.2f} & {int(hi.loc[T, 'baseline_quarters_back'])} & "
                f"{-hi.loc[T, 'baseline_cum_output']:.2f} & {int(lo.loc[T, 'baseline_quarters_back'])} & "
                f"{lo.loc[T, 'baseline_cum_output']:.2f} & {int(hi.loc[T, 'fixed_quarters_back'])} & "
                f"{abs(hi.loc[T, 'fixed_cum_output']):.2f} \\\\\n")
    N[f'share{T}'] = f(hi.loc[T, 'baseline_share_on_target'])
    N[f'cost{T}'] = f(-hi.loc[T, 'baseline_cum_output'])
    N[f'backhi{T}'] = str(int(hi.loc[T, 'baseline_quarters_back']))
    N[f'backlo{T}'] = str(int(lo.loc[T, 'baseline_quarters_back']))
    N[f'gainlo{T}'] = f(lo.loc[T, 'baseline_cum_output'])
(HERE / 'tab_time_away.tex').write_text(''.join(rows) + "\\bottomrule\n")
assert hi.fixed_cum_output.nunique() == 1 and hi.fixed_quarters_back.nunique() == 1
assert (hi.standard_quarters_back == 1).all() and (hi.standard_cum_output.abs() < 0.005).all()
N['fixedcost'] = f(-hi.fixed_cum_output.iloc[0])
N['fixedback'] = str(int(hi.fixed_quarters_back.iloc[0]))

# ---- Section 4: episodes
import pickle
R3 = ROOT / 'output' / 'simulations' / 'section_3'
SLUG = {'textbook': 'textbook', 'kinked curve': 'kinked', 'switching': 'switching', 'fixed share': 'fixed',
        'switching and kinked curve': 'both', 'switching, high credibility': 'high',
        'switching, low credibility': 'low'}
ep = pd.read_csv(R3 / 'episodes.csv')
assert ep.converged.all()
for r in ep.itertuples():
    k = f"ep.{r.experiment.replace('_', '').replace('.', '')}.{SLUG[r.model]}"
    N[k + '.peak'] = f(r.peak, 1)
    N[k + '.trough'] = f(r.trough, 1)
    N[k + '.above'] = str(r.quarters_above_3)
    N[k + '.below'] = str(r.quarters_below_1)
    N[k + '.off'] = str(r.quarters_off_half_point)
    N[k + '.ylow'] = f(-r.output_low, 1)
    N[k + '.yhigh'] = f(r.output_high, 1)
    if r.lowest_share == r.lowest_share:
        N[k + '.share'] = f(r.lowest_share)
el = pd.read_csv(R3 / 'episodes_lambda.csv')
ESL = {'cost_push': 'cost', 'demand_up': 'up', 'demand_down': 'down'}
for r in el.itertuples():
    k = f"el.{ESL[r.experiment]}.{int(round(100 * r.rational_share))}"
    N[k + '.peak'] = f(r.peak, 1)
    N[k + '.trough'] = f(r.trough, 1)
    N[k + '.off'] = str(int(r.quarters_off_half_point))
    if r.lowest_share == r.lowest_share:
        N[k + '.share'] = f(r.lowest_share)
rows_el = []
for lam, g in el.groupby('rational_share'):
    g = g.set_index('experiment')
    sh = g.loc['demand_up', 'lowest_share']
    rows_el.append(f"{lam:.2f} & {g.loc['cost_push', 'peak']:.1f} & {g.loc['demand_up', 'peak']:.1f} & "
                   f"{f(g.loc['demand_down', 'trough'], 1)} & {('%.2f' % sh) if sh == sh else '--'} \\\\\n")
(HERE / 'tab_lambda.tex').write_text(''.join(rows_el) + "\\bottomrule\n")
sm = pd.read_csv(R3 / 'episodes_small.csv').iloc[0]
N['ep.small.corr'] = f(sm.correlation, 3)
N['ep.small.sdratio'] = f(sm.sd_ratio)

E = ep.set_index(['experiment', 'model'])
rows = []
for m in ('textbook', 'kinked curve', 'fixed share', 'switching', 'switching and kinked curve'):
    u, d = E.loc[('demand_up', m)], E.loc[('demand_down', m)]
    sh = '--' if u.lowest_share != u.lowest_share else f"{u.lowest_share:.2f}"
    name = {'textbook': 'Textbook', 'kinked curve': 'Textbook, kinked Phillips curve', 'fixed share': 'Anchored, nobody switches',
            'switching': 'Anchored, with switching', 'switching and kinked curve': 'With switching and the kink'}[m]
    rows.append(f"{name} & {u.peak:.1f} & {int(u.quarters_off_half_point)} & {f(d.trough, 1)} & {int(d.quarters_off_half_point)} & {sh} \\\\\n")
(HERE / 'tab_demand.tex').write_text(''.join(rows) + "\\bottomrule\n")

rows = []
for rho in ('0.0', '0.5', '0.85'):
    t, x_, s_ = (E.loc[(f'persist_{rho}', m)] for m in ('textbook', 'fixed share', 'switching'))
    rows.append(f"Persistence {rho.rstrip('0').rstrip('.') or '0'} & {t.peak:.1f} & {int(t.quarters_above_3)} & "
                f"{x_.peak:.1f} & {int(x_.quarters_above_3)} & "
                f"{s_.peak:.1f} & {int(s_.quarters_above_3)} & {s_.lowest_share:.2f} \\\\\n")
(HERE / 'tab_supply.tex').write_text(''.join(rows) + "\\bottomrule\n")

tm = pd.read_csv(R3 / 'three_model_comparison.csv')
assert tm.converged.all()
TS = {'standard': 'textbook', 'standard + kinked curve': 'kinked', 'rule switching': 'switching',
      'rule switching + kinked curve': 'both'}
CS = {'demand and supply': 'mix', 'demand only': 'demand', 'supply only': 'supply',
      'demand and supply, faster policy': 'mixfast'}
for r in tm.itertuples():
    k = f"tm.{CS[r.case]}.{TS[r.model]}"
    N[k + '.peak'] = f(r.peak, 1)
    N[k + '.down'] = str(int(r.quarters_to_below_3))

lg = pickle.load(open(R3 / 'transmission_lags.pkl', 'rb'))['lags']
for th, v in lg.items():
    k = f"lag.{int(round(100 * th))}"
    N[k + '.quarters'] = str(int(v['convergence']))
    N[k + '.peak'] = f(v['peak'], 1)
pc = pickle.load(open(R3 / 'phillips_curve.pkl', 'rb'))
N['pc.true'] = f(pc['true_kappa'], 3)
for name, v in pc['estimates'].items():
    N[f'pc.{name}.slope'] = f(v['kappa_standard'], 3)
    N[f'pc.{name}.ar'] = f(v['rho_ar1'])
    N[f'pc.{name}.lag'] = f(v['gamma_b'])

# ---- Section 5: policy
def pct(x):
    return ("+" if x > 0 else "") + f(x, 0)


pw = pd.read_csv(R3 / 'policy_wait.csv')
for r in pw.itertuples():
    k = f"pw.{r.shock}.{r.economy}"
    N[k + '.w4'] = pct(r.wait4_loss_change_pct)
    N[k + '.w8'] = pct(r.wait8_loss_change_pct)
    N[k + '.w4n'] = f(abs(r.wait4_loss_change_pct), 0)
    N[k + '.w8n'] = f(abs(r.wait8_loss_change_pct), 0)
    N[k + '.w4alt'] = pct(r.wait4_loss_change_pct_alt)
    N[k + '.w8alt'] = pct(r.wait8_loss_change_pct_alt)
    N[k + '.trough'] = f(-r.trough_respond, 1)
    N[k + '.troughwait'] = f(-r.trough_wait4, 1)
W = pw.set_index(['shock', 'economy'])
NAME = {'textbook': 'Textbook model', 'high': 'Share on target 0.92', 'medium': 'Share on target 0.5',
        'low': 'Share on target 0.2'}
rows = []
for e in ('textbook', 'high', 'medium', 'low'):
    t, q = W.loc[('transitory', e)], W.loc[('persistent', e)]
    rows.append(f"{NAME[e]} & {pct(t.wait4_loss_change_pct)} & {pct(q.wait4_loss_change_pct)} & {pct(q.wait8_loss_change_pct)} & "
                f"{-q.trough_respond:.1f} & {-q.trough_wait4:.1f} \\\\\n")
(HERE / 'tab_wait.tex').write_text(''.join(rows) + "\\bottomrule\n")

PSLUG = {'baseline rule (1.5)': 'base', 'gradual (1.5 to 3.5 over five years)': 'gradual', 'large (3.5)': 'large',
         'large for two years, then baseline': 'largetemp', 'very large (5)': 'verylarge'}
PNAME = {'base': 'Baseline rule, 1.5', 'gradual': 'Gradual, 1.5 to 3.5 over five years', 'large': 'Large, 3.5',
         'largetemp': 'Large for two years, then 1.5', 'verylarge': 'Very large, 5'}
pdis = pd.read_csv(R3 / 'policy_disinflation.csv')
rows = []
for r in pdis.itertuples():
    k = f"pd.{PSLUG[r.policy]}.{r.shares}"
    N[k + '.back'] = str(int(r.quarters_back))
    N[k + '.out'] = f(r.output_lost, 1)
    N[k + '.trough'] = f(-r.trough, 1)
    N[k + '.loss'] = f(r.loss, 0)
    N[k + '.lossalt'] = f(r.loss_alt, 0)
    if r.shares == 'free':
        N[k + '.half'] = str(int(r.quarters_to_half_share))
        rows.append(f"{PNAME[PSLUG[r.policy]]} & {int(r.quarters_back)} & {r.output_lost:.1f} & {-r.trough:.1f} & "
                    f"{int(r.quarters_to_half_share)} & {r.loss:.0f} & {r.loss_alt:.0f} \\\\\n")
(HERE / 'tab_disinflation.tex').write_text(''.join(rows) + "\\bottomrule\n")
ps = pd.read_csv(R3 / 'policy_second_shock.csv')
for r in ps.itertuples():
    k = f"ps.{PSLUG[r.policy]}"
    N[k + '.share'] = f(r.share_when_shock_arrives)
    N[k + '.extra'] = f(r.extra_loss, 0)
    N[k + '.extraalt'] = f(r.extra_loss_alt, 0)
    N[k + '.peak'] = f(r.peak_after_shock, 1)
    N[k + '.above'] = str(int(r.quarters_above_3))
D = pdis[pdis.shares == 'free'].set_index('policy')
for r in ps.itertuples():
    k = f"ps.{PSLUG[r.policy]}"
    N[k + '.total'] = f(r.extra_loss + D.loc[r.policy, 'loss'], 0)
    N[k + '.totalalt'] = f(r.extra_loss_alt + D.loc[r.policy, 'loss_alt'], 0)

po = pd.read_csv(R3 / 'policy_overshoot.csv')
LSLUG = {'baseline': 'base', 'experience': 'exp', 'long memory': 'mem'}
rows = []
for r in po.itertuples():
    k = f"po.{LSLUG[r.learner]}.{int(r.extra_points)}"
    N[k + '.first'] = str(int(r.first_quarter_within_half_point))
    N[k + '.back'] = str(int(r.quarters_back))
    N[k + '.low'] = f(r.lowest_inflation, 2)
    N[k + '.below'] = str(int(r.quarters_below_1p5))
    N[k + '.half'] = str(int(r.quarters_to_half_share))
    N[k + '.share'] = f(r.share_after_five_years)
    N[k + '.out'] = f(r.output_lost, 1)
    N[k + '.trough'] = f(-r.trough, 1)
    N[k + '.loss'] = f(r.loss, 0)
    N[k + '.lossalt'] = f(r.loss_alt, 0)
    if r.learner == 'baseline':
        rows.append(f"{int(r.extra_points)} & {int(r.first_quarter_within_half_point)} & {f(r.lowest_inflation, 2)} & "
                    f"{int(r.quarters_back)} & {int(r.quarters_to_half_share)} & {r.share_after_five_years:.2f} & "
                    f"{r.output_lost:.1f} & {r.loss:.0f} & {r.loss_alt:.0f} \\\\\n")
(HERE / 'tab_overshoot.tex').write_text(''.join(rows) + "\\bottomrule\n")
b = po[po.learner == 'baseline']
ok = b[b.quarters_below_1p5 == 0]
N['po.base.maxok'] = str(int(ok.extra_points.max()))
N['po.base.minbad'] = str(int(b[b.quarters_below_1p5 > 0].extra_points.min()))
N['bandlow'] = f(2.0 - float(N['band']), 2)

# ---------------------------------------------------------------- Section 6
ri = pd.read_csv(R4 / 'rising_inflation.csv')
rows = []
WORDS = {'stable': 'unique', 'explosive': 'none', 'indeterminate': 'many'}
for r in ri.itertuples():
    rows.append(f"{int(r.quarters_rising)} & {int(r.inflation_reached)} & {r.target:.2f} & {r.trend:.2f} & "
                f"{r.response_needed_fixed_shares:.2f} & {WORDS[r.baseline_rule_fixed_shares]} \\\\\n")
(HERE / 'tab_rising.tex').write_text(''.join(rows) + "\\bottomrule\n")
free = ri[ri.response_needed_fixed_shares == 0.0]
bound = ri[ri.response_needed_fixed_shares > 1.5]
assert free.quarters_rising.max() < bound.quarters_rising.min()
assert (bound.baseline_rule_fixed_shares != 'stable').all() and (free.baseline_rule_fixed_shares == 'stable').all()
N['ri.lastfree'] = str(int(free.quarters_rising.max()))
N['ri.lastfree.target'] = f(free.loc[free.quarters_rising.idxmax(), 'target'])
N['ri.firstbound'] = str(int(bound.quarters_rising.min()))
N['ri.firstbound.target'] = f(bound.loc[bound.quarters_rising.idxmin(), 'target'])
N['ri.needmin'] = f(bound.response_needed_fixed_shares.min())
N['ri.needmax'] = f(bound.response_needed_fixed_shares.max())
assert bound.baseline_rule_fixed_shares.nunique() == 1
N['ri.fail'] = {'explosive': 'no bounded solution', 'indeterminate': 'many bounded solutions'}[bound.baseline_rule_fixed_shares.iloc[0]]
# the simulated returns are not used; the text only says that they pass through deep deflation
assert (bound.simulated_lowest_inflation < -10.0).all()
smap = pd.read_csv(R4 / 'stability_map.csv')
m35 = smap[(smap.lam - 0.35).abs() < 1e-9].set_index('target_share')
for th in (0.0, 0.05, 0.1, 0.15, 0.2, 0.25):
    row = m35.loc[[x for x in m35.index if abs(x - th) < 1e-9][0]]
    N[f"sm.trend.{int(round(100 * th))}"] = f(row.rest_trend)
    N[f"sm.last.{int(round(100 * th))}"] = f(row.rest_last)
st = pd.read_csv(R4 / 'stabilization.csv')
# Only the count of roots at fixed shares is used (column map_at_start). The simulated
# returns in this file are not: several of those runs do not converge.
fz = st[(st.strategy == 'freeze') & (st.phi_pi == 1.5)].iloc[0]
assert fz.map_at_start == 'explosive'
N['st.start.target'] = f(fz.cb0); N['st.start.trend'] = f(fz.tf0)
rs = st[(st.strategy == 'reset') & (st.phi_pi == 1.5)].sort_values('transition_q')
ok = rs[rs.map_at_start == 'stable']
assert (rs[rs.transition_q >= ok.transition_q.min()].map_at_start == 'stable').all()
q = int(ok.transition_q.min())
N['st.reset.minq'] = ['zero', 'one quarter', 'two quarters', 'three quarters', 'four quarters'][q]
N['st.reset.target'] = f(ok.cb0.iloc[0])
sc = pd.read_csv(R4 / 'scar_length.csv')
N['sc.maxgap'] = {0: 'zero', 1: 'one', 2: 'two'}[int(math.ceil((sc.scar_quarters - sc.formula).abs().max()))]
_s = sc[(sc.delta - 0.9).abs() < 1e-9].set_index('episode_inflation').scar_quarters
N['sc.90.ratio'] = f(_s[400] / _s[4], 0)
RATES = (4, 12, 50, 400)
rows = []
for d in (0.8, 0.9, 0.95):
    cells = []
    for a in RATES:
        r = sc[((sc.delta - d).abs() < 1e-9) & (sc.episode_inflation == a)].iloc[0]
        k = f"sc.{int(round(100 * d))}.{a}"
        N[k + '.quarters'] = str(int(r.scar_quarters))
        N[k + '.years'] = f(r.scar_quarters / 4, 0)
        cells.append(str(int(r.scar_quarters)))
    rows.append(f"{d:.2f} & " + ' & '.join(cells) + " \\\\\n")
(HERE / 'tab_scar.tex').write_text(''.join(rows) + "\\bottomrule\n")
for T in (4, 8, 12, 20, 40, 80):
    N[f'ex.hi.{T}.back'] = str(int(hi.loc[T, 'experience_quarters_back']))
    N[f'ex.lo.{T}.back'] = str(int(lo.loc[T, 'experience_quarters_back']))
    N[f'ex.lo.{T}.gain'] = f(lo.loc[T, 'experience_cum_output'], 1)
    N[f'ex.hi.{T}.out'] = f(-hi.loc[T, 'experience_cum_output'], 1)

# ---------------------------------------------------------------- Section 7
RE = ROOT / 'output' / 'empirical' / 'survey_test'
ev = pd.read_csv(RE / 'evidence_surveys.csv')
evr = pd.read_csv(RE / 'evidence_surveys_robustness.csv').set_index(['sample', 'survey'])
WHO = {'households': 'hh', 'professionals': 'pro'}
MOD = {'fixed weight': 'fixed', 'switching': 'switch', 'constant gain': 'gain'}
for r in ev.itertuples():
    k = f"ev.{r.sample}.{WHO[r.survey]}.{MOD[r.model]}"
    N[k + '.rmse'] = f(r.rmse_test)
    N[k + '.r2'] = f(r.r2)
    N[k + '.coef'] = f(r.coef)
    N[f"ev.{r.sample}.{WHO[r.survey]}.ntest"] = str(int(r.n_test))
rows = []
SNAME = {'long': 'to 2007 / from 2008', 'recent': '1992--2019 / from 2020'}
for who in ('households', 'professionals'):
    for smp in ('long', 'recent'):
        e = ev[(ev.survey == who) & (ev['sample'] == smp)].set_index('model')
        q = evr.loc[(smp, who)]
        N[f"evr.{smp}.{WHO[who]}.fixed"] = str(int(q.beats_fixed_weight))
        N[f"evr.{smp}.{WHO[who]}.gain"] = str(int(q.beats_constant_gain))
        N['evr.settings'] = str(int(q.settings))
        rows.append(f"{who.capitalize()} & {SNAME[smp]} & {e.loc['fixed weight', 'rmse_test']:.2f} & "
                    f"{e.loc['switching', 'rmse_test']:.2f} & {e.loc['constant gain', 'rmse_test']:.2f} & "
                    f"{int(q.beats_fixed_weight)} & {int(q.beats_constant_gain)} \\\\\n")
(HERE / 'tab_surveys.tex').write_text(''.join(rows) + "\\bottomrule\n")
evp = pd.read_csv(RE / 'evidence_persistence.csv')
for r, tag in zip(evp.itertuples(), ('all', 'post')):
    N[f'evp.{tag}.anch'] = f(r.ar_anchored)
    N[f'evp.{tag}.not'] = f(r.ar_not)
    N[f'evp.{tag}.inter'] = f(r.interaction)
    N[f'evp.{tag}.t'] = f(r.interaction_t, 1)
    N[f'evp.{tag}.nanch'] = str(int(r.quarters_anchored))
    N[f'evp.{tag}.nnot'] = str(int(r.quarters_not))

# ---------------------------------------------------------------- fix pass, stage 1
# the second steady states under a rule that violates the Taylor principle
sr = pd.read_csv(R4 / 'second_resting_point.csv')
sthr = pd.read_csv(R4 / 'second_threshold.csv')
ss = pd.read_csv(R4 / 'second_summary.csv').iloc[0]
N['sr.tpfrontier'] = f(ss.tp_frontier)
rows = []
for r in sr.itertuples():
    k = f"sr.{int(round(100 * r.phi_pi))}"
    g = sthr[sthr.phi_pi == r.phi_pi].sort_values('eta')
    if r.exists:
        if r.phi_pi in (0.0, 0.5, 0.9):              # the rows quoted in the text
            N[k + '.d'] = f(r.distance_points); N[k + '.share'] = f(r.share)
        if r.phi_pi == 0.0:
            N[k + '.y'] = f(r.output_gap_pct, 1)
            N[k + '.lo'] = f(2.0 - r.distance_points); N[k + '.hi'] = f(2.0 + r.distance_points)
        rows.append(f"{r.phi_pi:.2f} & {r.distance_points:.2f} & {r.share:.2f} & {r.output_gap_pct:.1f} & "
                    + ' & '.join(f"{v:.2f}" for v in g.largest_miss_with_path) + " \\\\\n")
    else:
        assert g.back_from_8_points.all()
        if r.phi_pi == 1.5:
            assert g.quarters_from_8_points.min() == g.quarters_from_8_points.max()   # the same at the three rates
            N[k + '.q8'] = str(int(g.quarters_from_8_points.min()))
        rows.append(f"{r.phi_pi:.2f} & none & & & \\multicolumn{{3}}{{c}}{{every miss tried}} \\\\\n")
(HERE / 'tab_second.tex').write_text(''.join(rows) + "\\bottomrule\n")
ex = sr[sr.exists]
assert (ex.stable_roots == ex.stable_roots.iloc[0]).all() and (ex.stable_needed == ex.stable_needed.iloc[0]).all()
assert ex.stable_roots.iloc[0] < ex.stable_needed.iloc[0]          # every one of them is unstable
N['sr.stable'] = ['no', 'one', 'two', 'three', 'four'][int(ex.stable_roots.iloc[0])]
N['sr.needed'] = ['no', 'one', 'two', 'three', 'four'][int(ex.stable_needed.iloc[0])]
N['sr.bandratio.min'] = f(ex.band_ratio.min(), 1); N['sr.bandratio.max'] = f(ex.band_ratio.max(), 1)
thx = sthr[sthr.largest_miss_with_path.notna()]
N['sr.ratio.min'] = f(100 * (thx.ratio_to_second.min() - 1), 0); N['sr.ratio.max'] = f(100 * (thx.ratio_to_second.max() - 1), 0)
assert thx.ratio_to_second.min() > 1.0
sm_ = pd.read_csv(R4 / 'second_margin.csv')
for phi in (0.0, 0.5):
    g = sm_[sm_.phi_pi == phi].sort_values('rational_share')
    assert g.rational_share.iloc[0] == 0.0 and abs(g.rational_share.iloc[-1] - 0.35) < 1e-9
    assert g.ratio_to_second.is_monotonic_increasing and g.ratio_to_second.iloc[0] > 1.0   # wider with more rational agents, there without them
    base = sthr[(sthr.phi_pi == phi) & ((sthr.eta - g.eta.iloc[0]).abs() < 1e-9)].ratio_to_second.iloc[0]
    assert abs(base - g.ratio_to_second.iloc[-1]) < 0.005                                   # the same number as in the table
    N[f"srm.{int(100 * phi)}.lam0"] = f(100 * (g.ratio_to_second.iloc[0] - 1), 0)
    N[f"srm.{int(100 * phi)}.base"] = f(100 * (g.ratio_to_second.iloc[-1] - 1), 0)
sn = pd.read_csv(R4 / 'second_no_output_response.csv')
assert sn.stable_roots.iloc[0] > sn.stable_needed.iloc[0] and sn.stable_roots.iloc[-1] < sn.stable_needed.iloc[-1]
N['sr.noy.indet.phi'] = f(sn[sn.stable_roots > sn.stable_needed].phi_pi.max())
N['sr.noy.indet.roots'] = ['no', 'one', 'two', 'three', 'four'][int(sn.stable_roots.iloc[0])]
sb = pd.read_csv(R4 / 'second_beyond.csv')
WORD = ['no', 'one', 'two', 'three', 'four']
b0, b6 = sb[sb.rational_share < 0.5], sb[sb.rational_share > 0.5]
assert (b0.stable_roots_no_credibility == 0).all() and not b0.path_back.any()      # baseline: no bounded solution, no path
assert (b6.stable_roots_no_credibility == 2).all() and b6.path_back.all()          # 0.6: many solutions, a path is found
N['sr.zero.base'] = WORD[int(b0.stable_roots_no_credibility.iloc[0])]
N['sr.zero.lam60'] = WORD[int(b6.stable_roots_no_credibility.iloc[0])]
N['sr.lam60.mult'] = f(sb.multiple.iloc[0], 1)
sv = pd.read_csv(R4 / 'second_sensitivity.csv').set_index('case')
for case, tag in (('baseline', 'base'), ('window of 1 quarter', 'k1'), ('window of 6 quarters', 'k6'),
                  ('attention cost a quarter as large', 'epsq'), ('attention cost four times as large', 'eps4'),
                  ('choice ten times as sharp', 'g10'), ('no rational agents', 'lam0'), ('rational share 0.6', 'lam60')):
    N[f'srs.{tag}.0'] = f(sv.loc[case, 'distance_0'])
assert abs(sv.loc['a twentieth reconsider', 'distance_0'] - sv.loc['baseline', 'distance_0']) < 1e-12
assert abs(sv.loc['a fifth reconsider', 'distance_0'] - sv.loc['baseline', 'distance_0']) < 1e-12
N['srs.min'] = f(sv[['distance_0', 'distance_50', 'distance_90']].min().min())
N['srs.max'] = f(sv[['distance_0', 'distance_50', 'distance_90']].max().max())
sc = pd.read_csv(R4 / 'second_shock_contrast.csv')
for r in sc[sc.phi_pi == 0.0].itertuples():
    N[f"srx.{int(round(100 * r.phi_pi))}.{int(round(100 * r.eta)):02d}"] = \
        ('more than ' + f(r.largest_cost_push, 0)) if r.capped else f(r.largest_cost_push)
N['brest'] = f(1 - (1 - 0.35) * float(s.share_at_rest))
bs = pd.read_csv(R4 / 'band_smooth.csv')
for r in bs.itertuples():
    N[f"bs.{int(round(100 * r.distance_points))}"] = f(r.share)
se = pd.read_csv(R3 / 'sensitivity.csv')
assert se.demand_converged.all() and se.cost_converged.all()
SES = {'baseline': 'base', 'window of 1 quarter': 'k1', 'window of 2 quarters': 'k2', 'window of 6 quarters': 'k6',
       'a twentieth reconsider': 'eta05', 'a fifth reconsider': 'eta20', 'attention cost a quarter as large': 'epsq',
       'attention cost four times as large': 'eps4', 'choice four times as sharp': 'g4', 'choice ten times as sharp': 'g10',
       'last-inflation rule scored two quarters ahead': 'lag2'}
rows = []
for r in se.itertuples():
    k = f"se.{SES[r.case]}"
    N[k + '.band'] = f(r.band_points)
    N[k + '.dpeak'] = f(r.demand_peak, 1); N[k + '.doff'] = str(int(r.demand_quarters_off)); N[k + '.dshare'] = f(r.demand_lowest_share)
    N[k + '.cpeak'] = f(r.cost_peak, 1); N[k + '.coff'] = str(int(r.cost_quarters_off)); N[k + '.cshare'] = f(r.cost_lowest_share)
    label = 'Rival rule scored two quarters ahead' if SES[r.case] == 'lag2' else r.case[0].upper() + r.case[1:]
    rows.append(f"{label} & {r.band_points:.2f} & {r.demand_peak:.1f} & {int(r.demand_quarters_off)} & "
                f"{r.demand_lowest_share:.2f} & {r.cost_peak:.1f} & {int(r.cost_quarters_off)} & {r.cost_lowest_share:.2f} \\\\\n")
(HERE / 'tab_sensitivity.tex').write_text(''.join(rows) + "\\bottomrule\n")
N['se.dshare.min'] = f(se.demand_lowest_share.min()); N['se.dshare.max'] = f(se.demand_lowest_share.max())
N['se.dpeak.min'] = f(se.demand_peak.min(), 1); N['se.dpeak.max'] = f(se.demand_peak.max(), 1)

# ---------------------------------------------------------------- fix pass, stage 3
for name, v in pc['mc'].items():                     # Phillips curve on simulated data, over draws
    for stat, tag, dec in (('kappa_standard', 'slope', 3), ('rho_ar1', 'ar', 2), ('gamma_b', 'lag', 2)):
        N[f'pcm.{name}.{tag}'] = f(v[stat]['median'], dec)
        N[f'pcm.{name}.{tag}.lo'] = f(v[stat]['p5'], dec)
        N[f'pcm.{name}.{tag}.hi'] = f(v[stat]['p95'], dec)
N['pcm.draws'] = str(int(pc['mc_draws']))
N['pcm.quarters'] = str(int(pc['T']))
assert min(pc['mc_ordered'].values()) == 1.0         # the text says "in every draw"

lo = pd.read_csv(R4 / 'local_order.csv')
assert lo.converged.all()
sm_ = lo[lo.size_points <= 0.0125]
N['lo.share'] = f(sm_.share_ratio.mean(), 1)
N['lo.gap'] = f(sm_.gap_ratio.mean(), 1)
assert abs(sm_.share_ratio - 4).max() < 0.05 and abs(sm_.gap_ratio - 8).max() < 0.1

pt = pd.read_csv(RE / 'evidence_passthrough.csv').set_index(['sample', 'state'])
rows = []
for state, label in (('high', 'Three quarters or more'), ('middle', 'One half to three quarters'), ('low', 'Less than one half')):
    cells = []
    for smp in ('all', 'post'):
        r = pt.loc[(smp, state)]
        N[f'ept.{smp}.{state}.slope'] = f(r.slope); N[f'ept.{smp}.{state}.n'] = str(int(r.quarters))
        cells += [f(r.slope), f(r.t, 1), str(int(r.quarters))]
    rows.append(f"{label} & " + ' & '.join(cells) + " \\\\\n")
(HERE / 'tab_passthrough.tex').write_text(''.join(rows) + "\\bottomrule\n")
r = pt.loc[('all', 'low')]
N['ept.all.low.early'] = str(int(r.quarters - pt.loc[('post', 'low')].quarters))   # low-credibility quarters before 1992
epi = pd.read_csv(RE / 'evidence_episode.csv').set_index('key').value
for k, v in epi.items():
    dec = 1 if (k.startswith('peak') or k.startswith('inter_t') or k.startswith('excess')) else 2
    N['epi.' + k.replace('_', '.')] = f(v, dec)

# ---------------------------------------------------------------- fix pass, stage 4
sg = pd.read_csv(R4 / 'starting_guess.csv')
assert sg.converged.all() and sg.max_gap_points.max() < 1e-6
N['sg.runs'] = str(len(sg))
assert pd.read_csv(R3 / 'episodes.csv').converged.all()      # Appendix A: "all runs converged"
# the Phillips curve at rest: weights on expected inflation, lagged inflation and the target
_beta, _lam, _kap = 0.99, 0.35, 0.024
_rest = float(s.share_at_rest)
N['drawsall'] = f"{int(s.draws):,}".replace(',', '{,}')
N['drawsdropped'] = str(int(s.draws - s.checked))
N['cal.wfwd'] = f(_beta * _lam)
N['cal.wlag'] = f(_beta * (1 - _lam) * (1 - _rest))
N['cal.wtarget'] = f(_beta * (1 - _lam) * _rest)
_B = 1 - (1 - _lam) * _rest
N['cal.longrun'] = f(4 * _kap / (1 - _beta * _B))             # annual points of inflation per point of permanent output gap

# ---------------------------------------------------------------- draft 14: what the rational agents know
KN = (('naive', 'Naive', 'naive'), ('others', 'Know the others', 'others'), ('switching', 'Know the switching', 'full'))
EK = {'cost_push': 'cost', 'demand_up': 'up', 'demand_down': 'down'}
ks = pd.read_csv(R4 / 'knowledge_shocks.csv')
for r in ks.itertuples():
    k = f"rk.{EK[r.experiment]}.{int(round(100 * r.rational_share))}.{dict((a_, c_) for a_, b_, c_ in KN)[r.knowledge]}"
    N[k + '.peak'] = f(r.peak, 1); N[k + '.peak2'] = f(r.peak); N[k + '.trough'] = f(r.trough, 1)
    N[k + '.share'] = f(r.lowest_share); N[k + '.off'] = str(int(r.quarters_off_half_point))
    N[k + '.outlow'] = f(-r.output_low, 1)
kr = pd.read_csv(R4 / 'knowledge_return.csv')
for r in kr.itertuples():
    k = f"rk.ret.{int(r.quarters_at_10)}.{dict((a_, c_) for a_, b_, c_ in KN)[r.knowledge]}"
    N[k + '.cost'] = f(r.output_cost); N[k + '.back'] = str(int(r.quarters_back)); N[k + '.share5'] = f(r.share_after_5_years)
kw = pd.read_csv(R4 / 'knowledge_wait.csv')
for r in kw.itertuples():
    k = f"rk.wait.{r.shock}.{int(round(100 * r.share0))}.{dict((a_, c_) for a_, b_, c_ in KN)[r.knowledge]}"
    N[k + '.pct'] = pct(r.wait_change_pct); N[k + '.loss'] = f(r.loss_rule, 0); N[k + '.peak'] = f(r.peak_rule, 1)
kg = pd.read_csv(R4 / 'knowledge_gap.csv').set_index('experiment')
N['rk.gap.others'] = f(kg.gap_others_points.max()); N['rk.gap.naive'] = f(kg.gap_naive_points.max(), 1)
N['rk.gap.others.share'] = f(kg.gap_others_share.max()); N['rk.gap.naive.share'] = f(kg.gap_naive_share.max())
assert kg.gap_others_points.max() < 0.1 < kg.gap_naive_points.min()
K35 = ks[ks.rational_share == 0.35].set_index(['experiment', 'knowledge'])
KR, KW = kr.set_index(['quarters_at_10', 'knowledge']), kw.set_index(['shock', 'share0', 'knowledge'])
_hi = kw.share0.max()
rows = []
for kind, label, _ in KN:
    rows.append(f"{label} & {K35.loc[('cost_push', kind), 'peak']:.1f} & {K35.loc[('demand_up', kind), 'peak']:.1f} & "
                f"{f(K35.loc[('demand_down', kind), 'trough'], 1)} & {K35.loc[('demand_up', kind), 'lowest_share']:.2f} & "
                f"{KR.loc[(12, kind), 'output_cost']:.2f} & {KR.loc[(20, kind), 'output_cost']:.2f} & "
                f"{pct(KW.loc[('persistent', _hi, kind), 'wait_change_pct'])} & {pct(KW.loc[('persistent', 0.2, kind), 'wait_change_pct'])} \\\\\n")
(HERE / 'tab_knowledge.tex').write_text(''.join(rows) + "\\bottomrule\n")
rows = []
KL = ks.set_index(['rational_share', 'knowledge', 'experiment'])
for lam in (0.2, 0.35, 0.6):
    for kind, label, _ in KN:
        g = KL.loc[(lam, kind)]
        rows.append(f"{lam:.2f} & {label} & {g.loc['cost_push', 'peak']:.1f} & {g.loc['cost_push', 'lowest_share']:.2f} & "
                    f"{g.loc['demand_up', 'peak']:.1f} & {f(g.loc['demand_down', 'trough'], 1)} & "
                    f"{g.loc['demand_up', 'lowest_share']:.2f} & {int(g.loc['demand_up', 'quarters_off_half_point'])} \\\\\n")
    if lam != 0.6:
        rows.append("\\addlinespace\n")
(HERE / 'tab_knowledge_lambda.tex').write_text(''.join(rows) + "\\bottomrule\n")
rows = []
for Tq in (4, 12, 20, 40):
    cells = [f"{Tq // 4}", f"{KR.loc[(Tq, 'switching'), 'share_left']:.2f}"]
    for kind, _, _ in KN:
        cells += [str(int(KR.loc[(Tq, kind), 'quarters_back'])), f"{KR.loc[(Tq, kind), 'output_cost']:.2f}"]
    rows.append(' & '.join(cells) + " \\\\\n")
(HERE / 'tab_knowledge_return.tex').write_text(''.join(rows) + "\\bottomrule\n")
# the economy with naive rational agents and no shock: inflation gap follows a first-order
# difference equation with root b (beta (1 + sigma phi_y) + kappa sigma) / (1 + sigma phi_y + kappa sigma phi_pi)
_sig, _fy = 1.0, 0.125


def _naive_root(share, fpi):
    b_ = (1 - _lam) * (1 - share)
    return b_ * (_beta * (1 + _sig * _fy) + _kap * _sig) / (1 + _sig * _fy + _kap * _sig * fpi)


N['rk.root.gone'] = f(_naive_root(0.0, 1.5)); N['rk.root.gone.weak'] = f(_naive_root(0.0, 0.0))
N['rk.root.rest'] = f(_naive_root(_rest, 1.5))
N['rk.root.bmax'] = f((1 + _sig * _fy) / (_beta * (1 + _sig * _fy) + _kap * _sig))
assert _naive_root(0.0, 0.0) < 1 and _naive_root(0.0, 1.5) < 2 / 3
assert pd.read_csv(R4 / 'knowledge_naive_root.csv').gap.max() < 1e-8      # the closed form against the solver

# ---------------------------------------------------------------- draft 14: waiting, by shock and credibility
wg = pd.read_csv(R4 / 'cred_wait_grid.csv')
assert wg.converged.all()
SIZES = sorted(wg.size_points.unique())


def sz(x):
    return f"{x:g}"


for r in wg.itertuples():
    k = f"wg.{int(round(100 * r.persistence))}.{sz(r.size_points)}.{r.model}.{int(round(100 * r.share0))}"
    N[k + '.pct'] = pct(r.pct_wait4); N[k + '.pctn'] = f(abs(r.pct_wait4), 0); N[k + '.pct8'] = pct(r.pct_wait8)
    N[k + '.extra'] = f(r.extra_wait4, 1) if abs(r.extra_wait4) >= 10 else f(r.extra_wait4)
    N[k + '.loss'] = f(r.loss_rule, 0) if r.loss_rule >= 10 else f(r.loss_rule, 1)
    N[k + '.pctalt'] = pct(r.pct_wait4_alt)
    N[k + '.share8.rule'] = f(r.share_after_2_years_rule); N[k + '.share8.wait'] = f(r.share_after_2_years_wait)
    N[k + '.pi4.rule'] = f(r.inflation_after_year_rule, 1); N[k + '.pi4.wait'] = f(r.inflation_after_year_wait, 1)


def rng(v):
    lo_, hi_ = pct(v.min()), pct(v.max())
    return lo_ if lo_ == hi_ else f"{lo_} to {hi_}"


WG = wg.set_index(['persistence', 'model', 'share0'])
COLS = (('switching', 0.92), ('switching', 0.5), ('switching', 0.2), ('textbook', 0.92))
RHO = ((0.0, 'Cost-push, gone next quarter'), (0.5, 'Cost-push, persistence 0.5'), (0.85, 'Cost-push, persistence 0.85'))
rows = []
for rho, label in RHO:
    cells, cellsf = [], []
    for model, sh in COLS:
        v = WG.loc[(rho, model, sh), 'pct_wait4']
        cells.append(rng(v))
        N[f"wg.{int(round(100 * rho))}.{model}.{int(round(100 * sh))}.min"] = pct(v.min())
        N[f"wg.{int(round(100 * rho))}.{model}.{int(round(100 * sh))}.max"] = pct(v.max())
        N[f"wg.{int(round(100 * rho))}.{model}.{int(round(100 * sh))}.maxn"] = f(v.abs().max(), 0)
        N[f"wg.{int(round(100 * rho))}.{model}.{int(round(100 * sh))}.minn"] = f(v.abs().min(), 0)
        if model == 'switching':
            vf = WG.loc[(rho, 'frozen', sh), 'pct_wait4']
            cellsf.append(rng(vf))
            N[f"wg.{int(round(100 * rho))}.frozen.{int(round(100 * sh))}.min"] = pct(vf.min())
            N[f"wg.{int(round(100 * rho))}.frozen.{int(round(100 * sh))}.max"] = pct(vf.max())
    rows.append(f"{label} & " + ' & '.join(cells) + " \\\\\n")
    rows.append("\\quad share frozen & " + ' & '.join(cellsf) + " & \\\\\n")
# every size: waiting costs more, in percent, the lower the share, and the low-credibility bank loses more than the textbook one
for (rho, size), g in wg[wg.model == 'switching'].groupby(['persistence', 'size_points']):
    v = g.sort_values('share0', ascending=False).pct_wait4.values
    assert v[0] < v[1] < v[2], (rho, size, v)
wd = pd.read_csv(R4 / 'cred_wait_demand.csv')
assert wd.converged.all()
WD = wd.set_index(['persistence', 'model', 'share0'])
rows.append("\\addlinespace\n")
for rho, label in ((0.5, 'Demand, persistence 0.5'), (0.9, 'Demand, persistence 0.9')):
    cells = []
    for model, sh in COLS:
        v = WD.loc[(rho, model, sh), 'pct_wait4']
        cells.append(rng(v))
        N[f"wd.{int(round(100 * rho))}.{model}.{int(round(100 * sh))}.min"] = pct(v.min())
        N[f"wd.{int(round(100 * rho))}.{model}.{int(round(100 * sh))}.max"] = pct(v.max())
        N[f"wd.{int(round(100 * rho))}.{model}.{int(round(100 * sh))}.maxn"] = f(v.max(), 0)
    rows.append(f"{label} & " + ' & '.join(cells) + " \\\\\n")
(HERE / 'tab_wait_grid.tex').write_text(''.join(rows) + "\\bottomrule\n")
for (rho, size), g in wd[wd.model == 'switching'].groupby(['persistence', 'size_points']):
    v = g.sort_values('share0', ascending=False).pct_wait4.values
    assert v[0] < v[1] < v[2], (rho, size, v)
for rho in (0.0, 0.5, 0.85):            # against the textbook bank, as the text says
    tb = WG.loc[(rho, 'textbook', 0.92), 'pct_wait4'].max()
    assert WG.loc[(rho, 'switching', 0.2), 'pct_wait4'].min() > tb
    if rho > 0:
        assert WG.loc[(rho, 'switching', 0.92), 'pct_wait4'].max() < tb
    else:
        assert abs(WG.loc[(rho, 'switching', 0.92), 'pct_wait4'].max() - tb) < 1
assert SIZES == [0.5, 1.0, 2.0, 4.0] and sorted(wd.size_points.unique()) == [2.0, 4.0, 8.0]   # typed in two table heads and notes
N['wg.sizes.min'] = sz(min(SIZES)); N['wg.sizes.max'] = sz(max(SIZES))
N['wd.sizes.min'] = sz(wd.size_points.min()); N['wd.sizes.max'] = sz(wd.size_points.max())
N['wd.loss.small'] = f(WD.loc[(0.5, 'switching', 0.92), 'loss_rule'].min(), 1)

# what waiting adds to the loss, in units of loss: a credible bank and the largest shock against a bank
# with low credibility and smaller shocks
WX = wg[wg.model == 'switching'].set_index(['persistence', 'share0', 'size_points']).extra_wait4
big = max(SIZES)
WORD = {0.5: 'half', 0.25: 'a quarter of', 0.125: 'an eighth of'}
rows = []
for rho, label in ((0.0, 'Gone next quarter'), (0.5, 'Persistence 0.5'), (0.85, 'Persistence 0.85')):
    cred = WX.loc[(rho, 0.92, big)]
    low = [WX.loc[(rho, 0.2, x)] for x in SIZES]
    rows.append(f"{label} & {f(cred)} & " + ' & '.join(f(x) for x in low) + " \\\\\n")
    beat = min(x for x in SIZES if WX.loc[(rho, 0.2, x)] > cred)
    k = f"wg.beat.{int(round(100 * rho))}"
    N[k + '.size'] = sz(beat); N[k + '.frac'] = WORD[beat / big]
    N[k + '.cred'] = f(cred); N[k + '.low'] = f(WX.loc[(rho, 0.2, beat)])
    assert beat < big
(HERE / 'tab_wait_extra.tex').write_text(''.join(rows) + "\\bottomrule\n")
assert WX.loc[(0.85, 0.92, big)] < 0 < WX.loc[(0.85, 0.2, min(SIZES))]     # 'a gain' in the text
N['wg.big'] = sz(big)

# when the option to wait comes back after an inflation
wa = pd.read_csv(R4 / 'cred_wait_after_inflation.csv')
assert wa.converged.all()
WA = wa.set_index(['shock', 'quarters_since_start'])
rows = []
for q in sorted(wa.quarters_since_start.unique()):
    r0 = WA.loc[('transitory', q)]
    cells = [f"{q / 4:g}", f"{r0.inflation_at_arrival:.1f}", f"{r0.share_at_arrival:.2f}"]
    for tag in ('transitory', 'half', 'persistent'):
        r = WA.loc[(tag, q)]
        cells += [f(r.cost_of_shock, 0), pct(r.pct_of_shock_cost)]
        k = f"wa.{tag}.{int(q)}"
        N[k + '.cost'] = f(r.cost_of_shock, 0); N[k + '.pct'] = pct(r.pct_of_shock_cost); N[k + '.pctn'] = f(abs(r.pct_of_shock_cost), 0)
        N[k + '.extra'] = f(r.extra_wait4, 0) if abs(r.extra_wait4) >= 10 else f(r.extra_wait4, 1)
        N[k + '.peak.rule'] = f(r.peak_rule, 1); N[k + '.peak.wait'] = f(r.peak_wait, 1)
        N[k + '.times'] = f(r.pct_of_shock_cost / 100, 1)
    N[f"wa.{int(q)}.share"] = f(r0.share_at_arrival); N[f"wa.{int(q)}.infl"] = f(r0.inflation_at_arrival, 1)
    N[f"wa.{int(q)}.years"] = f"{q / 4:g}"
    rows.append(' & '.join(cells) + " \\\\\n")
(HERE / 'tab_wait_after.tex').write_text(''.join(rows) + "\\bottomrule\n")
_w = wa[wa.shock == 'half'].sort_values('quarters_since_start')
N['wa.first.under25'] = f"{_w[_w.pct_of_shock_cost < 25].quarters_since_start.min() / 4:g}"
N['wa.first.under10'] = f"{_w[_w.pct_of_shock_cost < 10].quarters_since_start.min() / 4:g}"
N['wa.ratio.cost'] = f(WA.loc[('half', 12), 'cost_of_shock'] / WA.loc[('half', 80), 'cost_of_shock'], 0)

# ---------------------------------------------------------------- draft 14: the cost of return by share and by rate
cr = pd.read_csv(R4 / 'cred_cost_of_return.csv')
cs = pd.read_csv(R4 / 'cred_cost_by_share.csv')
assert cr.converged.all() and cs.converged.all()
ET = sorted(cr.eta.unique())
for r in cr.itertuples():
    k = f"cr.{int(round(100 * r.eta))}.{int(r.quarters_at_10)}"
    N[k + '.cost'] = f(r.output_cost); N[k + '.share'] = f(r.share_left); N[k + '.back'] = str(int(r.quarters_back))
for r in cs.itertuples():
    N[f"crs.{int(round(100 * r.eta))}.{int(round(100 * r.share_left))}.cost"] = f(r.output_cost)
CR, CS = cr.set_index(['quarters_at_10', 'eta']).output_cost, cs.set_index(['share_left', 'eta']).output_cost
CRS = cr.set_index(['quarters_at_10', 'eta']).share_left
rows = []
for Tq in (4, 12, 20, 40):
    rows.append(f"{Tq // 4} year{'s' if Tq > 4 else ''} at 10 percent & " + ' & '.join(f"{CR.loc[(Tq, e)]:.2f}" for e in ET) + " & "
                + ' & '.join(f"{CRS.loc[(Tq, e)]:.2f}" for e in ET) + " \\\\\n")
    N[f'cr.ratio.{Tq}'] = f(CR.loc[Tq].max() / CR.loc[Tq].min(), 0)
rows.append("\\addlinespace\n")
for sh in sorted(cs.share_left.unique(), reverse=True):
    rows.append(f"Share on target {sh:.2f} & " + ' & '.join(f"{CS.loc[(sh, e)]:.2f}" for e in ET) + " & & & \\\\\n")
    N[f'crs.ratio.{int(round(100 * sh))}'] = f(CS.loc[sh].max() / CS.loc[sh].min(), 1)
(HERE / 'tab_cost_share.tex').write_text(''.join(rows) + "\\bottomrule\n")
N['crs.ratio.max'] = f(math.ceil(10 * max(CS.loc[sh].max() / CS.loc[sh].min() for sh in cs.share_left.unique())) / 10, 1)   # rounded up: 'less than'
N['cr.ratio.max'] = f(max(CR.loc[Tq].max() / CR.loc[Tq].min() for Tq in (12, 20)), 0)
N['cr.ratio.min'] = f(min(CR.loc[Tq].max() / CR.loc[Tq].min() for Tq in (12, 20)), 0)

pr = pd.read_csv(R4 / 'cred_policy_by_rate.csv')
assert pr.converged.all()
PR = pr.set_index(['experiment', 'case', 'eta']).value
pv = pd.read_csv(R4 / 'cred_policy_by_window_cost.csv')
assert pv.converged.all()
PV = pv.set_index(['experiment', 'case', 'variant']).value
VAR = (('window 1', 'w1'), ('window 6', 'w6'), ('cost quarter', 'cq'), ('cost four times', 'c4'))
VAR_INV = tuple((k_, v_) for v_, k_ in VAR)
ROWS = (('wait transitory', 'share 0.92', 'Wait a year, shock gone next quarter, share 0.92', 'w.t.92', 'p'),
        ('wait transitory', 'share 0.20', 'Wait a year, shock gone next quarter, share 0.2', 'w.t.20', 'p'),
        ('wait persistent', 'share 0.92', 'Wait a year, persistent shock, share 0.92', 'w.p.92', 'p'),
        ('wait persistent', 'share 0.50', 'Wait a year, persistent shock, share 0.5', 'w.p.50', 'p'),
        ('wait persistent', 'share 0.20', 'Wait a year, persistent shock, share 0.2', 'w.p.20', 'p'),
        ('disinflation', 'baseline rule: output lost', 'Output lost, baseline rule', 'd.base.out', 2),
        ('disinflation', 'large for two years: output lost', 'Output lost, large response for two years', 'd.large.out', 2),
        ('disinflation', 'baseline rule: share five years on', 'Share five years on, baseline rule', 'd.base.share', 2),
        ('disinflation', 'large for two years: share five years on', 'Share five years on, large response', 'd.large.share', 2),
        ('disinflation', 'baseline rule: extra loss from the next shock', 'Loss from the next shock, baseline rule', 'd.base.extra', 0),
        ('disinflation', 'large for two years: extra loss from the next shock', 'Loss from the next shock, large response', 'd.large.extra', 0),
        ('undershoot', 'extra 2: loss', 'Loss with 2 extra points', 'u.2.loss', 0),
        ('undershoot', 'extra 4: loss', 'Loss with 4 extra points', 'u.4.loss', 0),
        ('undershoot', 'extra 6: loss', 'Loss with 6 extra points', 'u.6.loss', 0),
        ('undershoot', 'extra 8: loss', 'Loss with 8 extra points', 'u.8.loss', 0),
        ('undershoot', 'extra 4: quarters below 1.5', 'Quarters below 1.5 percent, 4 extra points', 'u.4.below', 'i'),
        ('undershoot', 'extra 6: quarters below 1.5', 'Quarters below 1.5 percent, 6 extra points', 'u.6.below', 'i'),
        ('undershoot', 'extra 8: quarters below 1.5', 'Quarters below 1.5 percent, 8 extra points', 'u.8.below', 'i'),
        ('undershoot', 'extra 8: share five years on', 'Share five years on, 8 extra points', 'u.8.share', 2))
rows, last = [], None
for exp, case, label, key, fmt in ROWS:
    if last is not None and exp.split()[0] != last:
        rows.append("\\addlinespace\n")
    last = exp.split()[0]
    cells = []
    for e in ET:
        v = PR.loc[(exp, case, e)]
        t = pct(v) if fmt == 'p' else (str(int(v)) if fmt == 'i' else f(v, fmt))
        N[f"pr.{int(round(100 * e))}.{key}"] = t
        cells.append(t)
    for vname, vkey in VAR:
        v = PV.loc[(exp, case, vname)]
        t = pct(v) if fmt == 'p' else (str(int(v)) if fmt == 'i' else f(v, fmt))
        N[f"pv.{vkey}.{key}"] = t
        cells.append(t)
    rows.append(f"{label} & " + ' & '.join(cells) + " \\\\\n")
(HERE / 'tab_policy_rate.tex').write_text(''.join(rows) + "\\bottomrule\n")
for e in ET:                                    # the orderings the text relies on, at every rate
    assert PR.loc[('wait persistent', 'share 0.92', e)] < PR.loc[('wait persistent', 'share 0.50', e)] < PR.loc[('wait persistent', 'share 0.20', e)]
    assert PR.loc[('wait transitory', 'share 0.92', e)] < PR.loc[('wait transitory', 'share 0.20', e)]
    assert PR.loc[('disinflation', 'large for two years: extra loss from the next shock', e)] < PR.loc[('disinflation', 'baseline rule: extra loss from the next shock', e)]
    _ul = {v: PR.loc[('undershoot', f'extra {v}: loss', e)] for v in (0, 2, 4, 6, 8, 10)}
    _best = min(_ul, key=_ul.get)
    N[f"pr.{int(round(100 * e))}.u.best"] = str(_best)
    assert 0 < _best < 8 and _ul[8] > _ul[_best] and _ul[10] > _ul[8]        # some extra tightening pays, 8 points never
    assert PR.loc[('undershoot', 'extra 8: share five years on', e)] < 0.1
for vname, vkey in VAR:                         # and with the window and the attention cost changed
    assert PV.loc[('wait persistent', 'share 0.92', vname)] < PV.loc[('wait persistent', 'share 0.50', vname)] < PV.loc[('wait persistent', 'share 0.20', vname)]
    assert PV.loc[('wait transitory', 'share 0.92', vname)] < PV.loc[('wait transitory', 'share 0.20', vname)]
    assert PV.loc[('disinflation', 'large for two years: extra loss from the next shock', vname)] < PV.loc[('disinflation', 'baseline rule: extra loss from the next shock', vname)]
    assert PV.loc[('disinflation', 'large for two years: share five years on', vname)] > PV.loc[('disinflation', 'baseline rule: share five years on', vname)]
    _ul = {v: PV.loc[('undershoot', f'extra {v}: loss', vname)] for v in (0, 2, 4, 6, 8, 10)}
    _best = min(_ul, key=_ul.get)
    N[f"pv.{vkey}.u.best"] = str(_best)
    assert 0 < _best < 8 and _ul[8] > _ul[_best] and _ul[10] > _ul[8]
N['pv.u.best.min'] = str(min(int(N[f"pv.{k_}.u.best"]) for _, k_ in VAR))
N['pv.u.best.max'] = str(max(int(N[f"pv.{k_}.u.best"]) for _, k_ in VAR))

# the date of the next shock
nsd = pd.read_csv(R4 / 'cred_next_shock_date.csv')
assert nsd.converged.all()
NS = nsd.set_index(['policy', 'years'])
rows = []
for yrs in sorted(nsd.years.unique()):
    b_, l_ = NS.loc[('baseline rule', yrs)], NS.loc[('large for two years', yrs)]
    rows.append(f"{int(yrs)} & {b_.share_at_arrival:.2f} & {f(b_.extra_loss, 0)} & {b_.peak:.1f} & "
                f"{l_.share_at_arrival:.2f} & {f(l_.extra_loss, 0)} & {l_.peak:.1f} \\\\\n")
    for tag, r_ in (('base', b_), ('large', l_)):
        N[f"ns.{tag}.{int(yrs)}.share"] = f(r_.share_at_arrival); N[f"ns.{tag}.{int(yrs)}.extra"] = f(r_.extra_loss, 0)
    N[f"ns.gain.{int(yrs)}"] = f(b_.extra_loss - l_.extra_loss, 0)
    assert l_.extra_loss < b_.extra_loss
(HERE / 'tab_next_shock.tex').write_text(''.join(rows) + "\\bottomrule\n")
_g = (nsd[nsd.policy == 'baseline rule'].set_index('years').extra_loss - nsd[nsd.policy == 'large for two years'].set_index('years').extra_loss)
N['ns.gain.best.years'] = str(int(_g.idxmax()))
assert _g.loc[15] < 0.05 * _g.max()             # 'gone after fifteen years'

# output expectations switch too
osw = pd.read_csv(R4 / 'output_switching.csv').set_index('variant')
assert osw.converged.all() and osw.check_gap.max() < 1e-9
OSV = (('inflation only', 'pi'), ('inflation and output', 'both'))
OSR = (('Cost-push: peak', 'cost_peak', 1), ('Cost-push: lowest share', 'cost_lowest_share', 2),
       ('Cost-push: largest fall in output', 'cost_output_low', 1),
       ('Rise in demand: peak', 'up_peak', 1), ('Rise in demand: lowest share', 'up_lowest_share', 2),
       ('Rise in demand: highest output gap', 'up_output_high', 1),
       ('Fall in demand: trough', 'down_trough', 1),
       ('Smallest rise in demand that halves the share, points', 'demand_size_half', 'i'),
       ('Return from 10 percent after 1 year: output lost', 'return_4_cost', 2),
       ('Return after 5 years: output lost', 'return_20_cost', 2), ('Return after 5 years: quarters', 'return_20_quarters', 'i'),
       ('Return after 10 years: output lost', 'return_40_cost', 2),
       ('Wait a year, shock gone next quarter, share 0.92', 'wait_transitory_92', 'p'),
       ('Wait a year, shock gone next quarter, share 0.2', 'wait_transitory_20', 'p'),
       ('Wait a year, persistent shock, share 0.92', 'wait_persistent_92', 'p'),
       ('Wait a year, persistent shock, share 0.5', 'wait_persistent_50', 'p'),
       ('Wait a year, persistent shock, share 0.2', 'wait_persistent_20', 'p'))
rows = []
for label, col, fmt in OSR:
    cells = []
    for vname, vkey in OSV:
        v = osw.loc[vname, col]
        v = -v if col == 'cost_output_low' else v
        t = pct(v) if fmt == 'p' else (str(int(v)) if fmt == 'i' else f(v, fmt))
        N[f"os.{vkey}.{col.replace('_', '.')}"] = t
        cells.append(t)
    rows.append(f"{label} & " + ' & '.join(cells) + " \\\\\n")
(HERE / 'tab_output_switching.tex').write_text(''.join(rows) + "\\bottomrule\n")
for vname, _ in OSV:
    assert osw.loc[vname, 'wait_persistent_92'] < osw.loc[vname, 'wait_persistent_50'] < osw.loc[vname, 'wait_persistent_20']
    assert osw.loc[vname, 'return_4_cost'] < osw.loc[vname, 'return_20_cost'] < osw.loc[vname, 'return_40_cost']
assert osw.loc['inflation and output', 'up_lowest_share'] > 0.85         # the demand shock no longer costs credibility

# the shape of the cost of time away
N['cost.ratio.5.1'] = f(-hi.loc[20, 'baseline_cum_output'] / -hi.loc[4, 'baseline_cum_output'], 0)
N['sac.5'] = f(-hi.loc[20, 'baseline_cum_output'] / 8.0)
# the text sets these beside Ball's (1994) estimates, the lowest of which it quotes is 1.4
assert -hi.loc[20, 'baseline_cum_output'] / 8.0 < 0.5 and float(N['costgone']) < 1.4
assert 15 < -hi.loc[20, 'baseline_cum_output'] / -hi.loc[4, 'baseline_cum_output'] < 25      # 'about twenty times'
N['epi.medianflip'] = f(0.5 / (1 - _lam))       # the median agent is on the target while (1 - lambda) theta > 1/2
for vname, vkey in OSV:
    N[f"os.{vkey}.demand.half"] = str(int(osw.loc[vname, 'demand_size_half']))
    N[f"os.{vkey}.demand.half.peak"] = f(osw.loc[vname, 'demand_size_half_peak'], 1)
assert osw.loc['inflation and output', 'demand_size_half'] > osw.loc['inflation only', 'demand_size_half']
assert 1.75 < osw.loc['inflation and output', 'demand_size_half'] / osw.loc['inflation only', 'demand_size_half'] < 2.5   # 'about twice'
for vname, vkey in OSV:
    for sh in (92, 50, 20):
        N[f"os.{vkey}.wait.persistent.{sh}.n"] = f(abs(osw.loc[vname, f'wait_persistent_{sh}']), 0)
assert osw.loc['inflation and output', 'wait_persistent_92'] > 0
for vkey in ('w6', 'cq'):                       # 'nobody on the target five years into the disinflation'
    assert PV.loc[('disinflation', 'baseline rule: share five years on', dict(VAR_INV)[vkey])] < 0.01
assert N['pv.u.best.min'] == N['pv.u.best.max']
assert NS.loc[('baseline rule', 2)].share_at_arrival < 0.05 and NS.loc[('large for two years', 2)].share_at_arrival < 0.05
assert NS.loc[('baseline rule', 8)].extra_loss < 1.5 * NS.loc[('large for two years', 8)].extra_loss
assert float(N['cal.longrun']) < float(N['band'])
assert abs(osw.loc['inflation and output', 'cost_lowest_share'] - osw.loc['inflation only', 'cost_lowest_share']) < 0.01
assert osw.loc['inflation and output', 'return_20_cost'] > osw.loc['inflation only', 'return_20_cost']

# ---------------------------------------------------------------- draft 14: 2021 to 2023 quarter by quarter
for k, v in epi.items():
    if k.startswith('q_within') or k == 'q_quarters':
        N['epi.' + k.replace('_', '.')] = str(int(round(v)))
    if k.startswith('q_err') or k.startswith('q_worst'):
        N['epi.' + k.replace('_', '.')] = f(abs(v), 1)
    if k.startswith('q_peak'):
        N['epi.' + k.replace('_', '.')] = f(v, 1)
qt = pd.read_csv(RE / 'evidence_quarters.csv')
rows = []
for r in qt.itertuples():
    y, q_ = r.quarter[:4], r.quarter[5]
    imp_ = '' if pd.isna(r.implied_share) else f"{r.implied_share:.2f}"
    rows.append(f"{y}:{q_} & {r.inflation_last_quarter:.1f} & {r.share:.2f} & {r.survey_median:.1f} & {r.model:.1f} & "
                f"{r.model_average:.1f} & {r.professionals:.1f} & {imp_} \\\\\n")
(HERE / 'tab_quarters.tex').write_text(''.join(rows) + "\\bottomrule\n")
assert qt.set_index('quarter').inflation_last_quarter['2022Q3'] > 10      # 'a quarter with inflation above 10 percent'
assert float(epi['q_err_onset_br_med']) > 0 > float(epi['q_err_2022Q3_br_med'])     # too low at the onset, too high at the peak
assert 0.75 < float(epi['q_err_onset_br_med']) < 1.25 and float(epi['q_within_half_br_med']) > float(epi['q_quarters']) / 2   # 'a point', 'most quarters'
assert float(epi['q_implied_2021Q2']) < float(epi['share_2021Q2']) and float(epi['q_implied_2022Q3']) > qt.set_index('quarter').share['2022Q3']

import re
used = set(re.findall(r'\\N\{([^}]*)\}', (HERE / 'paper.tex').read_text(encoding='utf-8')))
missing = sorted(used - set(N))
assert not missing, f"keys used in paper.tex and not defined: {missing}"
with open(HERE / 'numbers.tex', 'w') as fh:
    fh.write("% generated by make_numbers.py; do not edit\n% holds the keys that paper.tex uses; every key computed is in numbers_all.csv\n")
    for k in sorted(used):
        fh.write(f"\\expandafter\\def\\csname num@{k}\\endcsname{{{N[k]}}}\n")
pd.DataFrame(sorted(N.items()), columns=['key', 'value']).assign(used=lambda d_: d_.key.isin(used)).to_csv(
    HERE / 'numbers_all.csv', index=False)
print(f"{len(used)} numbers written to numbers.tex ({len(N)} computed, in numbers_all.csv)")
