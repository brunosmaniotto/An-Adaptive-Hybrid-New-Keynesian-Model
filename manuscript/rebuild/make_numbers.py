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
_pf = pdis[pdis.shares == 'free'].set_index('policy')
_b = _pf.loc['baseline rule (1.5)']
for _pol, _r in _pf.iterrows():
    if PSLUG[_pol] == 'base':
        continue
    # each of the other responses has less of the inflation part and more of the output part
    assert _r.infl_part < _b.infl_part and _r.out_part > _b.out_part, _pol
    N[f"twd.{PSLUG[_pol]}"] = f((_b.infl_part - _r.infl_part) / (_r.out_part - _b.out_part))
    assert abs(_r.infl_part + 0.25 * _r.out_part - _r.loss) < 0.51 and abs(_r.infl_part + 4 * _r.out_part - _r.loss_alt) < 0.51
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
# is the path back the only one? A Newton search on the stacked system, from many starting paths
op = pd.read_csv(R4 / 'other_paths.csv')
assert op.solver_gap.dropna().max() < 1e-6                    # every path found is a path of the paper's solver
N['op.horizon'] = str(int(op.horizon.iloc[0])); N['op.starts'] = str(int(op.starts.min()))
WORD = ['no', 'one', 'two', 'three', 'four', 'five', 'six']
N['op.cases'] = WORD[op.case.nunique()]
N['op.cases.clean'] = WORD[op.case.nunique() - 1]
N['op.mults.max'] = f"{op.multiple.max():g}"
# the six cases are named in the text
assert set(op.case) == {'baseline', 'coefficient 0.5', 'coefficient 0.9', 'one in twenty', 'one in five', 'no rational agents'}
assert sorted(set(zip(op.phi_pi, op.eta, op.rational_share))) == [(0.0, 0.05, 0.35), (0.0, 0.1, 0.0), (0.0, 0.1, 0.35), (0.0, 0.2, 0.35), (0.5, 0.1, 0.35), (0.9, 0.1, 0.35)]
_edge = {}
for _c, _g in op.groupby('case'):
    _phi, _eta, _lam = _g.phi_pi.iloc[0], _g.eta.iloc[0], _g.rational_share.iloc[0]
    if _lam == 0.0:
        _e = sm_[(sm_.phi_pi == _phi) & (sm_.rational_share == 0.0)].ratio_to_second.iloc[0]
    else:
        _e = sthr[((sthr.phi_pi - _phi).abs() < 1e-9) & ((sthr.eta - _eta).abs() < 1e-9)].ratio_to_second.iloc[0]
    _edge[_c] = _e
    for _m, _h in _g.groupby('multiple'):
        _p = _h[_h.path > 0]
        _direct = _p[_p.direct == True]                       # noqa: E712
        if _m < 1.0:        # inside the second steady state: one path, the one the algorithm returns
            assert len(_p) == 1 and bool(_p.is_algorithm_path.iloc[0]) and bool(_p.direct.iloc[0]), (_c, _m)
        elif _m <= _e:      # between the second steady state and the edge: two direct paths, the algorithm returns the fast one
            assert len(_direct) == 2 and bool(_h.algorithm_finds_path.iloc[0]), (_c, _m)
            _d = _direct.sort_values('quarters_back')
            assert bool(_d.is_algorithm_path.iloc[0]) and not bool(_d.is_algorithm_path.iloc[1]), (_c, _m)
        else:               # beyond the edge: no direct path, and the algorithm finds none
            assert len(_direct) == 0 and not bool(_h.algorithm_finds_path.iloc[0]), (_c, _m)
            if _c != 'one in twenty':
                assert len(_p) == 0, (_c, _m)
            else:
                assert len(_p) >= 1, (_c, _m)
    assert (_g.multiple < 1.0).sum() >= 2 and ((_g.multiple >= 1.0) & (_g.multiple <= _e)).any() and (_g.multiple > _e).any()
_ob = op[(op.case == 'baseline') & (op.path > 0)]
for _m in (1.0, 1.05, 1.1):
    _d = _ob[(_ob.multiple - _m).abs() < 1e-9].sort_values('quarters_back')
    _k = f"op.base.{int(round(100 * _m))}"
    N[_k + '.fast'] = str(int(_d.quarters_back.iloc[0])); N[_k + '.slow'] = str(int(_d.quarters_back.iloc[1]))
    N[_k + '.slowshare'] = f(_d.lowest_share.iloc[1])
assert int(N['op.base.100.fast']) == 1                        # 'quarter', singular, in the text
N['op.base.window.last'] = f(_ob[_ob.paths == 2].multiple.max())
assert abs(_ob[_ob.paths == 2].multiple.max() - 1.1) < 1e-9   # the multiple quoted for the two paths coming together
_sw = op[(op.path > 0) & (op.direct == False)]                # noqa: E712
assert set(_sw.case) == {'one in twenty'}
_bey = _sw[_sw.multiple > _edge['one in twenty']]
N['op.e5.n.min'] = WORD[int(_bey.groupby('multiple').path.count().min())]
N['op.e5.n.max'] = WORD[int(_bey.groupby('multiple').path.count().max())]
N['op.e5.low.min'] = f(-_bey.lowest_gap.max(), 1); N['op.e5.low.max'] = f(-_bey.lowest_gap.min(), 1)
N['op.e5.back.min'] = str(int(_bey.quarters_back.min())); N['op.e5.back.max'] = str(int(_bey.quarters_back.max()))
assert _bey.multiple.max() == op.multiple.max() and -_bey.lowest_gap.max() > 0.9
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
    N[k + '.pct8n'] = f(abs(r.pct_wait8), 0)
    N[k + '.extra'] = f(r.extra_wait4, 1) if abs(r.extra_wait4) >= 10 else f(r.extra_wait4)
    N[k + '.loss'] = f(r.loss_rule, 0) if r.loss_rule >= 10 else f(r.loss_rule, 1)
    N[k + '.pctalt'] = pct(r.pct_wait4_alt)
    N[k + '.share8.rule'] = f(r.share_after_2_years_rule); N[k + '.share8.wait'] = f(r.share_after_2_years_wait)
    N[k + '.pi4.rule'] = f(r.inflation_after_year_rule, 1); N[k + '.pi4.wait'] = f(r.inflation_after_year_wait, 1)


RHO_OF = {'transitory': 0.0, 'half': 0.5, 'persistent': 0.85}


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
# how much the percentage moves with the size of the shock at a given share: little with credibility intact
for _sh in (0.92, 0.2):
    _spread = max(WG.loc[(_rho, 'switching', _sh), 'pct_wait4'].max() - WG.loc[(_rho, 'switching', _sh), 'pct_wait4'].min()
                  for _rho in (0.0, 0.5, 0.85))
    N[f"wg.sizerange.{int(round(100 * _sh))}"] = f(_spread, 0)
    assert (_spread < 5) if _sh == 0.92 else (_spread > 10)
# the second year of waiting on the persistent shock costs the anchored economy more when agents can leave the target
_f8 = WG.loc[(0.85, 'frozen', 0.92), 'pct_wait8']
assert _f8.max() - _f8.min() < 1e-6 and _f8.max() < WG.loc[(0.85, 'switching', 0.92), 'pct_wait8'].min() - 5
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
assert wa.restart_gap.max() < 1e-8                 # the wait is decided at the shock: restart reproduces the single run
for _tag in ('transitory', 'half', 'persistent'):  # waiting costs more early in the return than at rest
    assert WA.loc[(_tag, 12), 'pct_of_shock_cost'] > 5 * max(WA.loc[(_tag, 80), 'pct_of_shock_cost'], 1.0)
    assert WA.loc[(_tag, 12), 'pct_of_shock_cost'] > WA.loc[(_tag, 16), 'pct_of_shock_cost'] > WA.loc[(_tag, 28), 'pct_of_shock_cost']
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
        N[k + '.pctfn'] = f(abs(r.pct_of_shock_cost_frozen), 0); N[k + '.costf'] = f(r.cost_of_shock_frozen, 0)
    N[f"wa.{int(q)}.share"] = f(r0.share_at_arrival); N[f"wa.{int(q)}.infl"] = f(r0.inflation_at_arrival, 1)
    N[f"wa.{int(q)}.years"] = f"{q / 4:g}"
    rows.append(' & '.join(cells) + " \\\\\n")
(HERE / 'tab_wait_after.tex').write_text(''.join(rows) + "\\bottomrule\n")
# with the share held from the quarter of the shock, waiting costs about the same share of the shock's cost
assert (wa.pct_of_shock_cost - wa.pct_of_shock_cost_frozen).abs().max() < 12
for _tag in ('transitory', 'half', 'persistent'):
    assert WA.loc[(_tag, 12), 'pct_of_shock_cost_frozen'] > 5 * max(WA.loc[(_tag, 80), 'pct_of_shock_cost_frozen'], 1.0)
N['wa.frozen.gap.max'] = f((wa.pct_of_shock_cost - wa.pct_of_shock_cost_frozen).abs().max(), 0)
_w = wa[wa.shock == 'half'].sort_values('quarters_since_start')
N['wa.first.under25'] = f"{_w[_w.pct_of_shock_cost < 25].quarters_since_start.min() / 4:g}"
N['wa.first.under10'] = f"{_w[_w.pct_of_shock_cost < 10].quarters_since_start.min() / 4:g}"
N['wa.ratio.cost'] = f(WA.loc[('half', 12), 'cost_of_shock'] / WA.loc[('half', 80), 'cost_of_shock'], 0)

# ---------------------------------------------------------------- draft 17: the weight on output at which waiting pays
# The loss is an inflation part plus the weight times an output part, so the change from waiting is linear
# in the weight. turn_wait4: the weight above which a year of waiting lowers the loss. inf: at no weight.
def tw(x):
    if math.isinf(x):
        return 'none'
    return f(x, 0) if x >= 10 else f(x)


def twrng(v):
    fin = v[~v.map(math.isinf)]
    if len(fin) == 0:
        return 'none'
    if len(fin) < len(v):
        return f"{tw(fin.min())} or more"
    lo_, hi_ = tw(fin.min()), tw(fin.max())
    if fin.max() >= 10:                       # one format for both ends of a range
        lo_, hi_ = f(fin.min(), 1), f(fin.max(), 1)
    return lo_ if lo_ == hi_ else f"{lo_} to {hi_}"


assert (wg.turn_wait4 > 0).all() and (wa.turn_wait4 > 0).all()      # waiting never lowers both parts of the loss
for r in wg[wg.model != 'frozen'].itertuples():
    k = f"tw.{int(round(100 * r.persistence))}.{sz(r.size_points)}.{r.model}.{int(round(100 * r.share0))}"
    N[k + '.w4'] = tw(r.turn_wait4); N[k + '.w8'] = tw(r.turn_wait8)
rows = ["\\multicolumn{4}{l}{\\emph{By the share on the target when the shock arrives}} \\\\\n"]
for (model, sh), label in zip(COLS, ('Share 0.92', 'Share 0.5', 'Share 0.2', 'Textbook model')):
    cells = []
    for rho, _ in RHO:
        v = WG.loc[(rho, model, sh), 'turn_wait4']
        cells.append(twrng(v))
        fin = v[~v.map(math.isinf)]
        N[f"tw.{int(round(100 * rho))}.{model}.{int(round(100 * sh))}.min"] = tw(fin.min())
        N[f"tw.{int(round(100 * rho))}.{model}.{int(round(100 * sh))}.max"] = tw(v.max())
    rows.append(f"{label} & " + ' & '.join(cells) + " \\\\\n")
rows.append("\\addlinespace\n\\multicolumn{4}{l}{\\emph{By years into the return from 10 percent inflation}} \\\\\n")
for q in sorted(wa.quarters_since_start.unique()):
    cells = []
    for tag in ('transitory', 'half', 'persistent'):
        x = WA.loc[(tag, q), 'turn_wait4']
        cells.append(tw(x)); N[f"twa.{tag}.{int(q)}"] = tw(x)
    yrs = q / 4
    rows.append(f"{yrs:g} year{'s' if yrs != 1 else ''}, share {WA.loc[('transitory', q), 'share_at_arrival']:.2f} & "
                + ' & '.join(cells) + " \\\\\n")
(HERE / 'tab_turning.tex').write_text(''.join(rows) + "\\bottomrule\n")
# the weight rises as credibility falls, for every shock, size and length of wait
for (rho, size), g in wg[wg.model == 'switching'].groupby(['persistence', 'size_points']):
    v = g.sort_values('share0', ascending=False)
    assert v.turn_wait4.values[0] < v.turn_wait4.values[1] < v.turn_wait4.values[2], (rho, size)
    assert v.turn_wait8.values[0] < v.turn_wait8.values[1] <= v.turn_wait8.values[2], (rho, size)
# 'at no weight' for two years of waiting with low credibility, and the one-shock table is the grid at two points
assert math.isinf(WG.loc[(0.85, 'switching', 0.2)].set_index('size_points').turn_wait8.loc[2.0])
for _shock, _rho in (('transitory', 0.0), ('persistent', 0.85)):
    for _e, (_m, _sh) in zip(('high', 'medium', 'low', 'textbook'), COLS):
        _x = WG.loc[(_rho, _m, _sh)].set_index('size_points').pct_wait4.loc[2.0]
        assert abs(_x - W.loc[(_shock, _e), 'wait4_loss_change_pct']) < 0.06, (_shock, _e)
# with a fifth on the target: the persistent shock, and the two others
N['tw.less.20.min'] = f(min(WG.loc[(0.0, 'switching', 0.2), 'turn_wait4'].min(), WG.loc[(0.5, 'switching', 0.2), 'turn_wait4'].min()), 1)
# the introduction: at rest, waiting pays on every shock above the weight quoted for the shock that is gone next quarter
assert WG.loc[(0.0, 'switching', 0.92), 'turn_wait4'].max() >= max(WG.loc[(_r, 'switching', 0.92), 'turn_wait4'].max() for _r in (0.5, 0.85))
# the first three years after an inflation
_early = wa[wa.quarters_since_start <= 12]
assert sorted(_early.quarters_since_start.unique()) == [4, 8, 12]
N['twa.early.min'] = tw(_early.turn_wait4.min())
N['twa.early.ratio'] = f(_early.turn_wait4.min() / 0.25, 0)
assert _early[_early.shock == 'transitory'].turn_wait4.map(math.isinf).all()         # 'there is none'
assert _early.turn_wait4.min() > 3 > WG.loc[(0.85, 'switching', 0.2), 'turn_wait4'].max()
for _tag in ('transitory', 'half', 'persistent'):                                    # and it comes down as the share returns
    _v = wa[(wa.shock == _tag) & (wa.quarters_since_start >= 12)].sort_values('quarters_since_start').turn_wait4.values
    assert all(a_ >= b_ for a_, b_ in zip(_v, _v[1:])), _tag
    assert abs(_v[-1] - WG.loc[(RHO_OF[_tag], 'switching', 0.92)].set_index('size_points').turn_wait4.loc[2.0]) < 0.01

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
# weight on output below which the large response has the lower total loss, disinflation and shock together
stw = pd.read_csv(R4 / 'cred_sharp_turning_weight.csv').set_index('next_shock_year').sharp_wins_below
assert sorted(stw.index[1:]) == sorted(nsd.years.unique())
N['tws.none'] = f(stw.loc[0])
for _y in stw.index[1:]:
    N[f"tws.{int(_y)}"] = 'any' if math.isinf(stw.loc[_y]) else f(stw.loc[_y])
assert all(math.isinf(stw.loc[_y]) for _y in (3, 4, 5))            # 'at every weight'
assert stw.loc[0] == stw.min() and stw.loc[0] > 1                  # no further shock is the least favourable case
N['tws.early.min'] = f(stw.loc[[2, 3, 4, 5, 6]].min())
N['tws.late.max'] = f(stw.loc[[7, 8, 10, 15]].max())
assert stw.loc[[2, 3, 4, 5, 6]].min() > 3 and stw.loc[[7, 8, 10, 15]].max() < 2
rows = []
for yrs in sorted(nsd.years.unique()):
    b_, l_ = NS.loc[('baseline rule', yrs)], NS.loc[('large for two years', yrs)]
    rows.append(f"{int(yrs)} & {b_.share_at_arrival:.2f} & {f(b_.extra_loss, 0)} & {b_.peak:.1f} & "
                f"{l_.share_at_arrival:.2f} & {f(l_.extra_loss, 0)} & {l_.peak:.1f} & {N[f'tws.{int(yrs)}']} \\\\\n")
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
       ('Smallest rise in demand that halves the share, points', 'demand_size_half', 1),
       ('Highest output gap at that size', 'demand_size_half_output', 1),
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
    N[f"os.{vkey}.demand.half"] = f(osw.loc[vname, 'demand_size_half'], 1)
    N[f"os.{vkey}.demand.half.peak"] = f(osw.loc[vname, 'demand_size_half_peak'], 1)
    N[f"os.{vkey}.demand.half.output"] = f(osw.loc[vname, 'demand_size_half_output'], 1)
    # the threshold is found to a hundredth of a point, and nothing jumps across it
    assert osw.loc[vname, 'demand_size_half'] - osw.loc[vname, 'demand_size_below'] <= 0.01
    assert osw.loc[vname, 'demand_size_below_share'] >= 0.5 > osw.loc[vname, 'demand_size_half_share'] > 0.49
    assert abs(osw.loc[vname, 'demand_size_half_output'] - osw.loc[vname, 'demand_size_below_output']) < 0.02
    # 'inflation less than a point from the target' at the boom that halves the share
    assert osw.loc[vname, 'demand_size_half_peak'] < 3.0
# a given path of output gives the same inflation and share however output is forecast:
# the Phillips curve and the choice of rule alone return each version's own path
assert osw.block_gap_inflation.max() < 1e-6 and osw.block_gap_share.max() < 1e-8
_r = osw.loc['inflation and output', 'demand_size_half'] / osw.loc['inflation only', 'demand_size_half']
assert 2.0 < _r < 3.0                           # 'more than twice the rise in demand'
# 'a boom of about the same size': the booms that halve the share are within a quarter of each other,
# and the baseline shock of eight points is above the threshold in the paper's version only
_bo = osw.demand_size_half_output
assert 0.75 < _bo['inflation and output'] / _bo['inflation only'] < 1.0
assert osw.loc['inflation only', 'demand_size_half'] < 8.0 < osw.loc['inflation and output', 'demand_size_half']
N['os.demand.shock'] = 'eight'
N['os.up.output.ratio'] = f(osw.loc['inflation and output', 'up_output_high'] / osw.loc['inflation only', 'up_output_high'], 2)
assert 0.3 < osw.loc['inflation and output', 'up_output_high'] / osw.loc['inflation only', 'up_output_high'] < 0.36   # 'a third the size'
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
# draft 25: the same comparison with a constant share
assert f(epi.q_const_rest) == N['thetarest'] and f(epi.q_const_mean) == N['epi.share.mean.1992.2019']
# the rule beats the resting share and loses to the learner's earlier average
assert epi.q_rmse_const_mean < epi.q_rmse_br_med < epi.q_rmse_const_rest
assert epi.q_const_beat_connected == 1.0
assert epi.q_const_beat_low < epi.q_const_mean < epi.q_const_beat_high < epi.q_const_rest
assert epi.q_const_beat_low <= epi.q_const_best <= epi.q_const_beat_high
assert abs(epi.q_rmse_const_mean_avg - epi.q_rmse_avg_med) < 0.02        # 'level' with professionals
assert epi.train_rmse_const_rest < epi.train_rmse_const_mean < epi.train_rmse_rule   # 'no better before 2020 either'
assert 0.25 < 1 - epi.q_const_best < 0.40 and 0.25 < 1 - epi.q_const_mean < 0.40      # 'about a third'
N['epi.q.rmse.const.rest.avg'] = f(epi.q_rmse_const_rest_avg)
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

# ---------------------------------------------------------------- draft 20
# Section 5 without foresight of the switching (knowledge_policy.py). Every experiment is run with rational
# agents who foresee the path of the share ('switching', the paper) and with rational agents who plan as if
# the share stayed where it is ('others').
import numpy as np
kpw, kpd, kpe, kpp, kpn, kpn2, kpo, kpl = (pd.read_csv(R4 / f'kp_{n_}.csv') for n_ in (
    'wait', 'wait_demand', 'wait_after', 'disinflation', 'next_shock', 'sharp_turning_weight', 'overshoot',
    'by_rational_share'))


def _same(a, b, tol=1e-7):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return bool(np.all((np.isinf(a) & np.isinf(b)) | (np.abs(a - b) <= tol * (1 + np.abs(b)))))


# (1) the 'switching' runs of that script are the runs behind the tables of Section 5
_g = pd.read_csv(R4 / 'cred_wait_grid.csv'); _g = _g[_g.model == 'switching'].merge(kpw, on=['persistence', 'size_points', 'share0'])
assert len(_g) == len(kpw) == 36
for _c in ('loss_rule', 'pct_wait4', 'pct_wait8', 'turn_wait4', 'turn_wait8'):
    assert _same(_g[_c], _g[_c + '_switching']), _c
_g = pd.read_csv(R4 / 'cred_wait_demand.csv'); _g = _g[_g.model == 'switching'].merge(kpd, on=['persistence', 'size_points', 'share0'])
assert len(_g) == len(kpd) and _same(_g.pct_wait4, _g.pct_wait4_switching) and _same(_g.loss_rule, _g.loss_rule_switching)
_g = pd.read_csv(R4 / 'cred_wait_after_inflation.csv').merge(kpe, on=['shock', 'quarters_since_start'])
assert len(_g) == len(kpe) == 27
for _c in ('cost_of_shock', 'pct_of_shock_cost', 'turn_wait4', 'share_at_arrival'):
    assert _same(_g[_c], _g[_c + '_switching']), _c
_g = pd.read_csv(R3 / 'policy_disinflation.csv'); _g = _g[_g.shares == 'free'].merge(kpp, on='policy')
assert len(_g) == len(kpp) == 5 and (_g.quarters_back == _g.quarters_back_switching).all()
assert _same(_g.infl_part, _g.infl_part_switching) and _same(_g.out_part, _g.out_part_switching)
_g = pd.read_csv(R3 / 'policy_second_shock.csv').merge(kpp, on='policy')
assert (_g.extra_loss == _g.extra_loss_switching.round(0)).all()
_g = pd.read_csv(R4 / 'cred_next_shock_date.csv').merge(kpn, on=['policy', 'years'])
assert len(_g) == len(kpn) == 18 and _same(_g.extra_loss, _g.extra_loss_switching) and _same(_g.share_at_arrival, _g.share_at_arrival_switching)
_g = pd.read_csv(R4 / 'cred_sharp_turning_weight.csv').merge(kpn2, on='next_shock_year')
assert len(_g) == len(kpn2) and _same(_g.sharp_wins_below, _g.sharp_wins_below_switching)
_g = pd.read_csv(R3 / 'policy_overshoot.csv'); _g = _g[_g.learner == 'baseline'].merge(kpo, on='extra_points')
assert len(_g) == len(kpo) == 8 and (_g.quarters_back == _g.quarters_back_switching).all()
assert (_g.loss == _g.loss_switching.round(0)).all() and (_g.lowest_inflation == _g.lowest_inflation_switching.round(2)).all()

# (2) every ordering that Section 5 states, checked in both versions
_tb = pd.read_csv(R4 / 'cred_wait_grid.csv'); _tb = _tb[_tb.model == 'textbook'].groupby('persistence').pct_wait4.first()
_rest = {}


def _orderings(kn):
    c = lambda name: f'{name}_{kn}'                                  # noqa: E731
    # who can afford to wait
    for (rho, size), g in kpw.groupby(['persistence', 'size_points']):
        g = g.sort_values('share0', ascending=False)                 # shares 0.92, 0.5, 0.2
        p4, p8 = g[c('pct_wait4')].values, g[c('pct_wait8')].values
        assert p4[0] < p4[1] < p4[2], (kn, rho, size)                # waiting costs more at a lower share
        assert p4[0] < 10, (kn, rho, size)                           # and little with credibility intact
        for col in ('turn_wait4', 'turn_wait8'):                     # the weight at which waiting pays rises as the share falls
            t = g[c(col)].values
            assert t[0] <= t[1] <= t[2] and t[0] < t[2], (kn, rho, size, col)
        assert math.isinf(g[c('turn_wait8')].values[2])              # two years at a share of 0.2: no weight
        assert p4[2] > _tb[rho], (kn, rho, size)                     # low credibility loses more than the textbook bank
        if rho > 0:
            assert p4[0] < _tb[rho], (kn, rho, size)                 # high credibility loses less
        else:
            assert abs(p4[0] - _tb[rho]) < 1
        if rho == 0.85:
            assert abs(p4[0]) < 3 and p8[0] < 25 and p8[2] > 100, (kn, size)   # a year is cheap, two are not
    x = kpw.set_index(['persistence', 'share0', 'size_points'])[c('extra_wait4')]
    for rho in (0.0, 0.5):                                           # a larger shock does not make up for credibility
        beat = min(s_ for s_ in SIZES if x.loc[(rho, 0.2, s_)] > x.loc[(rho, 0.92, max(SIZES))])
        assert beat <= float(N[f"wg.beat.{int(round(100 * rho))}.size"]), (kn, rho, beat)   # at the size named in the text, or a smaller one
    assert x.loc[(0.85, 0.92, max(SIZES))] < 0 < x.loc[(0.85, 0.2, min(SIZES))]
    for _, g in kpd.groupby(['persistence', 'size_points']):         # a rise in demand
        p = g.sort_values('share0', ascending=False)[c('pct_wait4')].values
        assert 0 < p[0] < p[1] < p[2], kn
    # after an inflation
    for shock, g in kpe.groupby('shock'):
        g = g.sort_values('quarters_since_start').set_index('quarters_since_start')
        late = g.loc[12:]
        assert (late[c('pct_of_shock_cost')].diff().dropna() < 0.01).all(), (kn, shock)       # room to wait comes back with the share
        assert g.loc[12, c('pct_of_shock_cost')] > g.loc[80, c('pct_of_shock_cost')] + 30, (kn, shock)
        assert g.loc[12, c('cost_of_shock')] > 4 * g.loc[80, c('cost_of_shock')], (kn, shock)
        t = late[c('turn_wait4')].values
        assert all(a_ >= b_ - 1e-9 for a_, b_ in zip(t, t[1:])), (kn, shock)                  # and so does the weight
        if shock == 'transitory':
            assert np.isinf(g.loc[:12, c('turn_wait4')]).all(), kn
        rho = RHO_OF[shock]
        rest = kpw[(kpw.persistence == rho) & (kpw.size_points == 2.0) & (kpw.share0 == 0.92)][c('turn_wait4')].iloc[0]
        assert abs(g.loc[80, c('turn_wait4')] - rest) < 0.02, (kn, shock)
    _rest[kn] = float(kpe[kpe.quarters_since_start <= 12][c('turn_wait4')].min())
    assert _rest[kn] > 3 > kpw[(kpw.persistence == 0.85) & (kpw.share0 == 0.2)][c('turn_wait4')].max(), kn
    # bringing inflation down
    d = kpp.set_index('policy')
    base, grad, large, temp, very = (d.loc[n_] for n_ in ('baseline rule (1.5)', 'gradual (1.5 to 3.5 over five years)',
                                                         'large (3.5)', 'large for two years, then baseline', 'very large (5)'))
    assert large[c('quarters_back')] < grad[c('quarters_back')] < base[c('quarters_back')], kn
    assert large[c('quarters_to_half_share')] < grad[c('quarters_to_half_share')] < base[c('quarters_to_half_share')], kn
    assert base[c('output_lost')] < grad[c('output_lost')] < large[c('output_lost')], kn
    assert large[c('loss')] < temp[c('loss')] < grad[c('loss')] < base[c('loss')] and temp[c('loss')] < 1.02 * large[c('loss')], kn
    alt = lambda r: r[c('infl_part')] + 4.0 * r[c('out_part')]       # noqa: E731
    assert alt(base) < min(alt(grad), alt(large), alt(temp)), kn
    turn = (base[c('infl_part')] - large[c('infl_part')]) / (large[c('out_part')] - base[c('out_part')])
    assert abs(turn - float(N['twd.large'])) < 0.02, (kn, turn)
    # the next shock
    assert base[c('share_when_shock_arrives')] < 0.2 < 0.5 < temp[c('share_when_shock_arrives')], kn
    assert base[c('extra_loss')] > 4 * temp[c('extra_loss')], kn
    w = kpn2.set_index('next_shock_year')[c('sharp_wins_below')]
    assert np.isinf(w.loc[[3, 4, 5]]).all() and w.loc[0] == w.min() and w.loc[0] > 1, kn
    assert w.loc[[2, 6]].min() > 2 > w.loc[7:].max() and w.loc[7:].is_monotonic_decreasing, kn
    assert abs(w.loc[0] - float(N['tws.none'])) < 0.01 and abs(w.loc[15] - w.loc[0]) < 0.05, kn
    assert (kpn2[c('total_large')] < kpn2[c('total_baseline')]).all(), kn
    e = kpn.pivot(index='years', columns='policy', values=c('extra_loss'))
    assert (e['large for two years'] < e['baseline rule']).all(), kn
    assert e.loc[8, 'baseline rule'] < 0.2 * e.loc[5, 'baseline rule'] and e.loc[15, 'baseline rule'] < 1.05 * e.loc[15, 'large for two years'], kn
    # an extra tightening
    o = kpo.set_index('extra_points')
    ok_, bad_ = int(N['po.base.maxok']), int(N['po.base.minbad'])
    up = o.loc[:ok_]
    assert (up[c('quarters_back')].diff().dropna() < 0).all() and (up[c('share_after_five_years')].diff().dropna() > 0).all(), kn
    assert o.loc[ok_, c('quarters_below_1p5')] == 0 < o.loc[bad_, c('quarters_below_1p5')], kn
    assert o.loc[bad_, c('quarters_back')] > o.loc[ok_, c('quarters_back')] and o.loc[8, c('quarters_back')] > o.loc[0, c('quarters_back')], kn
    assert o.loc[8, c('share_after_five_years')] < o.loc[0, c('share_after_five_years')], kn
    assert o[c('loss')].idxmin() in (ok_, bad_) and abs(o.loc[bad_, c('loss')] / o.loc[ok_, c('loss')] - 1) < 0.03, kn
    assert (o.loc[bad_:, c('loss')].diff().dropna() > 0).all() and (o[c('loss_alt')].diff().dropna() > 0).all(), kn


for _kn in ('switching', 'others'):
    _orderings(_kn)
assert abs(_rest['switching'] - float(N['twa.early.min'])) < 0.006

# (3) how far apart the two versions are
_wsh = {s_: kpw[kpw.share0 == s_] for s_ in (0.92, 0.5, 0.2)}
_groups = [(f"Waiting, cost-push shock, share {s_:.2f}".replace('0.50', '0.5').replace('0.20', '0.2'), _wsh[s_], 3) for s_ in (0.92, 0.5, 0.2)]
_groups += [('Waiting, rise in demand', kpd, 2), ('Waiting after an inflation', kpe, 2),
            ('Bringing inflation down', kpp, 1), ('The next shock, by date', kpn, 1),
            ('An extra tightening', kpo, 1)]
rows = []
_runs = 0
for _label, _d, _per in _groups:
    _i = _d.gap_pi.idxmax()
    _runs += _per * len(_d)
    rows.append(f"{_label} & {_per * len(_d)} & {f(_d.gap_pi.max())} & {f(_d.peak_at_gap[_i], 1)} & {f(_d.gap_share.max())} & "
                f"{f(100 * _d.loss_ratio_min.min(), 0)} to {f(100 * _d.loss_ratio_max.max(), 0)} \\\\\n")
(HERE / 'tab_knowledge_policy.tex').write_text(''.join(rows) + "\\bottomrule\n")
N['kp.runs'] = str(_runs)
_all = pd.concat([d_[['gap_pi', 'gap_share', 'peak_at_gap', 'loss_ratio_min', 'loss_ratio_max']] for _, d_, _ in _groups], ignore_index=True)
_i = _all.gap_pi.idxmax()
N['kp.gap.max'] = f(_all.gap_pi.max()); N['kp.gap.max.peak'] = f(_all.peak_at_gap[_i], 0)
assert kpw.gap_pi.idxmax() == kpw[(kpw.persistence == 0.85) & (kpw.size_points == 4.0) & (kpw.share0 == 0.2)].index[0]
assert kpw.gap_pi_wait8.max() == kpw.gap_pi.max() == _all.gap_pi.max()          # the largest gap is on the two-year wait named in the text
N['kp.gap.year.max'] = f(max(kpw[['gap_pi_wait0', 'gap_pi_wait4']].max().max(), kpd.gap_pi.max(), kpe.gap_pi.max(),
                             kpp.gap_pi.max(), kpn.gap_pi.max(), kpo.gap_pi.max()))
N['kp.gap.rel.max'] = f(100 * (_all.gap_pi / _all.peak_at_gap).max(), 0)
N['kp.gap.share.max'] = f(_all.gap_share.max())
N['kp.loss.min'] = f(100 * _all.loss_ratio_min.min(), 0); N['kp.loss.max'] = f(100 * _all.loss_ratio_max.max(), 0)
assert float(N['kp.gap.max']) > float(N['kp.gap.year.max']) > 5 * float(N['rk.gap.others'])
# magnitudes that move
for s_ in (0.92, 0.5, 0.2):
    N[f"kp.pct.diff.{int(round(100 * s_))}"] = f((_wsh[s_].pct_wait4_others - _wsh[s_].pct_wait4_switching).abs().max(), 0)
assert int(N['kp.pct.diff.92']) < int(N['kp.pct.diff.50']) < int(N['kp.pct.diff.20']) < 10
_l = _wsh[0.2]
N['kp.tw.85.20.min'] = tw(_l[_l.persistence == 0.85].turn_wait4_others.min())
N['kp.tw.less.20.min'] = f(_l[_l.persistence < 0.85].turn_wait4_others.min(), 1)
assert _same([_l[_l.persistence == 0.85].turn_wait4_switching.min()], [float(N['tw.85.switching.20.min'])], 0.01)
assert abs(_l[_l.persistence < 0.85].turn_wait4_switching.min() - float(N['tw.less.20.min'])) < 0.06
N['kp.twa.early.min'] = tw(_rest['others'])
_d = kpp.set_index('policy')
N['kp.ps.base.extra'] = f(_d.loc['baseline rule (1.5)', 'extra_loss_others'], 0)
N['kp.ps.largetemp.extra'] = f(_d.loc['large for two years, then baseline', 'extra_loss_others'], 0)
assert f(_d.loc['baseline rule (1.5)', 'extra_loss_switching'], 0) == N['ps.base.extra']
assert f(_d.loc['large for two years, then baseline', 'extra_loss_switching'], 0) == N['ps.largetemp.extra']
_w = kpn2.set_index('next_shock_year')
N['kp.tws.6'] = f(_w.loc[6, 'sharp_wins_below_others']); N['kp.tws.6.full'] = f(_w.loc[6, 'sharp_wins_below_switching'])
assert N['kp.tws.6.full'] == N['tws.early.min']
N['kp.po.best'] = str(int(kpo.set_index('extra_points').loss_others.idxmin()))
assert kpo.set_index('extra_points').loss_switching.idxmin() == int(N['kp.po.best'])
# by share of rational agents: the persistent cost-push shock of 4 points from rest
_L = kpl[kpl.experiment == 'cost-push, 4 points'].set_index('rational_share')
for lam_ in _L.index:
    k_ = f"kp.lam.{int(round(100 * lam_))}"
    N[k_ + '.gap'] = f(_L.loc[lam_, 'gap_pi']); N[k_ + '.loss.others'] = f(_L.loc[lam_, 'loss_others'], 0)
    N[k_ + '.loss.full'] = f(_L.loc[lam_, 'loss_switching'], 0)
assert _L.gap_pi.is_monotonic_increasing and sorted(_L.index) == [0.2, 0.35, 0.6, 0.8]
for _, g_ in kpl.groupby('experiment'):
    assert g_.sort_values('rational_share').gap_pi.is_monotonic_increasing

# ---------------------------------------------------------------- draft 21
# One parameter of the textbook block changed at a time (structural.py)
st = pd.read_csv(R4 / 'structural.csv')
assert st.converged.all() and st.parameter.iloc[0] == 'baseline' and len(st) == 14
_b = st.iloc[0]
# the baseline row is the paper's
assert f(_b.ratio_20_4, 0) == N['cost.ratio.5.1'] and f(_b.cost_4) == N['cost4'] and f(_b.cost_20) == N['cost20']
assert f(_b.demand_lowest_share) == N['se.base.dshare'] and f(_b.costpush_lowest_share) == N['se.base.cshare']
_g = pd.read_csv(R4 / 'cred_wait_grid.csv')
_g = _g[(_g.model == 'switching') & (_g.persistence == 0.85) & (_g.size_points == 2.0)].set_index('share0').pct_wait4
assert _same([_b.pct_wait4_92, _b.pct_wait4_50, _b.pct_wait4_20], [_g[0.92], _g[0.5], _g[0.2]])
# what holds in every row
assert ((st.cost_4 < st.cost_12) & (st.cost_12 < st.cost_20) & (st.cost_20 < st.cost_40)).all()
assert (st.ratio_20_4 > 5).all()                       # more than in proportion to the years
assert ((st.pct_wait4_92 < st.pct_wait4_50) & (st.pct_wait4_50 < st.pct_wait4_20)).all()


def _big(x):
    t = f"{abs(x):,.0f}".replace(',', '{,}')
    return ('$-$' if x < 0 and t != '0' else ('+' if x > 0 and t != '0' else '')) + t


_LAB = {'lambda_fire': lambda v: 'No rational agents' if v == 0 else f'Rational share {v:g}',
        'kappa': lambda v: f'Slope {v:g}', 'sigma': lambda v: f'Elasticity {v:.1f}'.replace('.0', ''),
        'phi_pi': lambda v: f'Response to inflation {v:g}', 'phi_y': lambda v: f'Response to output {v:g}'}
rows = []
for r in st.itertuples():
    lab = 'Baseline' if r.parameter == 'baseline' else _LAB[r.parameter](r.value)
    rows.append(f"{lab} & {f(r.cost_4)} & {f(r.cost_20)} & {f(r.ratio_20_4, 0 if r.ratio_20_4 >= 10 else 1)} & "
                f"{f(r.demand_lowest_share)} & {f(r.costpush_lowest_share)} & {_big(r.pct_wait4_92)} & {_big(r.pct_wait4_50)} & {_big(r.pct_wait4_20)} \\\\\n")
(HERE / 'tab_structural.tex').write_text(''.join(rows) + "\\bottomrule\n")
# the share above which no response to inflation is enough, by slope of the Phillips curve
assert f(_b.theta_star) == N['thetastar']
_ts = st[st.parameter == 'kappa'].set_index('value').theta_star
assert _ts.is_monotonic_increasing and _ts[0.01] < _b.theta_star < _ts[0.05] and _ts[0.3] > 1
N['sl.ts.05'] = f(_ts[0.05]); N['sl.ts.13'] = f(_ts[0.1275])
N['sl.limit'] = f(_b.slope_limit_at_rest)
# draft 24: what moves the level of the cost of disinflation (output lost for each point
# of inflation removed after five years at 10 percent, as sac.5)
_sac = st.cost_20 / 8.0
assert f(_sac.iloc[0]) == N['sac.5']
_rng = {}
for _par in st.parameter.unique():
    if _par == 'baseline':
        continue
    _v = list(_sac[st.parameter == _par]) + [_sac.iloc[0]]
    _rng[_par] = max(_v) - min(_v)
assert max(_rng, key=_rng.get) == 'lambda_fire'                  # 'moves most with the rational share'
_sl = st[st.parameter == 'lambda_fire'].set_index('value').cost_20 / 8.0
_sk = st[st.parameter == 'kappa'].set_index('value').cost_20 / 8.0
assert _sl[0.0] > _sl[0.2] > _sac.iloc[0] > _sl[0.6]              # falls as the rational share rises
assert _sk[0.01] > _sac.iloc[0] > _sk[0.05] > _sk[0.1275] > _sk[0.3]   # a steeper curve lowers it
N['st.sac.lam0'] = f(_sl[0.0]); N['st.sac.lam60'] = f(_sl[0.6])
N['st.sac.k01'] = f(_sk[0.01]); N['st.sac.k13'] = f(_sk[0.1275])
assert _ts[0.1275] < float(s.share_at_rest) and 0.1275 < _b.slope_limit_at_rest < 0.3
N['st.ratio.min'] = f(st.ratio_20_4.min(), 1); N['st.ratio.max'] = f(st.ratio_20_4.max(), 0)
N['st.dshare.min'] = f(st.demand_lowest_share.min()); N['st.dshare.max'] = f(st.demand_lowest_share.max())
_k = st[st.parameter == 'kappa'].set_index('value')
assert sorted(_k.index) == [0.01, 0.05, 0.1275, 0.3]                       # the slopes named in the text
N['st.wait.k05.92'] = pct(_k.loc[0.05, 'pct_wait4_92']).lstrip('+'); N['st.wait.k13.92'] = pct(_k.loc[0.1275, 'pct_wait4_92']).lstrip('+')
assert _k.pct_wait4_92.is_monotonic_increasing and _k.loc[0.05, 'pct_wait4_92'] > 0
for _c in ('pct_wait4_92', 'pct_wait4_50', 'pct_wait4_20'):                # with a flatter curve waiting is cheaper at every share
    assert _k.loc[0.01, _c] < _b[_c]
_e = st[(st.parameter == 'sigma') & (st.value > 1)].iloc[0]
assert abs(_e.value - 1 / 0.157) < 1e-9
N['st.elast.value'] = f(_e.value, 1); N['st.elast.ratio'] = f(_e.ratio_20_4, 0)
N['st.elast.c1.times'] = ['no', 'one', 'two', 'three', 'four'][int(round(_e.cost_4 / _b.cost_4))]; assert abs(_e.cost_4 / _b.cost_4 - 3) < 0.2
N['st.elast.wait.92'] = pct(_e.pct_wait4_92); N['st.elast.wait.50'] = pct(_e.pct_wait4_50).lstrip('+')
assert abs(_e.pct_wait4_92 - _b.pct_wait4_92) < 1 and _e.pct_wait4_50 > 30

# ---------------------------------------------------------------- draft 26
# A new shock every quarter (repeated_shocks.py)
rs = pd.read_csv(R4 / 'repeated_shocks.csv').set_index('row')
_yd = pd.read_csv(R4 / 'repeated_shocks_yardstick.csv').iloc[0]
_MAIN = ['pass_1', 'pass_2', 'pers_025', 'pers_05', 'pers_1', 'dem_05', 'dem_1', 'dem_15', 'mix']
assert (rs.n_failed == 0).all() and (rs.loc[_MAIN, 'n_failed_fixed'] == 0).all()      # every quarter converged
assert (rs.quarters == rs.runs * 1000).all() and rs.runs.nunique() == 1
assert f(rs.theta_star.iloc[0], 3) == f(float(s.theta_star), 3)
N['rs.runs'] = str(int(rs.runs.iloc[0])); N['rs.quarters'] = '1{,}000'
N['rs.burn'] = str(int(rs.burn.iloc[0]))


def _p(x):                       # a fraction of quarters as percent
    return f(100 * x, 1 if 100 * x < 9.95 else 0)


def _c(x):                       # spells per century
    return f(x, 1 if x < 9.95 else 0)


_GRP = (('Cost-push shocks that are gone next quarter', ('pass_1', 'pass_2'), 'size_costpush'),
        ('Cost-push shocks with persistence 0.5', ('pers_025', 'pers_05', 'pers_1'), 'size_costpush'),
        ('Natural-rate shocks with persistence 0.9', ('dem_05', 'dem_1', 'dem_15'), 'size_natural'),
        ('Both, at the yardstick sizes', ('mix',), None))
rows = []
for head, keys, col in _GRP:
    rows.append(("\\addlinespace\n" if rows else "") + f"\\multicolumn{{9}}{{l}}{{\\emph{{{head}}}}} \\\\\n")
    for k_ in keys:
        r = rs.loc[k_]
        lab = f"\\quad {r[col]:g}" if col else f"\\quad {r.size_costpush:g} and {r.size_natural:g}"
        some = r.spells_half_per_century > 0
        rows.append(f"{lab} & {f(r.sd_pi)} & {f(r.sd_pi_fixed)} & {f(r.share_mean)} & {_p(r.below_half)} & {_p(r.below_star)} & "
                    f"{_c(r.spells_half_per_century)} & {f(r.spell_half_mean, 0) if some else '--'} & "
                    f"{int(r.spell_half_max) if some else '--'} \\\\\n")
        t_ = 'rs.' + k_.replace('_', '')
        N[t_ + '.sd'] = f(r.sd_pi); N[t_ + '.sdfix'] = f(r.sd_pi_fixed); N[t_ + '.share'] = f(r.share_mean)
        N[t_ + '.half'] = _p(r.below_half); N[t_ + '.star'] = _p(r.below_star)
        N[t_ + '.n'] = _c(r.spells_half_per_century); N[t_ + '.len'] = f(r.spell_half_mean, 0)
        N[t_ + '.max'] = str(int(r.spell_half_max)); N[t_ + '.ac'] = f(r.ac_pi); N[t_ + '.acfix'] = f(r.ac_pi_fixed)
        N[t_ + '.amp'] = f(100 * (r.sd_pi / r.sd_pi_fixed - 1), 0); N[t_ + '.times'] = f(r.sd_pi / r.sd_pi_fixed, 1)
        N[t_ + '.sdy'] = f(r.sd_y, 1); N[t_ + '.sdyfix'] = f(r.sd_y_fixed, 1)
(HERE / 'tab_repeated.tex').write_text(''.join(rows) + "\\bottomrule\n")
_m = rs.loc[_MAIN]
# the yardstick: about as volatile and as persistent as the data, and it is the data of Section 7
assert _yd['first'] == '1992Q1' and _yd['last'] == '2019Q4'
assert abs(rs.loc['mix', 'sd_pi'] / _yd.sd_pi - 1) < 0.05 and abs(rs.loc['mix', 'ac_pi'] - _yd.ac_pi) < 0.1
N['rs.yard.sd'] = f(_yd.sd_pi); N['rs.yard.ac'] = f(_yd.ac_pi)
N['rs.mix.cp'] = f"{rs.loc['mix', 'size_costpush']:g}"; N['rs.mix.nr'] = f"{rs.loc['mix', 'size_natural']:g}"
# 'shocks that pass leave credibility alone': the rows with passing cost-push shocks, and the yardstick
for k_ in ('pass_1', 'pass_2', 'mix'):
    assert rs.loc[k_, 'share_mean'] > 0.75 and rs.loc[k_, 'below_half'] < 0.10 and rs.loc[k_, 'below_star'] < 0.01
    assert rs.loc[k_, 'sd_pi'] / rs.loc[k_, 'sd_pi_fixed'] < 1.10
# 'persistence is what spends it': within each kind the time below one half rises with the size, the smallest
# size of each persistent kind is harmless, and the largest has the share below one half most of the time
for a_, b_, c_ in (('pers_025', 'pers_05', 'pers_1'), ('dem_05', 'dem_1', 'dem_15')):
    assert rs.loc[a_, 'below_half'] < 0.005 and rs.loc[c_, 'below_half'] > 0.5
    assert rs.loc[a_, 'below_half'] < rs.loc[b_, 'below_half'] < rs.loc[c_, 'below_half']
    assert rs.loc[a_, 'sd_pi'] / rs.loc[a_, 'sd_pi_fixed'] < 1.05 and rs.loc[c_, 'sd_pi'] / rs.loc[c_, 'sd_pi_fixed'] > 2
assert rs.loc['pass_1', 'below_half'] < rs.loc['pass_2', 'below_half']
assert rs.loc['dem_05', 'share_min'] > 0.5                                   # 'never falls below one half'
assert rs.loc['pers_1', 'size_costpush'] / rs.loc['pers_025', 'size_costpush'] == 4 and rs.loc['dem_15', 'size_natural'] / rs.loc['dem_05', 'size_natural'] == 3
assert rs.loc['pers_1', 'size_costpush'] == 2 * rs.loc['pers_05', 'size_costpush'] and rs.loc['pass_2', 'size_costpush'] == 2.0   # 'at twice that size'
assert 0.4 < rs.loc['pers_05', 'sd_pi'] / rs.loc['pass_2', 'sd_pi'] < 0.55         # 'half as volatile'
assert rs.loc['pers_05', 'spell_half_mean'] > 8 and rs.loc['dem_1', 'spell_half_mean'] > 8   # 'spells that last years'
# a persistent shock half the size does more than a passing one: 0.5 against 2
assert rs.loc['pers_05', 'below_half'] - 2 * rs.loc['pers_05', 'se_below_half'] > rs.loc['pass_2', 'below_half'] + 2 * rs.loc['pass_2', 'se_below_half']
assert rs.loc['pers_05', 'sd_pi'] < rs.loc['pass_2', 'sd_pi'] / 2                    # with inflation half as volatile
# switching makes inflation more persistent in every row
assert (_m.ac_pi > _m.ac_pi_fixed).all()
# long spells: the longest spell below one half, in years
N['rs.pers05.max.years'] = f(rs.loc['pers_05', 'spell_half_max'] / 4, 0)
N['rs.dem15.max.years'] = f(rs.loc['dem_15', 'spell_half_max'] / 4, 0)
N['rs.max.all'] = str(int(_m.spell_half_max.max()))
assert rs.loc['dem_1', 'spell_half_mean'] > 3 * rs.loc['mix', 'spell_half_mean']       # 'the spells are long' under demand shocks
# output is less volatile with switching when demand shocks are large
assert rs.loc['dem_15', 'sd_y'] < rs.loc['dem_15', 'sd_y_fixed'] and rs.loc['dem_1', 'sd_y'] < rs.loc['dem_1', 'sd_y_fixed']
# 'noise protects the anchor': the same demand shocks with passing cost-push shocks added
assert rs.loc['mix', 'size_natural'] == rs.loc['dem_1', 'size_natural'] and rs.loc['mix', 'rho_u'] == 0
assert rs.loc['mix', 'below_half'] + 2 * rs.loc['mix', 'se_below_half'] < rs.loc['dem_1', 'below_half'] - 2 * rs.loc['dem_1', 'se_below_half']
assert rs.loc['mix', 'below_star'] + 2 * rs.loc['mix', 'se_below_star'] < rs.loc['dem_1', 'below_star'] - 2 * rs.loc['dem_1', 'se_below_star']
# no attention cost: the share starts at one half and the target wins on average
_nc = rs.loc['mix_nocost']
assert not _nc.attention_cost and _nc.share_mean - 2 * _nc.se_share_mean > 0.6
N['rs.nocost.share'] = f(_nc.share_mean); N['rs.nocost.half'] = _p(_nc.below_half)
# what the rational agents know
for k_ in ('pers_05', 'mix'):
    t_ = 'rs.' + k_.replace('_', '')
    for kn_ in ('others', 'naive'):
        N[f'{t_}.{kn_}.half'] = _p(rs.loc[f'{k_}_{kn_}', 'below_half']); N[f'{t_}.{kn_}.share'] = f(rs.loc[f'{k_}_{kn_}', 'share_mean'])
    assert abs(rs.loc[f'{k_}_others', 'below_half'] - rs.loc[k_, 'below_half']) < 0.01          # foresight of the switching: within a point
assert rs.loc['pers_05_naive', 'below_half'] < rs.loc['pers_05', 'below_half'] and rs.loc['mix_naive', 'below_half'] > rs.loc['mix', 'below_half']
N['rs.se.half.max'] = f(100 * _m.se_below_half.max(), 1); N['rs.se.share.max'] = f(_m.se_share_mean.max())
N['rs.half.max'] = _p(_m.below_half.max())
# the learner on the actual series, for the comparison with the yardstick row (evidence.py)
assert abs(float(N['epi.share.mean.1992.2019']) - rs.loc['mix', 'share_mean']) < 0.1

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
