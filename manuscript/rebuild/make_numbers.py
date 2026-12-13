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
for r in ri.itertuples():
    k = f"ri.{int(r.quarters_rising)}"
    N[k + '.reached'] = str(int(r.inflation_reached))
    N[k + '.target'] = f(r.target)
    N[k + '.trend'] = f(r.trend)
    N[k + '.need'] = f(r.response_needed, 1)
    rows.append(f"{int(r.quarters_rising)} & {int(r.inflation_reached)} & {r.target:.2f} & {r.trend:.2f} & "
                f"{r.response_needed:.1f} \\\\\n")
(HERE / 'tab_rising.tex').write_text(''.join(rows) + "\\bottomrule\n")
lowest = ri.response_needed.min()
N['ri.lastfree'] = str(int(ri[ri.response_needed == lowest].quarters_rising.max()))
N['ri.firstbound'] = str(int(ri[ri.response_needed > 1.5].quarters_rising.min()))
N['ri.lowestgrid'] = f(lowest, 1)
N['ri.needmax'] = f(ri.response_needed.max(), 1)
smap = pd.read_csv(R4 / 'stability_map.csv')
m35 = smap[(smap.lam - 0.35).abs() < 1e-9].set_index('target_share')
for th in (0.0, 0.05, 0.1, 0.15, 0.2, 0.25):
    row = m35.loc[[x for x in m35.index if abs(x - th) < 1e-9][0]]
    N[f"sm.trend.{int(round(100 * th))}"] = f(row.rest_trend)
    N[f"sm.last.{int(round(100 * th))}"] = f(row.rest_last)
st = pd.read_csv(R4 / 'stabilization.csv')
orth = st[(st.strategy == 'orthodox') & st.stable & (st.resid == 0)]
N['st.orth.min'] = f(orth.phi_pi.min(), 0)
N['st.orth.trough'] = f(-orth.loc[orth.phi_pi.idxmin(), 'min_y'], 0)
N['st.orth.fail'] = f(st[(st.strategy == 'orthodox') & ~st.stable].phi_pi.max(), 1)
rs = st[(st.strategy == 'reset') & (st.phi_pi == 1.5) & st.stable]
N['st.reset.minq'] = str(int(rs.transition_q.min()))
N['st.reset.trough'] = f(-rs.loc[rs.transition_q.idxmin(), 'min_y'], 0)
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
cor = pd.read_csv(R3 / 'policy_corridor.csv')
assert cor.capped_fixed.all()
N['cor.cap'] = f(cor.largest_shock_fixed.max(), 0)
rows = []
for phi, g in cor.groupby('phi_pi'):
    g = g.set_index('shock')
    cells = []
    for kind, tag in (('cost-push', 'cost'), ('demand', 'demand')):
        r = g.loc[kind]
        k = f"cor.{int(round(100 * phi))}.{tag}"
        N[k] = ('more than ' + f(r.largest_shock_free, 0)) if r.capped_free else f(r.largest_shock_free)
        cells.append('$>$' + f(r.largest_shock_free, 0) if r.capped_free else f(r.largest_shock_free))
    rows.append(f"{phi:.2f} & {cells[0]} & {cells[1]} \\\\\n")
(HERE / 'tab_corridor.tex').write_text(''.join(rows) + "\\bottomrule\n")
N['cor.safe'] = f(cor[cor.capped_free].phi_pi.min())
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

with open(HERE / 'numbers.tex', 'w') as fh:
    fh.write("% generated by make_numbers.py; do not edit\n")
    for k, v in sorted(N.items()):
        fh.write(f"\\expandafter\\def\\csname num@{k}\\endcsname{{{v}}}\n")
print(f"{len(N)} numbers written")
