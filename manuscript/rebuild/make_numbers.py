"""Write numbers.tex and the table bodies of the rebuilt paper from result files.

No result is typed in paper.tex. The text writes \\N{key}; this script defines
every key from the CSV files under output/simulations/. An unknown key stops
the LaTeX run. Run the pipeline first (python code/run_all.py), then from the
project root:  python manuscript/rebuild/make_numbers.py
"""
from pathlib import Path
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
                f"{lo.loc[T, 'baseline_cum_output']:.2f} & {int(hi.loc[T, 'standard_quarters_back'])} & "
                f"{abs(hi.loc[T, 'standard_cum_output']):.2f} \\\\\n")
    N[f'share{T}'] = f(hi.loc[T, 'baseline_share_on_target'])
    N[f'cost{T}'] = f(-hi.loc[T, 'baseline_cum_output'])
    N[f'backhi{T}'] = str(int(hi.loc[T, 'baseline_quarters_back']))
    N[f'backlo{T}'] = str(int(lo.loc[T, 'baseline_quarters_back']))
    N[f'gainlo{T}'] = f(lo.loc[T, 'baseline_cum_output'])
(HERE / 'tab_time_away.tex').write_text(''.join(rows) + "\\bottomrule\n")

# ---- Section 4: episodes
import pickle
R3 = ROOT / 'output' / 'simulations' / 'section_3'
SLUG = {'textbook': 'textbook', 'kinked curve': 'kinked', 'switching': 'switching',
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
sm = pd.read_csv(R3 / 'episodes_small.csv').iloc[0]
N['ep.small.corr'] = f(sm.correlation, 3)
N['ep.small.sdratio'] = f(sm.sd_ratio)

E = ep.set_index(['experiment', 'model'])
rows = []
for m in ('textbook', 'kinked curve', 'switching', 'switching and kinked curve'):
    u, d = E.loc[('demand_up', m)], E.loc[('demand_down', m)]
    sh = '--' if u.lowest_share != u.lowest_share else f"{u.lowest_share:.2f}"
    name = {'textbook': 'Textbook', 'kinked curve': 'Kinked Phillips curve', 'switching': 'Rule switching',
            'switching and kinked curve': 'Both'}[m]
    rows.append(f"{name} & {u.peak:.1f} & {int(u.quarters_above_3)} & {f(d.trough, 1)} & {int(d.quarters_below_1)} & {sh} \\\\\n")
(HERE / 'tab_demand.tex').write_text(''.join(rows) + "\\bottomrule\n")

rows = []
for rho in ('0.0', '0.5', '0.85'):
    t, s_ = E.loc[(f'persist_{rho}', 'textbook')], E.loc[(f'persist_{rho}', 'switching')]
    rows.append(f"Persistence {rho.rstrip('0').rstrip('.') or '0'} & {t.peak:.1f} & {int(t.quarters_above_3)} & {-t.output_low:.1f} & "
                f"{s_.peak:.1f} & {int(s_.quarters_above_3)} & {-s_.output_low:.1f} & {s_.lowest_share:.2f} \\\\\n")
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

with open(HERE / 'numbers.tex', 'w') as fh:
    fh.write("% generated by make_numbers.py; do not edit\n")
    for k, v in sorted(N.items()):
        fh.write(f"\\expandafter\\def\\csname num@{k}\\endcsname{{{v}}}\n")
print(f"{len(N)} numbers written")
