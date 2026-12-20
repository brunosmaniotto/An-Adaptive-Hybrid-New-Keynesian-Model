"""Figures of the rebuilt paper, drawn from saved simulation paths.

Run from the project root, after code/run_all.py:
    python manuscript/rebuild/make_figures.py
"""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
P = np.load(ROOT / 'output' / 'simulations' / 'section_3' / 'episodes_paths.npz')

INK, MUTED, GRID = '#1f1f1f', '#6b6b6b', '#e4e4e4'
# identity is carried by line style as well as colour, so the figure prints in grey
STYLE = {'textbook': dict(color='#4a4a4a', ls=(0, (5, 3)), lw=1.6, label='Textbook'),
         'kinked curve': dict(color='#f47230', ls=(0, (1, 1.5)), lw=2.0, label='Kinked Phillips curve'),
         'switching': dict(color='#257de0', ls='-', lw=2.0, label='Rule switching')}
plt.rcParams.update({'font.family': 'serif', 'font.size': 9, 'axes.edgecolor': MUTED,
                     'axes.labelcolor': INK, 'xtick.color': MUTED, 'ytick.color': MUTED,
                     'axes.spines.top': False, 'axes.spines.right': False})

T0, T1 = 4, 44                      # the shock arrives in quarter 4
q = np.arange(T1 - T0 + 1)
fig, ax = plt.subplots(2, 2, figsize=(6.6, 4.6), sharex=True,
                       gridspec_kw=dict(height_ratios=[1.5, 1.0], hspace=0.18, wspace=0.22))
for j, (exp, title) in enumerate((('demand_up', 'A rise in demand'), ('demand_down', 'A fall in demand'))):
    a = ax[0, j]
    a.axhline(2.0, color=MUTED, lw=0.7)
    for m in ('textbook', 'kinked curve', 'switching'):
        a.plot(q, P[f'{exp}|{m}|pi'][T0:T1 + 1], **STYLE[m])
    a.set_title(title, color=INK, fontsize=10)
    a.grid(axis='y', color=GRID, lw=0.6)
    b = ax[1, j]
    b.plot(q, P[f'{exp}|switching|theta'][T0:T1 + 1], color='#257de0', lw=2.0)
    b.set_ylim(0, 1); b.grid(axis='y', color=GRID, lw=0.6)
    b.set_xlabel('Quarters after the shock')
ax[0, 0].set_ylabel('Inflation, percent a year')
ax[1, 0].set_ylabel('Share on the target rule')
ax[0, 0].set_ylim(1.2, 13)
ax[0, 0].text(q[-1], 1.9, 'target', color=MUTED, fontsize=8, ha='right', va='top')
ax[0, 0].legend(frameon=False, fontsize=8, loc='upper right', handlelength=3.2)
ax[0, 1].text(16, -1.3, 'Textbook and kinked\ncurve coincide', color=INK, fontsize=8, va='top')
fig.savefig(HERE / 'fig_demand.pdf', bbox_inches='tight')
fig.savefig(HERE / 'fig_demand.png', dpi=140, bbox_inches='tight')
print('fig_demand written')


# ---------------------------------------------------------------- time away, and steady states by the policy rule
import pandas as pd                                     # noqa: E402
BLUE, ORANGE = '#257de0', '#f47230'
ta = pd.read_csv(ROOT / 'output' / 'simulations' / 'section_4_rebuild' / 'time_away.csv')
hi = ta[ta.inflation == 10.0].sort_values('quarters_away')
yrs = hi.quarters_away / 4.0
fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.7), gridspec_kw=dict(wspace=0.3))
a = ax[0]
a.plot(yrs, -hi.baseline_cum_output, color=BLUE, lw=2.0, marker='o', ms=3.5)
a.plot(yrs, -hi.fixed_cum_output, color=ORANGE, lw=2.0, ls=(0, (1, 1.5)))
a.plot(yrs, -hi.standard_cum_output, color='#4a4a4a', lw=1.6, ls=(0, (5, 3)))
a.text(yrs.iloc[-1], -hi.baseline_cum_output.iloc[-1] - 0.25, 'Rule switching', color=INK, fontsize=8, ha='right', va='top')
a.text(yrs.iloc[-1], 0.22, 'Nobody switches, and textbook', color=INK, fontsize=8, ha='right', va='bottom')
a.set_xlabel('Years at 10 percent inflation'); a.set_ylabel('Output lost on the way back,\npercent of a year')
a.grid(axis='y', color=GRID, lw=0.6); a.set_ylim(-0.2, None)
b = ax[1]
b.plot(yrs, hi.baseline_share_on_target, color=BLUE, lw=2.0, marker='o', ms=3.5)
b.set_xlabel('Years at 10 percent inflation'); b.set_ylabel('Share on the target rule')
b.set_ylim(0, 1); b.grid(axis='y', color=GRID, lw=0.6)
fig.savefig(HERE / 'fig_away.pdf', bbox_inches='tight')
fig.savefig(HERE / 'fig_away.png', dpi=140, bbox_inches='tight')
print('fig_away written')

# steady states by the response to inflation
R4 = ROOT / 'output' / 'simulations' / 'section_4_rebuild'
br = pd.read_csv(R4 / 'second_branch.csv')
band = float(pd.read_csv(R4 / 'analytics_summary.csv').band_points.iloc[0])
phi_y0 = float(br.phi_y.max())
fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.9), sharey=True, gridspec_kw=dict(wspace=0.12))
for a, phi_y, title in ((ax[0], phi_y0, 'Response to output of %.3f' % phi_y0), (ax[1], 0.0, 'No response to output')):
    g = br[br.phi_y == phi_y].sort_values('phi_pi')
    a.axhspan(2.0 - band, 2.0 + band, color=GRID, lw=0)
    det = g[g.target_determinate]
    a.plot(det.phi_pi, 2.0 + 0 * det.phi_pi, color=BLUE, lw=2.0)
    und = g[~g.target_determinate]
    if len(und):
        a.plot(und.phi_pi, 2.0 + 0 * und.phi_pi, color=BLUE, lw=1.2, ls=(0, (1, 1.5)))
    for sign in (1, -1):
        a.plot(g.phi_pi, 2.0 + sign * g.distance_points, color=ORANGE, lw=2.0, ls=(0, (4, 2)))
    a.set_title(title, color=INK, fontsize=10)
    a.set_xlim(0, 1.1); a.set_ylim(0, 4)
    a.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    a.set_xlabel('Response to inflation')
    a.grid(axis='y', color=GRID, lw=0.6)
ax[0].set_ylabel('Inflation at a steady state,\npercent a year')
ax[0].text(1.08, 2.08, 'target', color=INK, fontsize=8, ha='right', va='bottom')
ax[0].text(0.03, 3.05, 'second steady states', color=INK, fontsize=8, ha='left', va='bottom')
ax[0].text(0.03, 2.0 - band + 0.04, 'band', color=MUTED, fontsize=8, ha='left', va='bottom')
fig.savefig(HERE / 'fig_second.pdf', bbox_inches='tight')
fig.savefig(HERE / 'fig_second.png', dpi=140, bbox_inches='tight')
print('fig_second written')

# ---------------------------------------------------------------- the cost of return, by years and by share
GREY = '#4a4a4a'
RATE = {0.05: dict(color=GREY, ls=(0, (5, 3)), lw=1.6, marker='s', ms=3, label='One in twenty'),
        0.10: dict(color=BLUE, ls='-', lw=2.0, marker='o', ms=3.5, label='One in ten (baseline)'),
        0.20: dict(color=ORANGE, ls=(0, (1, 1.5)), lw=2.0, marker='^', ms=3.5, label='One in five')}
cr = pd.read_csv(R4 / 'cred_cost_of_return.csv')
cs = pd.read_csv(R4 / 'cred_cost_by_share.csv')
fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.7), gridspec_kw=dict(wspace=0.3), sharey=True)
for e, st in RATE.items():
    g = cr[cr.eta == e].sort_values('quarters_at_10')
    ax[0].plot(g.quarters_at_10 / 4.0, g.output_cost, **st)
    g = cs[cs.eta == e].sort_values('share_left')
    ax[1].plot(g.share_left, g.output_cost, **st)
ax[0].set_xlabel('Years at 10 percent inflation'); ax[0].set_ylabel('Output lost on the way back,\npercent of a year')
ax[1].set_xlabel('Share on the target rule at the start'); ax[1].set_xlim(0.85, 0.0)
for a in ax:
    a.grid(axis='y', color=GRID, lw=0.6)
ax[1].legend(frameon=False, fontsize=7.5, title='Reconsidering each quarter', title_fontsize=7.5, loc='upper left')
fig.savefig(HERE / 'fig_cost_share.pdf', bbox_inches='tight')
fig.savefig(HERE / 'fig_cost_share.png', dpi=140, bbox_inches='tight')
print('fig_cost_share written')

# ---------------------------------------------------------------- when the option to wait comes back
wa = pd.read_csv(R4 / 'cred_wait_after_inflation.csv')
SH = {'transitory': dict(color=GREY, ls=(0, (5, 3)), lw=1.6, marker='s', ms=3, label='Gone next quarter'),
      'half': dict(color=BLUE, ls='-', lw=2.0, marker='o', ms=3.5, label='Persistence 0.5'),
      'persistent': dict(color=ORANGE, ls=(0, (1, 1.5)), lw=2.0, marker='^', ms=3.5, label='Persistence 0.85')}
fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.7), gridspec_kw=dict(wspace=0.32))
for tag, st in SH.items():
    g = wa[wa.shock == tag].sort_values('quarters_since_start')
    ax[0].plot(g.quarters_since_start / 4.0, g.pct_of_shock_cost, **st)
ax[0].axhline(0, color=MUTED, lw=0.6)
ax[0].set_xlabel('Years since the return began')
ax[0].set_ylabel('What a year of waiting adds,\npercent of the cost of the shock')
ax[0].legend(frameon=False, fontsize=7.5); ax[0].grid(axis='y', color=GRID, lw=0.6)
g = wa[wa.shock == 'half'].sort_values('quarters_since_start')
ax[1].plot(g.quarters_since_start / 4.0, g.share_at_arrival, color=BLUE, lw=2.0, marker='o', ms=3.5)
ax[1].set_xlabel('Years since the return began'); ax[1].set_ylabel('Share on the target rule\nwhen the shock arrives')
ax[1].set_ylim(0, 1); ax[1].grid(axis='y', color=GRID, lw=0.6)
fig.savefig(HERE / 'fig_wait_after.pdf', bbox_inches='tight')
fig.savefig(HERE / 'fig_wait_after.png', dpi=140, bbox_inches='tight')
print('fig_wait_after written')

# ---------------------------------------------------------------- 2021 to 2023, quarter by quarter
qt = pd.read_csv(ROOT / 'output' / 'empirical' / 'survey_test' / 'evidence_quarters.csv')
x = np.arange(len(qt))
fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.7), gridspec_kw=dict(wspace=0.3))
a = ax[0]
a.plot(x, qt.survey_median, color=INK, lw=2.0, marker='o', ms=3.5, label='Households, median')
a.plot(x, qt.model, color=BLUE, lw=2.0, ls='-', marker='s', ms=3, label='Switching rule')
a.plot(x, qt.model_average, color=ORANGE, lw=2.0, ls=(0, (1, 1.5)), marker='^', ms=3.5, label='With professionals as rational third')
a.set_xticks(x[::2]); a.set_xticklabels([q[2:4] + ':' + q[5] for q in qt.quarter[::2]], fontsize=7.5)
a.set_ylabel('Expected inflation, percent'); a.set_ylim(2.5, 8.6); a.legend(frameon=False, fontsize=7, loc='upper left'); a.grid(axis='y', color=GRID, lw=0.6)
b = ax[1]
b.plot(x, qt.share, color=BLUE, lw=2.0, marker='s', ms=3, label='Share in the model')
b.plot(x, qt.implied_share, color=INK, lw=0, marker='o', ms=4, label='Share that would match the survey')
b.set_xticks(x[::2]); b.set_xticklabels([q[2:4] + ':' + q[5] for q in qt.quarter[::2]], fontsize=7.5)
b.set_ylim(0, 1); b.set_ylabel('Share on the target rule'); b.legend(frameon=False, fontsize=7, loc='lower left'); b.grid(axis='y', color=GRID, lw=0.6)
fig.savefig(HERE / 'fig_2021.pdf', bbox_inches='tight')
fig.savefig(HERE / 'fig_2021.png', dpi=140, bbox_inches='tight')
print('fig_2021 written')


# ---------------------------------------------------------------- a new shock every quarter: one century
rs = np.load(R4 / 'repeated_shocks_paths.npz')
ts = float(pd.read_csv(R4 / 'repeated_shocks.csv').theta_star.iloc[0])
yr = np.arange(400) / 4.0
fig, ax = plt.subplots(2, 2, figsize=(6.6, 4.4), sharex=True,
                       gridspec_kw=dict(height_ratios=[1.4, 1.0], hspace=0.16, wspace=0.24))
for j, (key, title) in enumerate((('mix', 'Shocks of the yardstick size'),
                                  ('pers_05', 'Cost-push shocks with persistence 0.5'))):
    a = ax[0, j]
    a.axhline(2.0, color=MUTED, lw=0.7)
    a.plot(yr, rs[f'{key}|pi_fixed'], color=ORANGE, lw=0.9, label='Share frozen at rest')
    a.plot(yr, rs[f'{key}|pi'], color=BLUE, lw=0.9, label='Rule switching')
    a.set_title(title, color=INK, fontsize=10); a.grid(axis='y', color=GRID, lw=0.6)
    b = ax[1, j]
    b.plot(yr, rs[f'{key}|theta'], color=BLUE, lw=1.4)
    b.axhline(0.5, color=MUTED, lw=0.7, ls=(0, (5, 3))); b.axhline(ts, color=MUTED, lw=0.7, ls=(0, (1, 1.5)))
    b.set_ylim(0, 1); b.grid(axis='y', color=GRID, lw=0.6); b.set_xlabel('Years')
ax[0, 0].set_ylabel('Inflation, percent a year')
ax[1, 0].set_ylabel('Share on the target rule')
ax[0, 1].set_ylim(top=10.5)
ax[0, 1].legend(frameon=False, fontsize=7.5, loc='upper left')
fig.savefig(HERE / 'fig_repeated.pdf', bbox_inches='tight')
fig.savefig(HERE / 'fig_repeated.png', dpi=140, bbox_inches='tight')
print('fig_repeated written')
