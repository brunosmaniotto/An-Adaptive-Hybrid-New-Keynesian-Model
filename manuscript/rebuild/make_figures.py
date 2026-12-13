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


# ---------------------------------------------------------------- time away and the size of shock a rule survives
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

co = pd.read_csv(ROOT / 'output' / 'simulations' / 'section_3' / 'policy_corridor.csv')
cap = float(co.largest_shock_fixed.max())
fig, a = plt.subplots(figsize=(4.6, 2.9))
for kind, color, ls, label in (('cost-push', BLUE, '-', 'Cost-push shock'), ('demand', ORANGE, (0, (4, 2)), 'Demand shock')):
    g = co[co.shock == kind].sort_values('phi_pi')
    inside = g[~g.capped_free]
    a.plot(inside.phi_pi, inside.largest_shock_free, color=color, ls=ls, lw=2.0, marker='o', ms=4)
    a.text(inside.phi_pi.iloc[0] + 0.02, inside.largest_shock_free.iloc[0] + 1.0, label, color=INK, fontsize=8, va='bottom')
first_safe = float(co[co.capped_free].phi_pi.min())
a.axvspan(first_safe, co.phi_pi.max() + 0.05, color=GRID, lw=0)
a.text((first_safe + co.phi_pi.max() + 0.05) / 2, cap / 2, 'No shock up to\n%d points\nbreaks the rule' % cap, color=INK, fontsize=8, ha='center', va='center')
a.set_xlim(-0.05, co.phi_pi.max() + 0.05); a.set_ylim(0, cap)
a.set_xlabel('Response of the interest rate to inflation'); a.set_ylabel('Largest shock survived, points')
a.grid(axis='y', color=GRID, lw=0.6)
fig.savefig(HERE / 'fig_corridor.pdf', bbox_inches='tight')
fig.savefig(HERE / 'fig_corridor.png', dpi=140, bbox_inches='tight')
print('fig_corridor written')
