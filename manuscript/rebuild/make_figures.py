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
