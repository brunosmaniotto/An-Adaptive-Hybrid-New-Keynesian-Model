"""c09. Section 7, 2021 to 2023: what does switching add over a constant share?

The paper sets the switching rule (RMSE 0.74 against the household median) beside
a constant, two regressions estimated through 2019, and the survey's own lag.
It does not set it beside the benchmark that the rest of the paper uses to
isolate switching: the same formula with the share held fixed ("nobody
switches"), treated in the same way (nothing fitted, same level shift).

This script reads the same data files and computes, for 2021Q1 to 2023Q4:
 - the paper's rule (to confirm 0.74, 8 of 12 quarters);
 - the formula with a constant share, for a grid of shares, same shift procedure;
 - the same with the level shift removed (the shift is a fitted constant);
 - the rule on the 12 quarters before the episode, and from 1992 to 2019.

Run from the project root:  python referee/draft-15/checks/c09_evidence.py
"""
import sys
import math
from pathlib import Path
import numpy as np
import pandas as pd
ROOT = Path(__file__).resolve().parents[3]
RAW = ROOT / 'data' / 'raw' / 'survey'
panel = pd.read_csv(RAW / 'survey_panel.csv', index_col=0)
panel.index = pd.PeriodIndex(panel.index, freq='Q')
cpi = pd.read_csv(RAW / 'survey_panel_cpi_full.csv', index_col=0)
cpi.index = pd.PeriodIndex(cpi.index, freq='Q')
pi = cpi['pi'].dropna()


def theta_path(k=3, eta=0.10, eps=1.0, ge=2.5, target=2.0):
    """Own implementation of the learner on the data (not the authors' class)."""
    th = 1.0 / (1.0 + math.exp(-ge))
    gamma = ge / eps
    v = pi.values
    out = {}
    for j in range(1, len(v)):
        lo = max(0, j - k + 1)
        LT = sum((v[s] - target) ** 2 for s in range(lo, j + 1))
        LL = sum((v[s] - v[s - 1]) ** 2 for s in range(max(1, lo), j + 1))
        p = 1.0 / (1.0 + math.exp(max(-50, min(50, gamma * (LT - LL - eps)))))
        th = (1 - eta) * th + eta * p
        out[pi.index[j] + 1] = th
    return pd.Series(out)


d = panel.copy()
th = theta_path()
d['th'] = th
TRAIN, EPI = ('1992Q1', '2019Q4'), ('2021Q1', '2023Q4')
rmse = lambda e: float(np.sqrt((e ** 2).mean()))


def score(share, shift=True, col='mich_med', epi=EPI):
    f = share * 2.0 + (1 - share) * d.pi_lag
    s = (d[col] - f).loc[TRAIN[0]:TRAIN[1]].mean() if shift else 0.0
    e = (d[col] - f - s).loc[epi[0]:epi[1]]
    return rmse(e), int((e.abs() < 0.5).sum()), s, e


r, n, s, e = score(d.th)
print(f"paper's rule: RMSE {r:.2f}, within half a point in {n} of {len(e)}, shift {s:.2f}, "
      f"error 2021Q2 {e['2021Q2']:+.2f}, 2022Q3 {e['2022Q3']:+.2f}")
print(f"share in the data: 2020Q4 {d.th['2020Q4']:.2f}, 2021Q2 {d.th['2021Q2']:.2f}, 2022Q4 {d.th['2022Q4']:.2f}; mean 1992-2019 {d.th.loc[TRAIN[0]:TRAIN[1]].mean():.2f}")
print("\nconstant share, same treatment (level shift from 1992-2019):")
for c in (0.92, 0.85, 0.80, 0.75, 0.70, 0.65, 0.60, 0.55, 0.50, 0.40):
    r, n, s, e = score(pd.Series(c, index=d.index))
    print(f"  share {c:.2f}: RMSE {r:.2f}, within half a point in {n} of {len(e)}, shift {s:.2f}, 2021Q2 {e['2021Q2']:+.2f}, 2022Q3 {e['2022Q3']:+.2f}")
print("\nwithout the level shift:")
r, n, s, e = score(d.th, shift=False)
print(f"  paper's rule: RMSE {r:.2f}, within half a point in {n} of {len(e)}")
for c in (0.92, 0.70, 0.60):
    r, n, s, e = score(pd.Series(c, index=d.index), shift=False)
    print(f"  share {c:.2f}: RMSE {r:.2f}, within half a point in {n} of {len(e)}")
print("\nthe survey's own lag:", round(rmse((d.mich_med - d.mich_med.shift(1)).loc[EPI[0]:EPI[1]]), 2))
print("\nthe rule and the constant-share formula in other windows (RMSE against the household median, shift as above):")
for epi in (('1992Q1', '2019Q4'), ('2008Q1', '2010Q4'), ('2018Q1', '2020Q4'), ('2024Q1', '2026Q3')):
    a = score(d.th, epi=epi)[0]
    b = score(pd.Series(0.70, index=d.index), epi=epi)[0]
    c = score(pd.Series(0.92, index=d.index), epi=epi)[0]
    lag = rmse((d.mich_med - d.mich_med.shift(1)).loc[epi[0]:epi[1]])
    print(f"  {epi[0]}-{epi[1]}: rule {a:.2f}, constant 0.70 {b:.2f}, constant 0.92 {c:.2f}, survey's lag {lag:.2f}")
