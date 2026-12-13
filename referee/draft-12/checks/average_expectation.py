"""The paper's test uses only the boundedly rational group's forecast. The model's average expectation also has the rational third.
Proxy for the rational forecast: SPF median one-year CPI forecast (in the repo's panel). REPO = checkout path."""
import sys, math
import numpy as np, pandas as pd
REPO = sys.argv[1]
sys.path.insert(0, REPO + '/code/models')
from solver import WindowLearner
RAW = REPO + '/data/raw/survey/'
d = pd.read_csv(RAW + 'survey_panel.csv', index_col=0); d.index = pd.PeriodIndex(d.index, freq='Q')
cpi = pd.read_csv(RAW + 'survey_panel_cpi_full.csv', index_col=0); cpi.index = pd.PeriodIndex(cpi.index, freq='Q')
pi = cpi['pi'].dropna()
lr = WindowLearner(3, 0.10, 1.0, 2.0, 2.5, 1/(1+math.exp(-2.5))); lr.seed(pi.iloc[0]); th = {}
for q, x in pi.iloc[1:].items():
    lr.update(x); th[q+1] = lr.theta
th = pd.Series(th)
TRAIN, EPI = ('1992Q1', '2019Q4'), ('2021Q1', '2023Q4')
rmse = lambda e: float(np.sqrt((e.dropna()**2).mean()))
br = th*2.0 + (1-th)*d.pi_lag
rows = []
for lam in (0.0, 0.2, 0.35, 0.5, 0.65, 1.0):
    f = lam*d.spf_med + (1-lam)*br
    for tgt in ('mich_med', 'mich_mean'):
        g = f + (d[tgt]-f).loc[TRAIN[0]:TRAIN[1]].mean()
        e = d[tgt]-g
        rows.append(dict(rational_share=lam, survey=tgt[5:], rmse_2021_23=round(rmse(e.loc[EPI[0]:EPI[1]]), 2), rmse_1992_2019=round(rmse(e.loc[TRAIN[0]:TRAIN[1]]), 2),
                         peak_model=round(g.loc[EPI[0]:EPI[1]].max(), 1), peak_survey=round(d[tgt].loc[EPI[0]:EPI[1]].max(), 1),
                         err_2021Q2=round(e['2021Q2'], 2), err_2022Q3=round(e['2022Q3'], 2)))
pd.set_option('display.width', 250); print(pd.DataFrame(rows).to_string(index=False))
print('survey last value, 2021-23:', round(rmse((d.mich_med-d.mich_med.shift(1)).loc[EPI[0]:EPI[1]]), 2), ' professionals alone are the row with rational share 1')
