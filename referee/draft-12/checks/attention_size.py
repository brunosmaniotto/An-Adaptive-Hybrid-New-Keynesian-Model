"""Does a reconsideration rate that rises with the size of the miss repair the timing of 2021-23?
Nothing is fitted: level shift from 1992-2019 as in the paper's evidence.py. REPO = checkout path."""
import sys, math
import numpy as np, pandas as pd
REPO = sys.argv[1]
RAW = REPO + '/data/raw/survey/'
panel = pd.read_csv(RAW + 'survey_panel.csv', index_col=0); panel.index = pd.PeriodIndex(panel.index, freq='Q')
cpi = pd.read_csv(RAW + 'survey_panel_cpi_full.csv', index_col=0); cpi.index = pd.PeriodIndex(cpi.index, freq='Q')
pi = cpi['pi'].dropna()
EPS, G, K, TARGET = 1.0, 2.5, 3, 2.0

def theta_path(rate):
    """rate(hist) -> share reconsidering this quarter, given inflation history up to now (list)."""
    th = 1/(1+math.exp(-G)); h = [pi.iloc[0]]; out = {}
    for q, x in pi.iloc[1:].items():
        h.append(x)
        w = h[-K:]; LT = sum((v-TARGET)**2 for v in w)
        LL = sum((h[-j-1]-h[-j-2])**2 for j in range(min(K, len(h)-1)))
        p = 1/(1+math.exp(max(-50, min(50, G*(LT-LL-EPS)))))
        eta = rate(h)
        th = (1-eta)*th + eta*p
        out[q+1] = th
    return pd.Series(out)

def last4(h): return float(np.mean(h[-4:]))
RATES = {
 'baseline, a tenth': lambda h: 0.10,
 'a fifth (paper\'s fast case)': lambda h: 0.20,
 'doubles above 4 percent (Pfauti)': lambda h: 0.20 if last4(h) > 4.0 else 0.10,
 'scales with squared miss / attention cost': lambda h: min(1.0, 0.10*max(1.0, np.mean([(v-TARGET)**2 for v in h[-K:]])/EPS)),
}
d = panel.copy()
TRAIN, EPI = ('1992Q1', '2019Q4'), ('2021Q1', '2023Q4')
rmse = lambda e: float(np.sqrt((e.dropna()**2).mean()))
print('benchmarks 2021-23: survey last value', round(rmse((d.mich_med - d.mich_med.shift(1)).loc[EPI[0]:EPI[1]]), 2),
      '| flat at 1992-2019 mean', round(rmse(d.mich_med.loc[EPI[0]:EPI[1]] - d.mich_med.loc[TRAIN[0]:TRAIN[1]].mean()), 2),
      '| survey peak', round(d.mich_med.loc[EPI[0]:EPI[1]].max(), 2), 'in', d.mich_med.loc[EPI[0]:EPI[1]].idxmax())
rows = []
for name, rate in RATES.items():
    th = theta_path(rate)
    for lagname, lag in (('last quarter', d.pi_lag), ('last four quarters', d.pi_lag4)):
        for tgt in ('mich_med', 'mich_mean'):
            f = th*TARGET + (1-th)*lag
            f = f + (d[tgt] - f).loc[TRAIN[0]:TRAIN[1]].mean()
            e = (d[tgt] - f)
            # the model's median: the target while target-rule users are a majority of all agents (0.65 * share > 0.5)
            rows.append(dict(rate=name, rival_rule_uses=lagname, survey=tgt.replace('mich_', ''),
                             rmse_2021_23=round(rmse(e.loc[EPI[0]:EPI[1]]), 2), rmse_1992_2019=round(rmse(e.loc[TRAIN[0]:TRAIN[1]]), 2),
                             peak_model=round(f.loc[EPI[0]:EPI[1]].max(), 1), peak_survey=round(d[tgt].loc[EPI[0]:EPI[1]].max(), 1),
                             share_2021Q3=round(th['2021Q3'], 2), share_2022Q2=round(th['2022Q2'], 2), share_2023Q4=round(th['2023Q4'], 2),
                             share_mean_1992_2019=round(th.loc[TRAIN[0]:TRAIN[1]].mean(), 2)))
R = pd.DataFrame(rows)
pd.set_option('display.width', 250)
print(R.to_string(index=False))
# quarter by quarter, the most promising variant against the survey
th = theta_path(RATES['scales with squared miss / attention cost'])
f = th*TARGET + (1-th)*d.pi_lag4; f = f + (d.mich_med - f).loc[TRAIN[0]:TRAIN[1]].mean()
th0 = theta_path(RATES['baseline, a tenth']); f0 = th0*TARGET + (1-th0)*d.pi_lag; f0 = f0 + (d.mich_med - f0).loc[TRAIN[0]:TRAIN[1]].mean()
print(pd.DataFrame({'survey': d.mich_med, 'paper': f0.round(2), 'size-dependent, 4q': f.round(2), 'share paper': th0.round(2), 'share size-dep': th.round(2), 'cpi 4q': d.pi_lag4.round(1)}).loc['2020Q4':'2024Q4'].to_string())
