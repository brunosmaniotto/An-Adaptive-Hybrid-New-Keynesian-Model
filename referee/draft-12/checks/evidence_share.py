"""What the paper's learner says about US credibility over time (data in the repo). REPO = checkout path."""
import sys, math
import pandas as pd, numpy as np
REPO = sys.argv[1]
sys.path.insert(0, REPO + '/code/models')
from solver import WindowLearner
RAW = REPO + '/data/raw/survey/'
cpi = pd.read_csv(RAW + 'survey_panel_cpi_full.csv', index_col=0); cpi.index = pd.PeriodIndex(cpi.index, freq='Q')
panel = pd.read_csv(RAW + 'survey_panel.csv', index_col=0); panel.index = pd.PeriodIndex(panel.index, freq='Q')
pi = cpi['pi'].dropna()
print('CPI sample', pi.index[0], pi.index[-1], 'panel', panel.index[0], panel.index[-1], list(panel.columns))
def theta(eta=0.1, k=3, target=2.0, eps=1.0):
    lr = WindowLearner(k, eta, eps, target, 2.5/eps, 1/(1+math.exp(-2.5))); lr.seed(pi.iloc[0]); out = {}
    for q, x in pi.iloc[1:].items():
        lr.update(x); out[q+1] = lr.theta
    return pd.Series(out)
th = theta()
for s0, s1 in (('1992Q1','2019Q4'), ('1992Q1','2007Q4'), ('2012Q1','2019Q4'), ('2010Q1','2019Q4'), ('2020Q1','2026Q4')):
    x = th.loc[s0:s1]
    print(f'{s0}-{s1}: mean share {x.mean():.2f}, median {x.median():.2f}, min {x.min():.2f}, max {x.max():.2f}, below .75: {(x<.75).mean():.2f}, below .5: {(x<.5).mean():.2f}; sd CPI {pi.loc[s0:s1].std():.2f}, mean {pi.loc[s0:s1].mean():.2f}, AR1 {pi.loc[s0:s1].autocorr():.2f}')
print('share by year-end, 2005-2026:'); print(th[th.index.quarter==4].loc['2005Q4':].round(2).to_string())
print('share 2019Q4..2024Q4:'); print(th.loc['2019Q4':'2024Q4'].round(2).to_string())
for eps in (1.0, 4.0):
    x = theta(eps=eps).loc['1992Q1':'2019Q4']; print('eps', eps, 'mean share 1992-2019', round(x.mean(),2))
