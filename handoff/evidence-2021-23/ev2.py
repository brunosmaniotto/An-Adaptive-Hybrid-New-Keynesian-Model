import sys, math
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path('/home/user/An-Adaptive-Hybrid-New-Keynesian-Model')
sys.path.insert(0, str(ROOT/'code'/'models'))
from solver import WindowLearner
RAW = ROOT/'data'/'raw'/'survey'
panel = pd.read_csv(RAW/'survey_panel.csv', index_col=0); panel.index = pd.PeriodIndex(panel.index, freq='Q')
cpi = pd.read_csv(RAW/'survey_panel_cpi_full.csv', index_col=0); cpi.index = pd.PeriodIndex(cpi.index, freq='Q')
pi = cpi['pi'].dropna()
print(panel.columns.tolist()); print(cpi.columns.tolist()); print(panel.index[0], panel.index[-1], pi.index[0], pi.index[-1])
EPS, G = 1.0, 2.5
def theta_path(k=3, eta=0.10, target=2.0):
    lr = WindowLearner(k, eta, EPS, target, G/EPS, 1.0/(1.0+math.exp(-G))); lr.seed(pi.iloc[0]); out = {}
    for q, x in pi.iloc[1:].items():
        lr.update(x); out[q+1] = lr.theta
    return pd.Series(out)
th = theta_path()
d = panel.copy(); d['th'] = th
pd.set_option('display.width', 250); pd.set_option('display.max_rows', 400)
print(d.loc['2005Q1':, [c for c in d.columns if c in ('pi_lag','pi_lag4','mich_med','spf_med','th')]].round(2).to_string())

import statsmodels.api as sm
print('\n=== 1. pass-through by state (HAC 4) ===')
def reg(y, X, lab):
    D = pd.concat([y.rename('y'), X], axis=1).dropna()
    m = sm.OLS(D.y, sm.add_constant(D.drop(columns='y'))).fit(cov_type='HAC', cov_kwds={'maxlags':4})
    print(lab, 'n=%d'%len(D), ' '.join('%s=%.2f(t%.1f)'%(k,m.params[k],m.tvalues[k]) for k in m.params.index), 'R2=%.2f'%m.rsquared)
    return m
for lagcol in ('pi_lag','pi_lag4'):
    for s,e in (('1992Q1','2019Q4'),('1992Q1','2026Q4'),('2008Q1','2026Q4'),('1978Q1','2026Q4'),('1992Q1','2024Q4')):
        x = d.loc[s:e]
        gap = x[lagcol]-2
        reg(x.mich_med, pd.DataFrame({'gap':gap,'inter':(1-x.th)*gap}), 'HH  %s %s-%s levels'%(lagcol,s,e))
        reg(x.spf_med, pd.DataFrame({'gap':gap,'inter':(1-x.th)*gap}), 'SPF %s %s-%s levels'%(lagcol,s,e))
print('\n=== split by state, households, slope on gap ===')
for lagcol in ('pi_lag','pi_lag4'):
    for s,e in (('1992Q1','2026Q4'),('1992Q1','2024Q4'),('1978Q1','2026Q4')):
        x = d.loc[s:e]
        for lab,sel in (('th>=.75',x.th>=.75),('.5<=th<.75',(x.th>=.5)&(x.th<.75)),('th<.5',x.th<.5)):
            z = x[sel]
            if len(z)>6: reg(z.mich_med, pd.DataFrame({'gap':z[lagcol]-2}), '%s %s-%s %s'%(lagcol,s,e,lab))

print('\n=== 2. 2021Q1-2023Q4 out of sample, trained 1992Q1-2019Q4 ===')
tr = d.loc['1992Q1':'2019Q4']; te = d.loc['2021Q1':'2023Q4']
def cg(g):
    m, out = pi.iloc[0], {}
    for q, x in pi.iloc[1:].items():
        m = (1-g)*m+g*x; out[q+1]=m
    return pd.Series(out)
def oos(y, xfull, lab):
    a = pd.concat([d[y].rename('y'), xfull.rename('x')],axis=1).dropna()
    A = a.loc['1992Q1':'2019Q4']; B = a.loc['2021Q1':'2023Q4']
    m = sm.OLS(A.y, sm.add_constant(A[['x']])).fit()
    p = m.params['const']+m.params['x']*B.x
    print('%-28s slope %.2f rmse %.2f  peak pred %.2f at %s (actual %.2f at %s)  mean err %.2f'%(lab,m.params['x'],np.sqrt(((B.y-p)**2).mean()),p.max(),p.idxmax(),B.y.max(),B.y.idxmax(),(B.y-p).mean()))
    return B.y-p
for y in ('mich_med','spf_med'):
    print(y)
    B = d.loc['2021Q1':'2023Q4']; A = d.loc['1992Q1':'2019Q4']
    eflat = B[y]-A[y].mean(); print('%-28s rmse %.2f'%('flat (training mean)', np.sqrt((eflat**2).mean())))
    erw = (d[y]-d[y].shift(1)).loc['2021Q1':'2023Q4']; print('%-28s rmse %.2f'%('last survey value', np.sqrt((erw**2).mean())))
    for lagcol in ('pi_lag','pi_lag4'):
        gap = d[lagcol]-2
        e1=oos(y, gap, 'fixed weight '+lagcol)
        e2=oos(y, (1-d.th)*gap, 'switching '+lagcol)
        # literal: bias + theta*2+(1-theta)*lag, bias = training mean error
        lit = d.th*2+(1-d.th)*d[lagcol]
        bias = (A[y]-lit.loc['1992Q1':'2019Q4']).mean()
        el = B[y]-(lit.loc['2021Q1':'2023Q4']+bias)
        print('%-28s bias %.2f rmse %.2f peak pred %.2f at %s'%('literal+bias '+lagcol,bias,np.sqrt((el**2).mean()),(lit.loc['2021Q1':'2023Q4']+bias).max(),(lit.loc['2021Q1':'2023Q4']+bias).idxmax()))
    for g in (0.05,0.1,0.2,0.3):
        oos(y, cg(g), 'constant gain %.2f'%g)
print('\n=== 3. ratio of excess expectation to excess inflation during the episode ===')
base = d.loc['2015Q1':'2019Q4','mich_med'].mean(); print('base', round(base,2))
z = d.loc['2021Q1':'2024Q4']
print(pd.DataFrame({'th':z.th,'exp_excess':z.mich_med-base,'pi4_excess':z.pi_lag4-2,'ratio4':(z.mich_med-base)/(z.pi_lag4-2),'model(1-th)':1-z.th}).round(2).to_string())
