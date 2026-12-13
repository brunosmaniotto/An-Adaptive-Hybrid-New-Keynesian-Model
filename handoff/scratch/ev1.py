import sys, math
import numpy as np, pandas as pd, statsmodels.api as sm
sys.path.insert(0, '/home/user/An-Adaptive-Hybrid-New-Keynesian-Model/code/models')
from solver import WindowLearner
panel = pd.read_csv('/tmp/run/survey/survey_panel.csv', index_col=0); panel.index = pd.PeriodIndex(panel.index, freq='Q')
cpi = pd.read_csv('/tmp/run/survey/survey_panel_cpi_full.csv', index_col=0); cpi.index = pd.PeriodIndex(cpi.index, freq='Q')
pi = cpi['pi'].dropna()
print(pi.index[0], pi.index[-1], panel.index[0], panel.index[-1], panel.mich_med.dropna().index[[0,-1]], panel.spf_med.dropna().index[[0,-1]])
def theta(k=3, eta=.1, eps=1.0, g=2.5, target=2.0):
    L = WindowLearner(k, eta, eps, target, g/eps, 1/(1+math.exp(-g)))
    L.seed(pi.iloc[0]); out = {}
    for q, x in pi.iloc[1:].items():
        L.update(x); out[q+1] = L.theta
    return pd.Series(out)
def cg(gain):
    m = pi.iloc[0]; out = {}
    for q, x in pi.iloc[1:].items():
        m = (1-gain)*m + gain*x; out[q+1] = m
    return pd.Series(out)
def fit(y, X, tr, te):
    d = pd.concat([y, X], axis=1).dropna(); d.columns = ['y'] + list(range(d.shape[1]-1))
    a, b = d.loc[tr[0]:tr[1]], d.loc[te[0]:te[1]]
    m = sm.OLS(a.y, sm.add_constant(a.iloc[:,1:])).fit()
    p = m.predict(sm.add_constant(b.iloc[:,1:], has_constant='add'))
    return m.rsquared, float(np.sqrt(((a.y-m.fittedvalues)**2).mean())), float(np.sqrt(((b.y-p)**2).mean())), m.params.values
for target in (2.0, 2.5, 3.0):
  for lagcol in ('pi_lag', 'pi_lag4'):
    th = theta(target=target)
    gap = panel[lagcol] - target
    for nm, y in (('mich', panel.mich_med), ('spf', panel.spf_med)):
        for tr, te in ((('1978Q1','2007Q4'),('2008Q1','2026Q4')), (('1992Q1','2019Q4'),('2020Q1','2026Q4'))):
            r = {}
            r['fixed'] = fit(y, gap, tr, te)
            r['switch'] = fit(y, (1-th)*gap, tr, te)
            best = min(((fit(y, cg(g), tr, te)[1], g) for g in (0.02,0.03,0.05,0.08,0.1,0.15,0.2,0.3)))
            r['cgain'] = fit(y, cg(best[1]), tr, te)
            r['const'] = fit(y, pd.Series(0.0, index=y.index) + (th*0), tr, te) if False else None
            print(target, lagcol, nm, tr[0], '| ' + ' | '.join(f"{k}: R2 {v[0]:.2f} tr {v[1]:.2f} te {v[2]:.2f}" for k, v in r.items() if v), f"| b_sw {r['switch'][3][1]:.2f} w_fix {r['fixed'][3][1]:.2f} gain {best[1]}")
print('--- persistence by state')
for target in (2.0, 2.5):
    th = theta(target=target)
    d = pd.DataFrame({'pi': pi, 'lag': pi.shift(1), 'th': th}).dropna()
    for s, e in (('1965Q1','2026Q3'), ('1984Q1','2026Q3')):
        x = d.loc[s:e]
        hi, lo = x[x.th >= .5], x[x.th < .5]
        ar = lambda z: sm.OLS(z.pi, sm.add_constant(z.lag)).fit().params['lag']
        X = pd.DataFrame({'lag': x.lag - target, 'int': (1-x.th)*(x.lag - target)})
        m = sm.OLS(x.pi, sm.add_constant(X)).fit(cov_type='HAC', cov_kwds={'maxlags': 4})
        print(target, s, f"n hi {len(hi)} lo {len(lo)} AR hi {ar(hi):.2f} lo {ar(lo):.2f} all {ar(x):.2f} | lag {m.params['lag']:.2f} (t {m.tvalues['lag']:.1f}) int {m.params['int']:.2f} (t {m.tvalues['int']:.1f})")
