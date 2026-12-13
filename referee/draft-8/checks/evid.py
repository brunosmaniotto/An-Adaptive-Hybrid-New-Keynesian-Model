import sys, math
sys.path.insert(0, 'REPO/code/models')
import numpy as np, pandas as pd, statsmodels.api as sm
from solver import WindowLearner
RAW = 'REPO/data/raw/survey/'
panel = pd.read_csv(RAW+'survey_panel.csv', index_col=0); panel.index = pd.PeriodIndex(panel.index, freq='Q')
cpi = pd.read_csv(RAW+'survey_panel_cpi_full.csv', index_col=0); cpi.index = pd.PeriodIndex(cpi.index, freq='Q')
pi = cpi['pi'].dropna()
print(panel.columns.tolist(), panel.index[0], panel.index[-1], 'cpi', pi.index[0], pi.index[-1])
print(panel.loc['2007Q3':'2009Q4', ['mich_med','spf_med','pi_lag','pi_lag4']].round(2).to_string())
EPS, G = 1.0, 2.5
def theta_path(k=3, eta=0.10, target=2.0):
    lr = WindowLearner(k, eta, EPS, target, G/EPS, 1/(1+math.exp(-G))); lr.seed(pi.iloc[0]); out = {}
    for q, x in pi.iloc[1:].items():
        lr.update(x); out[q+1] = lr.theta
    return pd.Series(out)
def cg(g):
    m, out = pi.iloc[0], {}
    for q, x in pi.iloc[1:].items():
        m = (1-g)*m + g*x; out[q+1] = m
    return pd.Series(out)
th = theta_path()
gap = panel['pi_lag'] - 2.0
def dm(e1, e2, h=1, L=4):
    d = e1**2 - e2**2; n = len(d); dbar = d.mean()
    g0 = ((d-dbar)**2).mean(); lr = g0
    for l in range(1, L+1):
        c = ((d[l:]-dbar)*(d[:-l]-dbar)).sum()/n; lr += 2*(1-l/(L+1))*c
    return dbar/np.sqrt(lr/n)
for who, col in (('households','mich_med'), ('professionals','spf_med')):
    for sname, (train, test) in {'long': (('1978Q1','2007Q4'),('2008Q1','2026Q4')), 'recent': (('1992Q1','2019Q4'),('2020Q1','2026Q4'))}.items():
        y = panel[col]
        X = {'fixed': gap, 'switch': (1-th)*gap}
        best = None
        for g in (0.02,0.03,0.05,0.08,0.1,0.15,0.2,0.3):
            d = pd.DataFrame({'y': y, 'x': cg(g)}).dropna().loc[train[0]:train[1]]
            r = sm.OLS(d.y, sm.add_constant(d[['x']])).fit()
            if best is None or r.ssr < best[1]: best = (g, r.ssr)
        X['gain'] = cg(best[0])
        X['fixed4'] = panel['pi_lag4'] - 2.0
        errs = {}; coefs = {}
        for name, x in X.items():
            d = pd.DataFrame({'y': y, 'x': x}).dropna()
            a, b = d.loc[train[0]:train[1]], d.loc[test[0]:test[1]]
            m = sm.OLS(a.y, sm.add_constant(a[['x']])).fit()
            errs[name] = (b.y - m.params['const'] - m.params['x']*b.x); coefs[name] = (round(m.params['const'],2), round(m.params['x'],2))
        d = pd.DataFrame({'y': y, 'x': (1-th)*gap, 'g': gap, 'ylag': y.shift(1)}).dropna()
        a, b = d.loc[train[0]:train[1]], d.loc[test[0]:test[1]]
        errs['const (train mean)'] = b.y - a.y.mean()
        errs['model as stated (2 + regressor)'] = b.y - 2.0 - b.x
        errs['no change in survey'] = b.y - b.ylag
        # threshold alternative: lagged inflation matters only when |gap|>1 (no state)
        thr = lambda z: z.g*(abs(z.g) > 1.0)
        m = sm.OLS(a.y, sm.add_constant(pd.DataFrame({'x': thr(a)}))).fit()
        errs['threshold on gap (no state)'] = b.y - m.params['const'] - m.params['x']*thr(b)
        print(f'\n{who} {sname}: n_test {len(b)}  coefs (const, slope) {coefs}')
        for n, e in errs.items():
            e = e.dropna()
            line = f'  {n:34s} rmse {np.sqrt((e**2).mean()):.2f}'
            if n != 'switch':
                common = pd.concat([errs['switch'], e], axis=1).dropna()
                line += f'   DM (switch vs this), t = {dm(common.iloc[:,0].values, common.iloc[:,1].values):+.2f}'
            print(line)
        # where does the gain come from
        if sname == 'long':
            for lab, (s, e) in {'2008-2009': ('2008Q1','2009Q4'), '2010-2020': ('2010Q1','2020Q4'), '2021-2023': ('2021Q1','2023Q4'), '2024-2026': ('2024Q1','2026Q4')}.items():
                print(f'    {lab}: ' + '  '.join(f'{n} {np.sqrt((errs[n].loc[s:e]**2).mean()):.2f}' for n in ('fixed','switch','gain','fixed4','const (train mean)')))
print('\ntheta path selected dates'); print(th.loc[['1979Q4','1982Q4','1985Q4','1995Q4','2005Q4','2008Q4','2015Q4','2019Q4','2021Q4','2022Q4','2023Q4','2024Q4','2025Q4']].round(2).to_string())
print('share of quarters since 1992 with theta<0.5:', round(float((th.loc['1992Q1':'2019Q4']<0.5).mean()),2), ' mean theta 1992-2019', round(float(th.loc['1992Q1':'2019Q4'].mean()),2), 'min', round(float(th.loc['1992Q1':'2019Q4'].min()),2))

print('\n--- households, long split: fitted values 2020Q3-2025Q2')
y = panel['mich_med']; train = ('1978Q1','2007Q4')
rows = {}
for name, x in (('fixed', gap), ('switch', (1-th)*gap), ('gain', cg(0.3)), ('gain05', cg(0.05))):
    d = pd.DataFrame({'y': y, 'x': x}).dropna(); a = d.loc[train[0]:train[1]]
    m = sm.OLS(a.y, sm.add_constant(a[['x']])).fit(); rows[name] = m.params['const'] + m.params['x']*d.x
out = pd.DataFrame(rows); out['mich'] = y; out['pi_lag'] = panel['pi_lag']; out['theta'] = th
print(out.loc['2020Q3':'2025Q2'].round(2).to_string())
# which gain was chosen
for g in (0.02,0.03,0.05,0.08,0.1,0.15,0.2,0.3):
    d = pd.DataFrame({'y': y, 'x': cg(g)}).dropna().loc[train[0]:train[1]]
    print(g, round(sm.OLS(d.y, sm.add_constant(d[['x']])).fit().ssr,1), end='; ')
print()
print('train mean mich 1978-2007', round(y.loc['1978Q1':'2007Q4'].mean(),2), ' test mean', round(y.loc['2008Q1':].mean(),2))
