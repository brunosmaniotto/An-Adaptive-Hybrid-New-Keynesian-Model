exec(open('/tmp/run/scripts/ev2.py').read().split("print(panel.columns")[0])
import statsmodels.api as sm
EPS, G = 1.0, 2.5
def theta_path(k=3, eta=0.10, target=2.0, eps=1.0):
    lr = WindowLearner(k, eta, eps, target, G/eps, 1.0/(1.0+math.exp(-G))); lr.seed(pi.iloc[0]); out = {}
    for q, x in pi.iloc[1:].items():
        lr.update(x); out[q+1] = lr.theta
    return pd.Series(out)
d = panel.copy()
rm = lambda e: float(np.sqrt((e**2).mean()))
print('literal model with level shift from 1992-2019; RMSE by window; households then professionals')
print('%4s %2s %4s | %s | %s'%('eta','k','eps','HH: 92-19  08-20  21-23  24-26  peak(21-23) minth', 'SPF: 92-19 21-23'))
for eps in (1.0, 4.0):
  for k in (1,2,3):
    for eta in (0.1,0.2,0.3,0.5,1.0):
        th = theta_path(k,eta,2.0,eps)
        for lagcol in ('pi_lag',):
            lit = th*2+(1-th)*d[lagcol]
            out=[]
            for y in ('mich_med','spf_med'):
                bias = (d[y]-lit).loc['1992Q1':'2019Q4'].mean()
                e = d[y]-lit-bias
                out.append((rm(e.loc['1992Q1':'2019Q4']), rm(e.loc['2008Q1':'2020Q4']), rm(e.loc['2021Q1':'2023Q4']), rm(e.loc['2024Q1':'2026Q4']), (lit+bias).loc['2021Q1':'2023Q4'].max()))
            print('%4.1f %2d %4.1f | %5.2f %5.2f %5.2f %5.2f  %5.2f  %4.2f | %5.2f %5.2f'%(eta,k,eps,*out[0], th.loc['2021Q1':'2024Q4'].min(), out[1][0], out[1][2]))
print('benchmarks HH: flat(92-19 mean) ', [round(rm((d.mich_med-d.mich_med.loc['1992Q1':'2019Q4'].mean()).loc[a:b]),2) for a,b in (('1992Q1','2019Q4'),('2008Q1','2020Q4'),('2021Q1','2023Q4'),('2024Q1','2026Q4'))])
print('benchmarks HH: last value        ', [round(rm((d.mich_med-d.mich_med.shift(1)).loc[a:b]),2) for a,b in (('1992Q1','2019Q4'),('2008Q1','2020Q4'),('2021Q1','2023Q4'),('2024Q1','2026Q4'))])
print('benchmarks SPF: flat, last value 21-23', round(rm((d.spf_med-d.spf_med.loc['1992Q1':'2019Q4'].mean()).loc['2021Q1':'2023Q4']),2), round(rm((d.spf_med-d.spf_med.shift(1)).loc['2021Q1':'2023Q4']),2))
