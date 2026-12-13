"""Section 7 of the rebuilt paper: what the switching rule does and does not fit.

A. Surveys. The boundedly rational forecast of the model is
       theta_t * target + (1 - theta_t) * lagged inflation,
   with theta_t produced by the learner of the paper (baseline parameters) from
   past inflation alone. Three one-regressor models of the median one-year
   expectation are estimated on a training sample and scored on a test sample:
       fixed weight     a + w (lagged inflation - target)
       switching        a + b (1 - theta_t)(lagged inflation - target)
       constant gain    a + c m_t,  m_t = (1 - g) m_{t-1} + g inflation_{t-1},
                        g chosen on the training sample.
   Surveys: Michigan households and the Survey of Professional Forecasters.
   Samples: train to 2007, test from 2008; train 1992-2019, test from 2020.
   A robustness count repeats the comparison over 54 settings of the window,
   the speed of switching, the target and the lag.

B. Persistence. AR(1) coefficient of quarterly CPI inflation in quarters in
   which the learner puts more, or less, than half of the agents on the target.

Input: data/raw/survey/survey_panel.csv and survey_panel_cpi_full.csv, built by
build_survey_panel.py from the public files fetched by fetch_public_data.sh.
Run from the project root: python code/empirical/survey_test/evidence.py
"""
import sys
import math
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.api as sm

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'code' / 'models'))
from solver import WindowLearner   # noqa: E402

RAW = ROOT / 'data' / 'raw' / 'survey'
panel = pd.read_csv(RAW / 'survey_panel.csv', index_col=0)
panel.index = pd.PeriodIndex(panel.index, freq='Q')
cpi = pd.read_csv(RAW / 'survey_panel_cpi_full.csv', index_col=0)
cpi.index = pd.PeriodIndex(cpi.index, freq='Q')
pi = cpi['pi'].dropna()                      # quarterly CPI inflation, annual rate

EPS, G = 1.0, 2.5                            # (1 point)^2 and gamma * eps, as in the paper
SAMPLES = {'long': (('1978Q1', '2007Q4'), ('2008Q1', '2026Q4')),
           'recent': (('1992Q1', '2019Q4'), ('2020Q1', '2026Q4'))}
SURVEYS = {'households': 'mich_med', 'professionals': 'spf_med'}
GAINS = (0.02, 0.03, 0.05, 0.08, 0.1, 0.15, 0.2, 0.3)


def theta_path(k=3, eta=0.10, target=2.0):
    """Share on the target rule at each date, from inflation through the quarter before."""
    lr = WindowLearner(k, eta, EPS, target, G / EPS, 1.0 / (1.0 + math.exp(-G)))
    lr.seed(pi.iloc[0])
    out = {}
    for q, x in pi.iloc[1:].items():
        lr.update(x)
        out[q + 1] = lr.theta
    return pd.Series(out)


def constant_gain(g):
    m, out = pi.iloc[0], {}
    for q, x in pi.iloc[1:].items():
        m = (1 - g) * m + g * x
        out[q + 1] = m
    return pd.Series(out)


def fit(y, x, train, test):
    d = pd.DataFrame({'y': y, 'x': x}).dropna()
    a, b = d.loc[train[0]:train[1]], d.loc[test[0]:test[1]]
    m = sm.OLS(a.y, sm.add_constant(a[['x']])).fit()
    pred = m.params['const'] + m.params['x'] * b.x
    return dict(coef=m.params['x'], r2=m.rsquared, n_train=len(a), n_test=len(b),
                rmse_train=float(np.sqrt(((a.y - m.fittedvalues) ** 2).mean())),
                rmse_test=float(np.sqrt(((b.y - pred) ** 2).mean())))


def compare(y, lagcol, train, test, k=3, eta=0.10, target=2.0):
    gap = panel[lagcol] - target
    th = theta_path(k, eta, target)
    res = {'fixed weight': fit(y, gap, train, test), 'switching': fit(y, (1 - th) * gap, train, test)}
    g = min(GAINS, key=lambda g: fit(y, constant_gain(g), train, test)['rmse_train'])
    res['constant gain'] = dict(fit(y, constant_gain(g), train, test), gain=g)
    return res


# ---------------------------------------------------------------- A
rows = []
for sname, (train, test) in SAMPLES.items():
    for who, col in SURVEYS.items():
        for model, r in compare(panel[col], 'pi_lag', train, test).items():
            rows.append(dict(sample=sname, survey=who, model=model, **{k: round(v, 3) for k, v in r.items()}))
A = pd.DataFrame(rows)

rows = []
for sname, (train, test) in SAMPLES.items():
    for who, col in SURVEYS.items():
        n = beats_fixed = beats_gain = 0
        for k in (2, 3, 4):
            for eta in (0.05, 0.10, 0.20):
                for target in (2.0, 2.5, 3.0):
                    for lagcol in ('pi_lag', 'pi_lag4'):
                        r = compare(panel[col], lagcol, train, test, k, eta, target)
                        n += 1
                        beats_fixed += r['switching']['rmse_test'] < r['fixed weight']['rmse_test']
                        beats_gain += r['switching']['rmse_test'] < r['constant gain']['rmse_test']
        rows.append(dict(sample=sname, survey=who, settings=n, beats_fixed_weight=int(beats_fixed),
                         beats_constant_gain=int(beats_gain)))
R = pd.DataFrame(rows)

# ---------------------------------------------------------------- B
rows = []
th = theta_path()
d = pd.DataFrame({'pi': pi, 'lag': pi.shift(1), 'th': th}).dropna()
for label, start in (('1965 on', '1965Q1'), ('1984 on', '1984Q1')):
    x = d.loc[start:]
    ar = lambda z: sm.OLS(z.pi, sm.add_constant(z[['lag']])).fit().params['lag']   # noqa: E731
    X = pd.DataFrame({'lag': x.lag - 2.0, 'inter': (1 - x.th) * (x.lag - 2.0)})
    m = sm.OLS(x.pi, sm.add_constant(X)).fit(cov_type='HAC', cov_kwds={'maxlags': 4})
    rows.append(dict(sample=label, quarters_anchored=int((x.th >= 0.5).sum()), quarters_not=int((x.th < 0.5).sum()),
                     ar_anchored=round(ar(x[x.th >= 0.5]), 2), ar_not=round(ar(x[x.th < 0.5]), 2),
                     ar_all=round(ar(x), 2), interaction=round(m.params['inter'], 2),
                     interaction_t=round(m.tvalues['inter'], 1)))
B = pd.DataFrame(rows)

out = ROOT / 'output' / 'empirical' / 'survey_test'
out.mkdir(parents=True, exist_ok=True)
A.to_csv(out / 'evidence_surveys.csv', index=False)
R.to_csv(out / 'evidence_surveys_robustness.csv', index=False)
B.to_csv(out / 'evidence_persistence.csv', index=False)
pd.set_option('display.width', 250)
print(A.to_string(index=False)); print(); print(R.to_string(index=False)); print(); print(B.to_string(index=False))
