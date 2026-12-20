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

C. Timing. Pass-through of the last four quarters' excess inflation into the
   household median by the state of the rule, and the quarters 2021-23 forecast
   with everything fixed before 2020.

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

# ---------------------------------------------------------------- C
# Sharper checks of the timing. (i) Pass-through of the last four quarters'
# excess inflation into the household median, by the state of the rule.
# (ii) 2021-23 with everything fixed before 2020.
d = panel.copy()
d['th'] = theta_path()
BINS = (('high', lambda x: x.th >= 0.75), ('middle', lambda x: (x.th >= 0.5) & (x.th < 0.75)),
        ('low', lambda x: x.th < 0.5))
rows = []
for label, (s0, s1) in (('all', ('1978Q1', '2026Q4')), ('post', ('1992Q1', '2026Q4'))):
    x = d.loc[s0:s1].dropna(subset=['mich_med', 'pi_lag4', 'th'])
    for state, sel in BINS:
        z = x[sel(x)]
        m = sm.OLS(z.mich_med, sm.add_constant((z.pi_lag4 - 2.0).rename('gap'))).fit(
            cov_type='HAC', cov_kwds={'maxlags': 4})
        rows.append(dict(sample=label, state=state, quarters=len(z), slope=round(m.params['gap'], 2),
                         t=round(m.tvalues['gap'], 1), before_1986=int((z.index < pd.Period('1986Q1', 'Q')).sum())))
PT = pd.DataFrame(rows)

E = {}
x = d.loc['1992Q1':'2026Q4']
for who, col in SURVEYS.items():                    # interaction with the quarterly lag, both surveys
    X = pd.DataFrame({'gap': x.pi_lag - 2.0, 'inter': (1 - x.th) * (x.pi_lag - 2.0)})
    D = pd.concat([x[col].rename('y'), X], axis=1).dropna()
    m = sm.OLS(D.y, sm.add_constant(D[['gap', 'inter']])).fit(cov_type='HAC', cov_kwds={'maxlags': 4})
    E[f'inter_{who}'] = m.params['inter']; E[f'inter_t_{who}'] = m.tvalues['inter']

TRAIN, EPI = ('1992Q1', '2019Q4'), ('2021Q1', '2023Q4')
rmse = lambda e: float(np.sqrt((e ** 2).mean()))     # noqa: E731
base = d.loc['2015Q1':'2019Q4', 'mich_med'].mean()
E['base'] = base
for tag, q in (('early', '2021Q3'), ('late', '2023Q1')):
    E[f'share_{tag}'] = d.th[q]
    E[f'excess_{tag}'] = d.mich_med[q] - base
    E[f'ratio_{tag}'] = (d.mich_med[q] - base) / (d.pi_lag4[q] - 2.0)
    E[f'weight_{tag}'] = 1 - d.th[q]
ep = d.loc[EPI[0]:EPI[1]]
E['peak_survey'] = ep.mich_med.max()
E['rmse_flat'] = rmse(ep.mich_med - d.loc[TRAIN[0]:TRAIN[1], 'mich_med'].mean())
E['rmse_last'] = rmse((d.mich_med - d.mich_med.shift(1)).loc[EPI[0]:EPI[1]])
E['rmse_last_professionals'] = rmse((d.spf_med - d.spf_med.shift(1)).loc[EPI[0]:EPI[1]])


def fitted(col, xfull):
    D = pd.concat([d[col].rename('y'), xfull.rename('x')], axis=1).dropna()
    a, b_ = D.loc[TRAIN[0]:TRAIN[1]], D.loc[EPI[0]:EPI[1]]
    m = sm.OLS(a.y, sm.add_constant(a[['x']])).fit()
    return rmse(b_.y - m.params['const'] - m.params['x'] * b_.x)


gap = d.pi_lag - 2.0
E['rmse_fixed'] = fitted('mich_med', gap)
E['rmse_switch'] = fitted('mich_med', (1 - d.th) * gap)
E['rmse_switch_professionals'] = fitted('spf_med', (1 - d.th) * gap)
for tag, eta in (('stated', 0.10), ('fast', 0.20)):   # the model's forecast plus the survey's level before 2020
    th = theta_path(eta=eta)
    lit = th * 2.0 + (1 - th) * d.pi_lag
    lit = lit + (d.mich_med - lit).loc[TRAIN[0]:TRAIN[1]].mean()
    E[f'rmse_{tag}'] = rmse((d.mich_med - lit).loc[EPI[0]:EPI[1]])
    E[f'peak_{tag}'] = lit.loc[EPI[0]:EPI[1]].max()

# ---------------------------------------------------------------- D
# 2021-23 quarter by quarter, on the model's own terms. The formula uses last
# quarter's inflation, so the comparison is made quarter by quarter and not on
# inflation over the last year. Two versions of the model's expectation:
#   boundedly rational   theta * 2 + (1 - theta) * last quarter's inflation
#   average              0.35 * professionals + 0.65 * the line above, with the
#                        Survey of Professional Forecasters standing in for the
#                        rational third (the weight is the calibration's)
# Each is shifted by the survey's average distance from it in 1992-2019.
th = theta_path()
br = th * 2.0 + (1 - th) * d.pi_lag
rowsq = []
Q = {}
for tag, lam in (('br', 0.0), ('avg', 0.35)):
    f = lam * d.spf_med + (1 - lam) * br
    for sv in ('mich_med', 'mich_mean'):
        g = f + (d[sv] - f).loc[TRAIN[0]:TRAIN[1]].mean()
        e = (d[sv] - g).loc[EPI[0]:EPI[1]]
        Q[(tag, sv)] = g
        nm = f"{tag}_{sv[5:]}"
        E[f'q_rmse_{nm}'] = rmse(e)
        E[f'q_peak_{nm}'] = g.loc[EPI[0]:EPI[1]].max()
        E[f'q_within_half_{nm}'] = int((e.abs() < 0.5).sum())
        E[f'q_err_onset_{nm}'] = e['2021Q2']
        E[f'q_err_2022Q3_{nm}'] = e['2022Q3']
        E[f'q_worst_{nm}'] = e.abs().max()
E['q_quarters'] = len(d.loc[EPI[0]:EPI[1]])
E['q_peak_survey_mean'] = d.mich_mean.loc[EPI[0]:EPI[1]].max()
for q in d.loc[EPI[0]:EPI[1]].index:
    rowsq.append(dict(quarter=str(q), inflation_last_quarter=d.pi_lag[q], share=th[q],
                      survey_median=d.mich_med[q], model=Q[('br', 'mich_med')][q],
                      model_average=Q[('avg', 'mich_med')][q], professionals=d.spf_med[q]))
QT = pd.DataFrame(rowsq)
# The share that would make the formula match the survey in each quarter, where
# last quarter's inflation is at least a point from the target.
shift = (d.mich_med - br).loc[TRAIN[0]:TRAIN[1]].mean()
E['q_shift'] = shift
imp = ((d.pi_lag + shift - d.mich_med) / (d.pi_lag - 2.0)).where((d.pi_lag - 2.0).abs() >= 1.0)
QT['implied_share'] = [imp[pd.Period(q, 'Q')] for q in QT.quarter]
for q in ('2021Q2', '2021Q3', '2022Q3'):
    E[f'q_implied_{q}'] = imp[q]
for q in ('2019Q4', '2020Q4', '2021Q2', '2021Q3', '2021Q4', '2022Q2', '2022Q4', '2023Q4', '2024Q4'):
    E[f'share_{q}'] = th[q]
E['share_mean_1992_2019'] = th.loc['1992Q1':'2019Q4'].mean()
E['share_mean_2012_2019'] = th.loc['2012Q1':'2019Q4'].mean()
E['share_min_2020_on'] = th.loc['2020Q1':].min()

# The same comparison with a constant share: the formula of the model with the
# share held fixed, shifted in the same way, nothing fitted after 2019. Two
# constants are fixed in advance, the resting share of the calibration and the
# learner's own average for 1992-2019. A grid then gives the constant that fits
# 2021-23 best and the range of constants that fit it better than the rule.
REST = 1.0 / (1.0 + math.exp(-G))


def const_err(c, win, lam=0.0):
    f = lam * d.spf_med + (1 - lam) * (c * 2.0 + (1 - c) * d.pi_lag)
    g = f + (d.mich_med - f).loc[TRAIN[0]:TRAIN[1]].mean()
    return (d.mich_med - g).loc[win[0]:win[1]].dropna()


for tag, c in (('rest', REST), ('mean', E['share_mean_1992_2019'])):
    e = const_err(c, EPI)
    E[f'q_const_{tag}'] = c
    E[f'q_rmse_const_{tag}'] = rmse(e)
    E[f'q_within_half_const_{tag}'] = int((e.abs() < 0.5).sum())
    E[f'q_err_onset_const_{tag}'] = e['2021Q2']
    E[f'q_err_2022Q3_const_{tag}'] = e['2022Q3']
    E[f'q_rmse_const_{tag}_avg'] = rmse(const_err(c, EPI, lam=0.35))       # with professionals for the rational third
    E[f'train_rmse_const_{tag}'] = rmse(const_err(c, TRAIN))
E['train_rmse_rule'] = rmse((d.mich_med - Q[('br', 'mich_med')]).loc[TRAIN[0]:TRAIN[1]].dropna())
grid = [round(0.30 + 0.01 * j, 2) for j in range(71)]
by_c = pd.Series({c: rmse(const_err(c, EPI)) for c in grid})
better = by_c[by_c < E['q_rmse_br_med']]
E['q_const_best'] = by_c.idxmin()
E['q_rmse_const_best'] = by_c.min()
E['q_const_beat_low'], E['q_const_beat_high'] = better.index.min(), better.index.max()
E['q_const_beat_connected'] = float(len(better) == round(100 * (better.index.max() - better.index.min())) + 1)
EP = pd.DataFrame([dict(key=k, value=round(float(v), 3)) for k, v in E.items()])

out = ROOT / 'output' / 'empirical' / 'survey_test'
out.mkdir(parents=True, exist_ok=True)
PT.to_csv(out / 'evidence_passthrough.csv', index=False)
EP.to_csv(out / 'evidence_episode.csv', index=False)
QT.round(3).to_csv(out / 'evidence_quarters.csv', index=False)
A.to_csv(out / 'evidence_surveys.csv', index=False)
R.to_csv(out / 'evidence_surveys_robustness.csv', index=False)
B.to_csv(out / 'evidence_persistence.csv', index=False)
pd.set_option('display.width', 250)
print(A.to_string(index=False)); print(); print(R.to_string(index=False)); print(); print(B.to_string(index=False))
print(); print(PT.to_string(index=False)); print(); print(EP.to_string(index=False)); print(); print(QT.round(2).to_string(index=False))
