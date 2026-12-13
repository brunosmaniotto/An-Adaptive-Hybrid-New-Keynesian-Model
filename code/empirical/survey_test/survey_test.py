"""First-pass survey test of the switching rule.

The model says the boundedly rational one-year forecast is

    f_t = theta_t * target + (1 - theta_t) * lagged inflation,

where theta_t comes from running the learner on past inflation only. So the
pass-through of lagged inflation into survey expectations should be high when
the learner says the backward rule has been winning and low otherwise.

Usage: python survey_test.py <survey_panel.csv> [target] [start] 
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.api as sm

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "code" / "models"))
from solver import WindowLearner, DiscountLearner  # noqa: E402

panel_csv = sys.argv[1]
TARGET = float(sys.argv[2]) if len(sys.argv) > 2 else 2.5
START = sys.argv[3] if len(sys.argv) > 3 else "1992Q1"
EPS_ANN = 1.0   # 6.25e-6 in quarterly decimals = 1 (annualized pp)^2

panel = pd.read_csv(panel_csv, index_col=0)
panel.index = pd.PeriodIndex(panel.index, freq="Q")
cpi = pd.read_csv(panel_csv.replace(".csv", "_cpi_full.csv"), index_col=0)
cpi.index = pd.PeriodIndex(cpi.index, freq="Q")
pi = cpi["pi"].dropna()


def theta_path(k=3, eta=0.10, eps=EPS_ANN, g=None, delta=None, target=TARGET, theta0=0.5):
    """Share on the target rule at each survey date, from past inflation only.

    theta[t] is the learner's state after seeing inflation through t-1.
    """
    gamma = None if g is None else g / eps
    L = (WindowLearner(k, eta, eps, target, gamma, theta0) if delta is None
         else DiscountLearner(delta, eta, eps, target, gamma, theta0))
    L.seed(pi.iloc[0])
    out = {}
    for q, x in pi.iloc[1:].items():
        L.update(x)
        out[q + 1] = L.theta
    return pd.Series(out)


def ols(y, X, lags=4):
    X = sm.add_constant(X)
    d = pd.concat([y, X], axis=1).dropna()
    return sm.OLS(d.iloc[:, 0], d.iloc[:, 1:]).fit(cov_type="HAC", cov_kwds={"maxlags": lags})


def report(name, y, lag, th, start=START, end=None):
    d = pd.DataFrame({"f": y, "gap": lag - TARGET, "th": th}).dropna()
    d = d.loc[start:end] if end else d.loc[start:]
    d["sw"] = (1 - d.th) * d.gap
    m1 = ols(d.f, d[["gap"]])
    m2 = ols(d.f, d[["sw"]])
    m3 = ols(d.f, d[["gap", "sw"]])
    print(f"{name:34s} n={len(d):3d} | fixed weight: w={m1.params['gap']:.3f} R2={m1.rsquared:.3f}"
          f" | switching only: b={m2.params['sw']:.3f} R2={m2.rsquared:.3f}"
          f" | both: w={m3.params['gap']:.3f} (t={m3.tvalues['gap']:.1f}) b={m3.params['sw']:.3f} (t={m3.tvalues['sw']:.1f}) R2={m3.rsquared:.3f}")
    return d, m1, m2, m3


print(f"target {TARGET}, sample from {START}")
th_hard = theta_path()
th_logit = theta_path(g=2.5)
th_disc = theta_path(delta=0.8)
print("model credibility (hard, baseline k=3 eta=.1), selected dates:")
print(pd.DataFrame({"pi_lag": panel.pi_lag, "pi_lag4": panel.pi_lag4, "hard": th_hard, "logit": th_logit,
                    "disc.8": th_disc, "spf": panel.spf_med, "mich": panel.mich_med}).loc[
    ["1982Q1", "1986Q1", "1991Q1", "1996Q1", "2004Q1", "2008Q4", "2009Q3", "2012Q1", "2015Q3", "2019Q4",
     "2021Q2", "2021Q4", "2022Q2", "2022Q4", "2023Q2", "2023Q4", "2024Q2", "2024Q4", "2025Q2", "2025Q4",
     "2026Q2", "2026Q4"]].round(2).to_string())
print(f"share of quarters since {START} with theta < 0.5: hard {(th_hard.loc[START:] < .5).mean():.2f}, logit {(th_logit.loc[START:] < .5).mean():.2f}")

for lab, lagcol in (("lag = last quarter", "pi_lag"), ("lag = last four quarters", "pi_lag4")):
    print(f"--- {lab}")
    for nm, y in (("SPF median 1y", panel.spf_med), ("Michigan median 1y", panel.mich_med)):
        for tl, th in (("hard", th_hard), ("logit", th_logit), ("discount .8", th_disc)):
            report(f"{nm}, {tl}", y, panel[lagcol], th)
