"""The learning rule as a filter on actual inflation in twelve countries.

No model is solved here. Each quarter the learner ranks four forecasting rules
by their errors over the last k quarters and shifts a fraction eta of agents to
the winner, exactly as in the model:

    target      the inflation target (or reference rate) of the country
    experience  a slow average of past inflation, gain g per quarter
    last        last quarter's inflation
    trend       last quarter's inflation plus its latest change

Output per country: rule shares over time, and the accuracy of the
share-weighted forecast against each single rule, one quarter ahead.

Usage: python gear_filter.py <dir with bis_XX.csv> <out_dir>
Inflation is the annualized quarterly change of the quarter-average CPI (BIS
long consumer price series).
"""
import sys
import numpy as np
import pandas as pd

src, out = sys.argv[1], sys.argv[2]
TARGET = {"US": 2.0, "JP": 2.0, "DE": 2.0, "GB": 2.0, "IT": 2.0, "KR": 2.0, "IL": 2.0,
          "CL": 3.0, "MX": 3.0, "BR": 4.0, "TR": 5.0, "AR": 5.0}
RULES = ["target", "experience", "last", "trend"]


def quarterly_inflation(cc):
    d = pd.read_csv(f"{src}/bis_{cc}.csv", usecols=["TIME_PERIOD", "OBS_VALUE"])
    idx = pd.PeriodIndex(d["TIME_PERIOD"], freq="M")
    q = pd.Series(d["OBS_VALUE"].astype(float).values, index=idx).groupby(idx.asfreq("Q")).mean()
    return (400 * np.log(q / q.shift(1))).dropna()      # log points, annualized


def run_filter(pi, target, k=3, eta=0.10, eps=1.0, gain=0.03, delta=None):
    """Shares and forecasts. eps is the cost of each non-target rule in
    (annualized points)^2 per quarter of the window; delta switches the
    ranking to discounted losses."""
    x = pi.values
    n = len(x)
    m = np.empty(n); m[0] = x[0]
    for t in range(1, n):
        m[t] = (1 - gain) * m[t - 1] + gain * x[t - 1]       # uses data to t-1
    f = np.full((n, 4), np.nan)
    f[:, 0] = target
    f[1:, 1] = m[1:]
    f[1:, 2] = x[:-1]
    f[2:, 3] = 2 * x[1:-1] - x[:-2]
    err = (f - x[:, None]) ** 2
    sh = np.zeros((n, 4)); cur = np.array([0.25] * 4)
    cost = np.array([0.0, eps, eps, 2 * eps])
    disc = np.zeros(4)
    for t in range(n):
        sh[t] = cur                                            # shares used for the forecast of t
        if t >= 2:
            if delta is None:
                L = np.nansum(err[max(2, t - k + 1):t + 1], axis=0) / k
            else:
                disc = delta * disc + (1 - delta) * err[t]
                L = disc
            win = int(np.argmin(L + cost))
            p = np.zeros(4); p[win] = 1.0
            cur = (1 - eta) * cur + eta * p
    fc = np.nansum(sh * np.where(np.isnan(f), 0, f), axis=1) / np.sum(sh * ~np.isnan(f), axis=1)
    S = pd.DataFrame(sh, index=pi.index, columns=RULES)
    F = pd.DataFrame(f, index=pi.index, columns=RULES); F["switching"] = fc
    F["equal"] = F[RULES].mean(axis=1)
    return S, F


if __name__ == "__main__":
    rows, shares_all = [], {}
    for cc, tg in TARGET.items():
        pi = quarterly_inflation(cc)
        S, F = run_filter(pi, tg)
        Sd, _ = run_filter(pi, tg, delta=0.95)
        shares_all[cc] = S
        S.to_csv(f"{out}/shares_{cc}.csv")
        for lab, sl in (("1995-2026", slice("1995Q1", None)), ("2010-2026", slice("2010Q1", None))):
            e = F.loc[sl].sub(pi.loc[sl], axis=0).iloc[3:]
            rm = np.sqrt((e ** 2).mean())
            rows.append(dict(country=cc, sample=lab, n=len(e), **{c: round(rm[c] / rm["last"], 3) for c in ["target", "experience", "trend", "equal", "switching"]},
                             rmse_last=round(rm["last"], 2)))
        dec = S.loc["1980Q1":].groupby((S.loc["1980Q1":].index.year // 10) * 10).mean().round(2)
        print(cc, "mean shares by decade (target/experience/last/trend):",
              "; ".join(f"{d}s " + "/".join(f"{v:.2f}" for v in r.values) for d, r in dec.iterrows()))
        first = lambda X: next((str(q) for q in X.loc["1985Q1":].index if X.loc[q:].iloc[:8]["target"].min() > 0.5), "never")
        print(f"   target share stays above one half for two years from: window {first(S)}, discounted .95 {first(Sd)}")
    R = pd.DataFrame(rows)
    R.to_csv(f"{out}/forecast_accuracy.csv", index=False)
    print("\nOne-quarter-ahead RMSE relative to the last-inflation rule (below 1 is better):")
    print(R.to_string(index=False))
    for lab in ("1995-2026", "2010-2026"):
        x = R[R["sample"] == lab]
        print(f"{lab}: switching beats last-inflation in {(x.switching < 1).sum()} of {len(x)} countries, beats equal weights in {(x.switching < x.equal).sum()}, is the best of all six in {(x[['target','experience','trend','equal','switching']].assign(last=1.0).idxmin(axis=1) == 'switching').sum()}; median relative RMSE {x.switching.median():.3f}")
