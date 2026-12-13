"""Forecast race: the switching rule against standard inflation benchmarks.

Pseudo out-of-sample, fixed parameters, twelve countries, horizons of one
quarter (next quarter's inflation) and four quarters (average inflation over
the next four quarters). Every forecast made at t uses inflation through t.

Rules ranked by the learner: target, experience (slow average), recent
inflation, trend. "Recent" is last quarter's inflation in the paper's version
and the four-quarter average in the 'ao' version. Rules are ranked on their
errors at the forecast horizon, over the last k realized errors, and a fraction
eta of the weight moves to the winner (ties to the simpler rule via eps).

Benchmarks: last quarter (RW), four-quarter average (Atkeson-Ohanian),
constant-gain learning with gains 0.05/0.15/0.30, equal weights over the four
rules, and inverse mean-squared-error weights over a rolling window.

Usage: python forecast_race.py <dir with bis_XX.csv> <out_dir>
"""
import sys
import itertools
import numpy as np
import pandas as pd
from gear_filter import quarterly_inflation, TARGET   # noqa: F401

out = sys.argv[2]


def rule_forecasts(x, target, gain=0.03, recent="last"):
    n = len(x)
    m = np.empty(n); m[0] = x[0]
    for t in range(1, n):
        m[t] = (1 - gain) * m[t - 1] + gain * x[t]             # uses data through t
    ao = pd.Series(x).rolling(4).mean().values
    last = x.copy()
    rec = last if recent == "last" else ao
    trend = np.full(n, np.nan); trend[1:] = 2 * x[1:] - x[:-1]
    return np.column_stack([np.full(n, target), m, rec, trend]), last, ao


def realized(x, h):
    n = len(x); y = np.full(n, np.nan)
    for t in range(n - h):
        y[t] = x[t + 1:t + 1 + h].mean()
    return y


def switching(F, y, h, k=3, eta=0.10, eps=1.0):
    """Share-weighted forecast. The error of the forecast made at s is known at s+h."""
    n, J = F.shape
    err = (F - y[:, None]) ** 2
    cost = np.array([0.0, eps, eps, 2 * eps])
    w = np.full(J, 1.0 / J); fc = np.full(n, np.nan); W = np.zeros((n, J))
    for t in range(n):
        known = err[max(0, t - h - k + 1):t - h + 1] if t - h >= 0 else err[:0]
        known = known[~np.isnan(known).any(axis=1)]
        if len(known) >= 1:
            L = known.mean(axis=0) + cost
            p = np.zeros(J); p[int(np.argmin(L))] = 1.0
            w = (1 - eta) * w + eta * p
        ok = ~np.isnan(F[t])
        fc[t] = np.sum(w[ok] * F[t, ok]) / np.sum(w[ok]); W[t] = w
    return fc, W


def inverse_mse(F, y, h, window=8):
    n, J = F.shape; err = (F - y[:, None]) ** 2; fc = np.full(n, np.nan)
    for t in range(n):
        known = err[max(0, t - h - window + 1):t - h + 1] if t - h >= 0 else err[:0]
        known = known[~np.isnan(known).any(axis=1)]
        ok = ~np.isnan(F[t])
        if len(known) >= 2:
            w = 1.0 / np.maximum(known.mean(axis=0), 1e-8)
        else:
            w = np.ones(J)
        fc[t] = np.sum(w[ok] * F[t, ok]) / np.sum(w[ok])
    return fc


def race(cc, h, recent="last", k=3, eta=0.10, eps=1.0, target_shift=0.0):
    pi = quarterly_inflation(cc); x = pi.values
    F, last, ao = rule_forecasts(x, TARGET[cc] + target_shift, recent=recent)
    y = realized(x, h)
    sw, _ = switching(F, y, h, k, eta, eps)
    d = {"rw": last, "ao": ao, "target": F[:, 0], "experience": F[:, 1], "trend": F[:, 3],
         "equal": np.nanmean(F, axis=1), "inv_mse": inverse_mse(F, y, h), "switching": sw}
    for g in (0.05, 0.15, 0.30):
        d[f"cg{g}"] = pd.Series(x).ewm(alpha=g, adjust=False).mean().values
    D = pd.DataFrame(d, index=pi.index)
    return D, pd.Series(y, index=pi.index)


def score(samples=(("1995Q1", None), ("2010Q1", None)), **kw):
    rows = []
    for cc in TARGET:
        for h in (1, 4):
            D, y = race(cc, h, **kw)
            for a, b in samples:
                e = D.loc[a:b].sub(y.loc[a:b], axis=0).dropna()
                rm = np.sqrt((e ** 2).mean())
                rows.append(dict(country=cc, h=h, sample=a[:4], **(rm / rm["ao"]).round(3).to_dict()))
    return pd.DataFrame(rows)


def summarize(R, label):
    comp = ["rw", "ao", "target", "experience", "trend", "equal", "inv_mse", "cg0.05", "cg0.15", "cg0.3"]
    for (h, s), x in R.groupby(["h", "sample"]):
        best_other = x[comp].min(axis=1)
        print(f"  {label} h={h} from {s}: median rel. RMSE vs AO {x.switching.median():.3f} | beats AO {(x.switching < 1).sum():2d}/12, RW {(x.switching < x.rw).sum():2d}, equal {(x.switching < x.equal).sum():2d}, "
              f"inv-MSE {(x.switching < x.inv_mse).sum():2d}, CG.15 {(x.switching < x['cg0.15']).sum():2d}, every benchmark {(x.switching < best_other).sum():2d} | median inv-MSE {x.inv_mse.median():.3f} CG.15 {x['cg0.15'].median():.3f} RW {x.rw.median():.3f}")


if __name__ == "__main__":
    for recent in ("last", "ao"):
        R = score(recent=recent)
        R.to_csv(f"{out}/forecast_race_{recent}.csv", index=False)
        summarize(R, f"baseline rules, recent={recent:4s}")
    print("country detail, recent=ao, from 1995 (RMSE relative to the four-quarter average):")
    R = score(recent="ao")
    print(R[R["sample"] == "1995"][["country", "h", "rw", "target", "experience", "equal", "inv_mse", "cg0.15", "switching"]].to_string(index=False))
    print("sensitivity (recent=ao): median relative RMSE of switching over countries, samples pooled")
    for k, eta, eps in itertools.product((3, 8), (0.1, 0.3, 1.0), (0.0, 1.0, 4.0)):
        R = score(recent="ao", k=k, eta=eta, eps=eps)
        print(f"  k={k} eta={eta} eps={eps}: h=1 {R[R.h == 1].switching.median():.3f} (beats AO in {(R[R.h == 1].switching < 1).mean():.0%} of cases)  h=4 {R[R.h == 4].switching.median():.3f} ({(R[R.h == 4].switching < 1).mean():.0%})")
    for sh in (-1.0, 1.0):
        R = score(recent="ao", target_shift=sh)
        print(f"  targets shifted by {sh:+.0f} point: h=1 {R[R.h == 1].switching.median():.3f} ({(R[R.h == 1].switching < 1).mean():.0%})  h=4 {R[R.h == 4].switching.median():.3f} ({(R[R.h == 4].switching < 1).mean():.0%})")
