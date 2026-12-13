"""Cross-section test on the Michigan response distribution.

The model says that at each date a share theta_t of boundedly rational agents
expects the target and 1 - theta_t expects recent inflation. So the published
distribution of household answers (eight bins, monthly, averaged by quarter)
should look like a two-point mixture whose weights move with theta_t, where
theta_t is computed from past inflation only.

Predicted bin shares: theta_t N(target + c, s^2) + (1 - theta_t) N(lag_t + c, s^2)
integrated over the survey's bins, with a common bias c and spread s, plus a
bin-specific constant that absorbs heaping at 0, 5 and 10. c, s and the
constants are fitted on the training sample only. Competing models differ only
in theta_t:

    switching   theta_t from the learner (baseline parameters, no tuning)
    fixed       one constant theta, fitted on the training sample
    target      theta = 1 (everyone anchored)
    backward    theta = 0 (everyone on recent inflation)

Usage: python cross_section_test.py <survey_panel.csv> [target]
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import norm
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "code" / "models"))
from solver import WindowLearner  # noqa: E402

panel_csv = sys.argv[1]
TARGET = float(sys.argv[2]) if len(sys.argv) > 2 else 2.5
panel = pd.read_csv(panel_csv, index_col=0); panel.index = pd.PeriodIndex(panel.index, freq="Q")
cpi = pd.read_csv(panel_csv.replace(".csv", "_cpi_full.csv"), index_col=0); cpi.index = pd.PeriodIndex(cpi.index, freq="Q")
pi = cpi["pi"].dropna()

BINS = ["down", "same", "b1_2", "b3_4", "b5", "b6_9", "b10_14", "b15"]
EDGES = np.array([-np.inf, -0.5, 0.5, 2.5, 4.5, 5.5, 9.5, 14.5, np.inf])
S = panel[["mich_" + b for b in BINS]].dropna()
S = S.div(S.sum(axis=1), axis=0)                      # shares among numeric answers
S.columns = BINS


def theta_path(k=3, eta=0.10, eps=1.0, g=None, theta0=0.5):
    L = WindowLearner(k, eta, eps, TARGET, None if g is None else g / eps, theta0)
    L.seed(pi.iloc[0]); out = {}
    for q, x in pi.iloc[1:].items():
        L.update(x); out[q + 1] = L.theta
    return pd.Series(out)


def mixture(theta, lag, c, s):
    """T x 8 matrix of predicted bin probabilities."""
    def cells(mu):
        cdf = norm.cdf((EDGES[None, :] - (mu[:, None] + c)) / s)
        return np.diff(cdf, axis=1)
    th = theta[:, None]
    return th * cells(np.full(len(lag), TARGET)) + (1 - th) * cells(lag)


def fit_eval(theta, lag, tr, te, free_theta=False):
    Y = S.values
    def pred(par, th):
        return mixture(th, lag, par[0], np.exp(par[1]))
    def obj(par):
        th = np.full(len(lag), 1 / (1 + np.exp(-par[2]))) if free_theta else theta
        P = pred(par, th)
        a = (Y[tr] - P[tr]).mean(axis=0)               # bin constants from the training sample
        return ((Y[tr] - P[tr] - a) ** 2).mean()
    best = None
    for c0 in (0.0, 1.5):
        for s0 in (1.0, 3.0):
            r = minimize(obj, [c0, np.log(s0)] + ([0.0] if free_theta else []), method="Nelder-Mead",
                         options=dict(xatol=1e-4, fatol=1e-10, maxiter=4000))
            if best is None or r.fun < best.fun:
                best = r
    par = best.x
    th = np.full(len(lag), 1 / (1 + np.exp(-par[2]))) if free_theta else theta
    P = pred(par, th); a = (Y[tr] - P[tr]).mean(axis=0); F = P + a
    return dict(c=par[0], s=np.exp(par[1]), theta_bar=(th[0] if free_theta else np.nan),
                rmse_tr=100 * np.sqrt(((Y[tr] - F[tr]) ** 2).mean()), rmse_te=100 * np.sqrt(((Y[te] - F[te]) ** 2).mean()),
                fitted=pd.DataFrame(F, index=S.index, columns=BINS))


def run(lagcol, tr_rng, te_rng, th_sw, label):
    d = pd.concat([S, panel[lagcol].rename("lag"), th_sw.rename("th")], axis=1).dropna()
    global S_backup
    idx = d.index
    Y = d[BINS]
    lag, th = d["lag"].values, d["th"].values
    tr = np.array((idx >= pd.Period(tr_rng[0], "Q")) & (idx <= pd.Period(tr_rng[1], "Q")))
    te = np.array((idx >= pd.Period(te_rng[0], "Q")) & (idx <= pd.Period(te_rng[1], "Q")))
    globals()["S"] = Y                                   # align the target matrix with this sample
    res = {"switching": fit_eval(th, lag, tr, te), "fixed": fit_eval(th, lag, tr, te, free_theta=True),
           "target": fit_eval(np.ones(len(lag)), lag, tr, te), "backward": fit_eval(np.zeros(len(lag)), lag, tr, te)}
    base = 100 * np.sqrt(((Y.values[te] - Y.values[tr].mean(axis=0)) ** 2).mean())
    print(f"{label}: train {tr_rng[0]}-{tr_rng[1]} (n={tr.sum()}), test {te_rng[0]}-{te_rng[1]} (n={te.sum()}); bin-share RMSE in points; training-mean benchmark {base:.2f}")
    for nm, r in res.items():
        anch = r["fitted"]["b1_2"] + r["fitted"]["b3_4"]; act = Y["b1_2"] + Y["b3_4"]
        hi = r["fitted"][["b6_9", "b10_14", "b15"]].sum(axis=1); acth = Y[["b6_9", "b10_14", "b15"]].sum(axis=1)
        print(f"   {nm:9s} train {r['rmse_tr']:.2f} test {r['rmse_te']:.2f} | bias c={r['c']:.2f} spread s={r['s']:.2f}" + (f" theta={r['theta_bar']:.2f}" if nm == 'fixed' else "") +
              f" | test corr, share answering 1-4%: {np.corrcoef(anch[te], act[te])[0,1]:.2f}; share answering 6%+: {np.corrcoef(hi[te], acth[te])[0,1]:.2f}")
    return res


S_all = S.copy()
th = theta_path()
print(f"target {TARGET}; switching theta from the baseline learner (k=3, eta=0.1, eps=1, winner takes all)")
for lagcol in ("pi_lag4", "pi_lag"):
    print(f"--- recent inflation = {lagcol}")
    for tr_rng, te_rng in ((("1978Q2", "2007Q4"), ("2008Q1", "2026Q3")), (("1978Q2", "1999Q4"), ("2000Q1", "2026Q3")), (("1992Q1", "2019Q4"), ("2020Q1", "2026Q3"))):
        S = S_all.copy()
        run(lagcol, tr_rng, te_rng, th, "Michigan distribution")
