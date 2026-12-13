import sys, itertools, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
panel = pd.read_csv(sys.argv[1], index_col=0); panel.index = pd.PeriodIndex(panel.index, freq="Q")
cpi = pd.read_csv(sys.argv[1].replace(".csv", "_cpi_full.csv"), index_col=0); cpi.index = pd.PeriodIndex(cpi.index, freq="Q")
pi = cpi["pi"].dropna()
pi4 = pi.rolling(4).mean()

def theta(design, k, eta, eps, g, target):
    """theta at survey date t uses inflation through t-1."""
    if design == "Q":      # quarterly losses: target vs last quarter
        x = pi; e_cb = (x - target) ** 2; e_bl = (x - x.shift(1)) ** 2
    else:                   # annual losses: target vs the level a year earlier
        x = pi4; e_cb = (x - target) ** 2; e_bl = (x - x.shift(4)) ** 2
    d = (e_cb.rolling(k).sum() - e_bl.rolling(k).sum()).dropna() / k   # mean loss gap
    if g is None: p = (d <= eps).astype(float)
    else: p = 1 / (1 + np.exp(np.clip(g * (d - eps) / max(eps, 0.25), -50, 50)))
    th = np.empty(len(p)); cur = 0.5
    for i, v in enumerate(p.values):
        cur = (1 - eta) * cur + eta * v; th[i] = cur
    s = pd.Series(th, index=p.index); s.index = s.index + 1
    return s

def fit(y, X, tr, te):
    d = pd.concat([y, X], axis=1).dropna(); A = np.column_stack([np.ones(len(d)), d.iloc[:, 1:].values])
    itr = (d.index >= tr[0]) & (d.index <= tr[1]); ite = (d.index >= te[0]) & (d.index <= te[1])
    b = np.linalg.lstsq(A[itr], d.iloc[:, 0].values[itr], rcond=None)[0]
    r_tr = d.iloc[:, 0].values[itr] - A[itr] @ b; r_te = d.iloc[:, 0].values[ite] - A[ite] @ b
    return np.sqrt((r_tr ** 2).mean()), np.sqrt((r_te ** 2).mean()), b, pd.Series(r_te, index=d.index[ite])

P = lambda s: pd.Period(s, freq="Q")
grid = list(itertools.product(["Q", "A"], [2, 3, 4, 6, 8, 12, 20], [0.05, 0.1, 0.2, 0.35, 0.5, 1.0], [0.0, 0.25, 1.0, 2.0, 4.0], [None, 2.5], [2.0, 2.5, 3.0]))
for nm, y, tr, te in (("Michigan", panel.mich_med, (P("1978Q2"), P("2007Q4")), (P("2008Q1"), P("2026Q4"))),
                      ("SPF", panel.spf_med, (P("1981Q3"), P("2007Q4")), (P("2008Q1"), P("2026Q4"))),
                      ("Michigan92", panel.mich_med, (P("1992Q1"), P("2019Q4")), (P("2020Q1"), P("2026Q4"))),
                      ("SPF92", panel.spf_med, (P("1992Q1"), P("2019Q4")), (P("2020Q1"), P("2026Q4")))):
    print(f"===== {nm}: train {tr[0]}-{tr[1]}, test {te[0]}-{te[1]}")
    b = panel.pi_lag4
    r0 = fit(y, pd.DataFrame(index=y.index), tr, te)
    r1 = fit(y, b.rename("b"), tr, te)
    best = None
    for gain in (0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5):
        ew = pi.ewm(alpha=gain, adjust=False).mean().shift(1).reindex(panel.index)
        r = fit(y, ew.rename("ew"), tr, te)
        if best is None or r[0] < best[1][0]: best = (gain, r)
    rw = (y - y.shift(1)).loc[te[0]:te[1]].dropna()
    print(f"  constant            train RMSE {r0[0]:.3f}  test RMSE {r0[1]:.3f}")
    print(f"  fixed weight        train RMSE {r1[0]:.3f}  test RMSE {r1[1]:.3f}  w={r1[2][1]:.3f}")
    print(f"  constant gain g={best[0]:<4} train RMSE {best[1][0]:.3f}  test RMSE {best[1][1]:.3f}  w={best[1][2][1]:.3f}")
    print(f"  (last survey value, for reference: test RMSE {np.sqrt((rw**2).mean()):.3f})")
    rows = []
    for design, k, eta, eps, g, tg in grid:
        th = theta(design, k, eta, eps, g, tg).reindex(panel.index)
        sw = ((1 - th) * (b - tg)).rename("sw")
        r = fit(y, sw, tr, te)
        r2 = fit(y, pd.concat([sw, (th * 0 + 1) * (b - tg)], axis=1), tr, te)  # with fixed-weight term too
        rows.append((design, k, eta, eps, "hard" if g is None else "logit", tg, r[0], r[1], r[2][1], r2[0], r2[1]))
    R = pd.DataFrame(rows, columns=["design", "k", "eta", "eps", "sw", "target", "tr", "te", "beta", "tr_both", "te_both"])
    print("  best five by TRAINING fit (switching only):"); print(R.sort_values("tr").head(5).round(3).to_string(index=False))
    print("  paper baseline (Q, k=3, eta=.1, eps=1, hard, target 2.5):"); print(R[(R.design=="Q")&(R.k==3)&(R.eta==0.1)&(R.eps==1.0)&(R.sw=="hard")&(R.target==2.5)].round(3).to_string(index=False))
    print(f"  share of the {len(R)} parameter sets whose TEST RMSE beats fixed weight: {(R.te < r1[1]).mean():.2f}; beats constant gain: {(R.te < best[1][1]).mean():.2f}; median test RMSE {R.te.median():.3f}")
    print(f"  by design, share beating fixed weight out of sample: " + ", ".join(f"{d}: {(x.te < r1[1]).mean():.2f}" for d, x in R.groupby("design")))
    R.to_csv(f"/tmp/run/survey/grid_{nm}.csv", index=False)
