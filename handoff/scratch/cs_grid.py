import sys, io, contextlib, itertools, runpy
import numpy as np, pandas as pd
sys.argv = ["cross_section_test.py", sys.argv[1], "2.5"]
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    ns = runpy.run_path("code/empirical/survey_test/cross_section_test.py", run_name="cs")
S_all, panel, fit_eval, theta_path = ns["S_all"], ns["panel"], ns["fit_eval"], ns["theta_path"]
g = ns["fit_eval"].__globals__
rows = []
for (a, b, c, d2) in ((("1978Q2", "2007Q4", "2008Q1", "2026Q3")), (("1978Q2", "1999Q4", "2000Q1", "2026Q3"))):
    for k, eta, eps, gg in itertools.product((2, 3, 8, 20), (0.05, 0.1, 0.35), (1.0, 4.0), (None, 2.5)):
        th = theta_path(k=k, eta=eta, eps=eps, g=gg)
        d = pd.concat([S_all, panel["pi_lag4"].rename("lag"), th.rename("th")], axis=1).dropna()
        idx = d.index; g["S"] = d[S_all.columns]
        tr = np.array((idx >= pd.Period(a, "Q")) & (idx <= pd.Period(b, "Q"))); te = np.array((idx >= pd.Period(c, "Q")) & (idx <= pd.Period(d2, "Q")))
        r = fit_eval(d["th"].values, d["lag"].values, tr, te)
        if not rows or rows[-1]["split"] != a + c or "fixed" not in rows[-1]:
            f = fit_eval(d["th"].values, d["lag"].values, tr, te, free_theta=True)
        rows.append(dict(split=a + c, k=k, eta=eta, eps=eps, sw="hard" if gg is None else "logit", tr=r["rmse_tr"], te=r["rmse_te"], s=r["s"], fixed_tr=f["rmse_tr"], fixed=f["rmse_te"]))
R = pd.DataFrame(rows)
for sp, x in R.groupby("split"):
    print(sp, f"fixed: train {x.fixed_tr.iloc[0]:.2f} test {x.fixed.iloc[0]:.2f} | switching settings beating fixed out of sample: {(x.te < x.fixed).sum()} of {len(x)}; in training: {(x.tr < x.fixed_tr).sum()} | best test {x.te.min():.2f}, median {x.te.median():.2f}")
    print(x.sort_values("tr").head(4).round(2).to_string(index=False))
