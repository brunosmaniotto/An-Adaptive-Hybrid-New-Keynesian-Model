"""Build the quarterly survey panel used by the survey test.

Inputs (public files, downloaded separately, see fetch_surveys.sh):
  SPF (Philadelphia Fed): individual_cpi.xlsx, median_cpi_level.xlsx,
      median_cpi10_level.xlsx
  Michigan Surveys of Consumers: tbmpx1px5.csv (medians) and Table 32
      (monthly distribution of expected price changes, t32_RB.xls)
  data/raw/fred_data_raw.csv (CPI, quarterly, to 2024Q4; used before 1981Q2)

Usage: python build_survey_panel.py <spf_dir> <michigan_dir> <cpi_csv> <out_csv>

All inflation rates are annualized percent. Quarter t of the panel holds the
survey taken in quarter t and `pi_lag`, inflation in quarter t-1, the latest
quarter respondents could have seen.
"""
import sys
import warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
spf_dir, mich_dir, cpi_csv, out_csv = sys.argv[1:5]

# --- CPI inflation, quarterly annualized ------------------------------------
cpi = pd.read_csv(cpi_csv)
cpi["q"] = pd.PeriodIndex(cpi["date"], freq="Q")
pi = cpi.set_index("q")["inflation_cpi"].astype(float)

med = pd.read_excel(f"{spf_dir}/median_cpi_level.xlsx", na_values=["#N/A"])
med["q"] = pd.PeriodIndex(year=med.YEAR, quarter=med.QUARTER, freq="Q")
med = med.set_index("q")
# CPI1 in the survey of quarter t is inflation in t-1 as known in real time
rt = med["CPI1"].dropna()
rt.index = rt.index - 1
# The cached CPI file measures inflation between the last months of adjacent
# quarters. The SPF figure is the change in the quarterly average index, which
# is what forecasters are asked about, so it is used wherever it exists.
pi_all = rt.combine_first(pi).sort_index()
overlap = pd.concat([pi, rt], axis=1, keys=["final", "realtime"]).dropna()

# --- SPF individual one-year-ahead forecasts ---------------------------------
ind = pd.read_excel(f"{spf_dir}/individual_cpi.xlsx", na_values=["#N/A"])
ind["q"] = pd.PeriodIndex(year=ind.YEAR, quarter=ind.QUARTER, freq="Q")
ind["f1y"] = ind[["CPI3", "CPI4", "CPI5", "CPI6"]].mean(axis=1, skipna=False)
ind = ind.dropna(subset=["f1y"])[["q", "ID", "f1y"]]
ind.to_csv(out_csv.replace(".csv", "_spf_individual.csv"), index=False)
g = ind.groupby("q")["f1y"]
spf = pd.DataFrame({"spf_med": g.median(), "spf_mean": g.mean(), "spf_n": g.size(),
                    "spf_p25": g.quantile(.25), "spf_p75": g.quantile(.75)})
c10 = pd.read_excel(f"{spf_dir}/median_cpi10_level.xlsx", na_values=["#N/A"])
c10["q"] = pd.PeriodIndex(year=c10.YEAR, quarter=c10.QUARTER, freq="Q")
spf["spf_cpi10"] = c10.set_index("q")["CPI10"]

# --- Michigan ----------------------------------------------------------------
m = pd.read_csv(f"{mich_dir}/tbmpx1px5.csv")
m["date"] = pd.to_datetime(m["Month"].str.strip() + " " + m["YYYY"].astype(str), format="%B %Y")
m["q"] = m["date"].dt.to_period("Q")
mich = m.groupby("q").agg(mich_med=("PX_MD", "mean"), mich_med5=("PX5_MD", "mean"))

t = pd.read_excel(f"{mich_dir}/t32_RB.xls", header=None)
cols = ["month", "year", "down", "same", "b1_2", "b3_4", "b5", "b6_9", "b10_14",
        "b15", "dk_up", "dk_na", "total", "median", "p25", "p75", "rng", "mean",
        "var", "cases"]
t = t.iloc[:, :20]; t.columns = cols
t = t[pd.to_numeric(t["year"], errors="coerce").notna()].copy()
t["month"] = t["month"].astype(str).str.strip()
months = {mn: i + 1 for i, mn in enumerate(
    ["January", "February", "March", "April", "May", "June", "July", "August",
     "September", "October", "November", "December"])}
t = t[t["month"].isin(months)]
t["date"] = pd.to_datetime(dict(year=t["year"].astype(int), month=t["month"].map(months), day=1))
t = t[t["date"] >= "1978-01-01"]
for c in cols[2:]:
    t[c] = pd.to_numeric(t[c].astype(str).str.replace("%", "").str.replace("*", "0"), errors="coerce")
t["q"] = t["date"].dt.to_period("Q")
bins = t.groupby("q")[["down", "same", "b1_2", "b3_4", "b5", "b6_9", "b10_14", "b15",
                       "dk_up", "dk_na", "mean", "var", "p25", "p75"]].mean().add_prefix("mich_")

# --- panel -------------------------------------------------------------------
idx = pd.period_range("1978Q1", pi_all.index.max() + 1, freq="Q")
panel = pd.DataFrame(index=idx)
full = pi_all.reindex(pd.period_range(pi_all.index.min(), idx.max(), freq="Q"))
panel["pi"] = full.reindex(idx)                         # inflation in quarter t
panel["pi_lag"] = full.shift(1).reindex(idx)            # inflation in t-1
panel["pi_lag4"] = full.rolling(4).mean().shift(1).reindex(idx)  # mean of t-4..t-1
panel = panel.join(spf).join(mich).join(bins)
panel.index.name = "quarter"
panel.to_csv(out_csv)
pi_all.rename("pi").to_csv(out_csv.replace(".csv", "_cpi_full.csv"), index_label="quarter")
print(f"panel {panel.index.min()} to {panel.index.max()}, {len(panel)} quarters")
print("real-time vs final CPI inflation, overlap corr %.3f, mean abs gap %.2f pp (n=%d)" % (
    overlap.corr().iloc[0, 1], (overlap.final - overlap.realtime).abs().mean(), len(overlap)))
print(panel[["pi", "pi_lag4", "spf_med", "spf_n", "spf_cpi10", "mich_med", "mich_b1_2", "mich_b6_9"]].iloc[[0, 20, 60, 120, 172, 176, 180, -3, -2, -1]].round(2).to_string())
