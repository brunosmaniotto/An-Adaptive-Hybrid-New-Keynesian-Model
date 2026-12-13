import sys, pandas as pd
d = sys.argv[1]
for f in ["individual_cpi.xlsx", "median_cpi_level.xlsx", "individual_cpi10.xlsx", "median_cpi10_level.xlsx"]:
    x = pd.read_excel(f"{d}/{f}", na_values=["#N/A"])
    print("==", f, x.shape); print(x.head(3).to_string()); print(x.tail(3).to_string())
x = pd.read_excel(f"{d}/individual_cpi.xlsx", na_values=["#N/A"])
g = x.dropna(subset=["CPI3"]).groupby(["YEAR","QUARTER"]).ID.nunique()
print(g.describe()); print(g.head(8)); print(g.tail(8))
