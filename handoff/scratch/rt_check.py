import sys, pandas as pd, numpy as np, warnings
warnings.filterwarnings("ignore")
cpi = pd.read_csv(sys.argv[2]); cpi["q"]=pd.PeriodIndex(cpi["date"],freq="Q"); pi=cpi.set_index("q")["inflation_cpi"]
lev = cpi.set_index("q")["CPIAUCSL"]
med = pd.read_excel(sys.argv[1]+"/median_cpi_level.xlsx", na_values=["#N/A"]); med["q"]=pd.PeriodIndex(year=med.YEAR,quarter=med.QUARTER,freq="Q"); med=med.set_index("q")
for s in (-2,-1,0):
    rt = med["CPI1"].dropna().copy(); rt.index = rt.index + s
    o = pd.concat([pi, rt],axis=1,keys=["f","r"]).dropna()
    print(s, round(o.corr().iloc[0,1],3), round((o.f-o.r).abs().mean(),2))
rt = med["CPI1"].dropna().copy(); rt.index = rt.index - 1
o = pd.concat([pi, rt, lev],axis=1,keys=["csv","spf_rt","level"]).dropna()
print(o.loc["2019Q1":"2024Q4"].round(2).to_string())
print(o.loc["1990Q1":"1991Q4"].round(2).to_string())
