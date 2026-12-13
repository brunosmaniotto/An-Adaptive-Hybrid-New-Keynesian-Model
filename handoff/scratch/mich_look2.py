import sys, pandas as pd
d = sys.argv[1]
x = pd.read_excel(f"{d}/t32_RB.xls", header=None)
pd.set_option("display.width", 250)
print(x.iloc[8:16].to_string(max_colwidth=22))
print(x.iloc[16:20].to_string())
print(x.iloc[200:203].to_string())
