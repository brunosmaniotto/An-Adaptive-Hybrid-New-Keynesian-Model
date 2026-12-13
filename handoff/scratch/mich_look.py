import sys, pandas as pd
d = sys.argv[1]
for c in ["YB", "BB", "GB", "RB"]:
    x = pd.read_excel(f"{d}/t32_{c}.xls", header=None)
    print("==", c, x.shape)
    print(x.head(9).to_string(max_colwidth=14)); print(x.tail(3).to_string(max_colwidth=14))
