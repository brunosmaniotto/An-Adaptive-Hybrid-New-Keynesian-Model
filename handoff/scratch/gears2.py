import sys
sys.path.insert(0, sys.argv[1] + '/code/models')
import numpy as np
from parameters import get_default_params
from stability import classify, spectral_radius
p = get_default_params()
sym = {'stable': '.', 'explosive': 'X', 'indeterminate': '~'}
phis = np.arange(0.0, 5.01, 0.25)
print("phi_pi:            " + " ".join(f"{x:4.2f}" for x in phis))
for lam in (0.0, 0.1, 0.2, 0.35, 0.5, 0.6, 0.8, 1.0):
    print(f"--- lambda {lam}")
    for nm, sh in (("all target", (1,0,0)), ("all backward", (0,1,0)), ("all trend", (0,0,1)), ("BL/TF 50-50", (0,.5,.5)), ("CB/BL 50-50", (.5,.5,0)), ("CB/TF 20-80", (.2,0,.8)), ("CB/BL/TF 1/3", (1/3,1/3,1/3))):
        print(f"  {nm:15s}  " + "    ".join(sym[classify(p, sh, x, lam=lam)] for x in phis))
# consistency: does the recursion's root agree with BK where BK says stable?
bad = 0; n = 0
for lam in (0.0, 0.2, 0.35, 0.6):
    for sh in ((0,1,0), (0,0,1), (0,.5,.5), (.2,0,.8)):
        for x in phis:
            cl = classify(p, sh, x, lam=lam); r = spectral_radius(p, sh, x, lam=lam); n += 1
            if (cl == 'stable') != (r < 1): bad += 1
print(f"recursion root < 1 agrees with BK 'stable' in {n-bad} of {n} cells")
