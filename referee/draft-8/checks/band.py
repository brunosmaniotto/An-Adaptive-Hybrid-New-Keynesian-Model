import sys, math
sys.path.insert(0, 'REPO/code/models')
from parameters import get_default_params
from solver import WindowLearner
P = get_default_params()
PS, EPS, G, K, ETA = P['pi_star'], P['epsilon'], P['gamma'], P['k'], P['eta']
rest = 1/(1+math.exp(-G*EPS))
print('rest', round(rest,3))
print('constant inflation d points from target for 40 quarters, smooth logit (paper calibration) vs hard limit')
for d in (0.0, 0.25, 0.4, 0.5, 0.58, 0.7, 0.8, 1.0, 1.5):
    out = []
    for g in (G, None):
        lr = WindowLearner(K, ETA, EPS, PS, g, rest if g else 1.0); lr.seed(PS + d/400)
        for _ in range(80): lr.update(PS + d/400)
        out.append(lr.theta)
    print(f'd={d:4.2f}  smooth {out[0]:.2f}   hard {out[1]:.2f}   closed form p={1/(1+math.exp(2.5*(K*d*d-1))):.2f}')
