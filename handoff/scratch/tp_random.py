import sys, numpy as np
sys.path.insert(0, 'code/models')
from stability import classify
rng = np.random.default_rng(0)
N = 40000; mism = []; counts = {}
for n in range(N):
    P = dict(beta=rng.uniform(0.95, 0.999), kappa=10**rng.uniform(-2.5, -0.3), sigma=rng.uniform(0.2, 5.0),
             phi_y=rng.uniform(0.0, 1.0))
    lam = rng.uniform(0.01, 0.99); th = rng.uniform(0, 1); phi = rng.uniform(0.0, 3.0)
    B = 1 - (1 - lam) * th
    lhs = phi + (1 - P['beta'] * B) * P['phi_y'] / P['kappa']
    if abs(lhs - B) < 1e-3: continue
    pred = lhs > B
    c = classify(P, (th, 1 - th, 0.0), phi, phi_y=P['phi_y'], lam=lam)
    counts[(pred, c)] = counts.get((pred, c), 0) + 1
    if pred != (c == 'stable'):
        mism.append((P, lam, th, phi, c, lhs - B))
print(counts)
print(len(mism), 'mismatches')
for m in mism[:8]: print(m)
