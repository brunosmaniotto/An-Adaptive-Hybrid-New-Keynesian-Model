import numpy as np
rng = np.random.default_rng(1)
# 1. Woodford (2003) Prop. C.2 as remembered, on random cubics
bad = 0; n = 0
for _ in range(200000):
    A2, A1, A0 = rng.uniform(-6, 6, 3)
    r = np.roots([1, A2, A1, A0]); inside = int((abs(r) < 1).sum())
    if min(abs(abs(r) - 1)) < 1e-6: continue
    p1 = 1 + A2 + A1 + A0; pm = -1 + A2 - A1 + A0; S = A0**2 - A0*A2 + A1 - 1
    c = (p1 < 0 and pm > 0) or (p1 > 0 and pm < 0 and S > 0) or (p1 > 0 and pm < 0 and S < 0 and abs(A2) > 3)
    n += 1; bad += (c != (inside == 1))
print('Woodford C.2 check: mismatches', bad, 'of', n)
# 2. the lower bound for S on the region lambda >= 1/(2 beta), a <= 3 - 1/(beta lambda)
worst = 9
for beta in (0.9, 0.95, 0.99, 0.999):
    for lam in np.linspace(1/(2*beta), 0.9999, 400):
        amax = 3 - 1/(beta*lam)
        if amax < 1: continue
        for a in np.linspace(1, amax, 120):
            u = np.linspace(0, (1-lam)/lam, 200)
            R = -a*a*u*(1-u) + u + (1 - a*u)/(beta*lam) + (1+u)*(a-1) - 1
            worst = min(worst, R.min())
print('min of the lower bound on the region:', worst)
# 3. S itself and case III, random draws of the model
cnt = dict(caseII=0, caseIII=0, neither=0)
for _ in range(300000):
    beta = rng.uniform(0.9, 0.999); kappa = 10**rng.uniform(-3, 0); sigma = rng.uniform(0.1, 10)
    fy = rng.uniform(0, 2); fp = rng.uniform(0, 4); lam = rng.uniform(0.001, 0.999); th = rng.uniform(0, 1)
    b = (1-lam)*(1-th); B = lam + b
    if fp + (1-beta*B)*fy/kappa <= B: continue
    a = 1 + sigma*fy + sigma*kappa/beta; m = 1 + sigma*fy + sigma*kappa*fp
    A0 = -a*b/lam; A2 = -(a + 1/(beta*lam)); A1 = (m + beta*b)/(beta*lam)
    S = A0**2 - A0*A2 + A1 - 1
    if S > 0: cnt['caseII'] += 1
    elif abs(A2) > 3: cnt['caseIII'] += 1
    else: cnt['neither'] += 1
print(cnt)
