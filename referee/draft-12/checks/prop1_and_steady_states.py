"""Independent check of Proposition 1 (root count) and of the non-target steady states under weak rules."""
import numpy as np, math
rng = np.random.default_rng(7)
bad = n = edge = 0
for _ in range(200000):
    beta = rng.uniform(.9, .999); sig = rng.uniform(.2, 5); kap = rng.uniform(.005, .5)
    lam = rng.uniform(.01, .99); th = rng.uniform(0, .99); fp = rng.uniform(0, 3); fy = rng.uniform(0, 2)
    b = (1-lam)*(1-th); B = lam + b
    a = 1 + sig*fy + sig*kap/beta; m = 1 + sig*fy + sig*kap*fp; t = 1/(beta*lam); u = b/lam
    roots = np.roots([1, -(a+t), m*t+u, -a*u])
    inside = (abs(roots) < 1).sum()
    lhs = fp + (1-beta*B)/kap*fy - B
    if abs(lhs) < 1e-6 or min(abs(abs(roots)-1)) < 1e-7: edge += 1; continue
    n += 1
    if (lhs > 0) != (inside == 1): bad += 1
print('proposition 1: draws', n, 'disagreements', bad, 'skipped near frontier', edge)
# count of stable roots when the condition fails, baseline calibration
beta, sig, kap, lam, fy = .99, 1., .024, .35, .125
for fp, th in ((0., 0.), (0., .1), (.5, 0.), (.9, 0.), (0., .2)):
    b = (1-lam)*(1-th); a = 1+sig*fy+sig*kap/beta; m = 1+sig*fy+sig*kap*fp; t = 1/(beta*lam); u = b/lam
    r = np.roots([1, -(a+t), m*t+u, -a*u]); print(f'phi_pi={fp} theta={th}: |roots|={np.sort(abs(r)).round(3)} stable roots={(abs(r)<1).sum()} (1 needed)')
# steady states: pi_hat constant d (quarterly decimal), theta = p(d)
eps, k, gam = 6.25e-6, 3, 4.0e5
for fp in (0., .5, .9, 1.5):
    f = lambda d: fp + (1-beta*(1-(1-lam)/(1+math.exp(gam*(k*d*d-eps)))))/kap*fy - (1-(1-lam)/(1+math.exp(gam*(k*d*d-eps))))
    ds = np.linspace(1e-6, .01, 200001); v = np.array([f(d) for d in ds]); s = np.where(np.sign(v[1:]) != np.sign(v[:-1]))[0]
    for i in s:
        d = ds[i]; th = 1/(1+math.exp(gam*(k*d*d-eps))); B = 1-(1-lam)*th; y = (1-beta*B)*d/kap
        res_pc = d - beta*B*d - kap*y; res_is = fp*d + fy*y - B*d
        print(f'phi_pi={fp}: steady state at target +/- {400*d:.2f} points, share {th:.3f}, output gap {100*y:+.2f}/{-100*y:+.2f} percent, residuals {res_pc:.1e} {res_is:.1e}')
    if len(s) == 0: print(f'phi_pi={fp}: no steady state other than the target')
