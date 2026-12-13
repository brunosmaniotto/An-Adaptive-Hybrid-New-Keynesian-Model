import sys, math
sys.path.insert(0, 'REPO/code/models')
import numpy as np
from solver import solve, WindowLearner
from parameters import get_default_params
P = get_default_params(); PS, EPS, G = P['pi_star'], P['epsilon'], P['gamma']
REST = 1/(1+math.exp(-G*EPS)); T = 120
def loss(r, w=0.25): return float(((400*(r.pi[1:]-PS))**2).sum() + w*((100*r.y[1:])**2).sum())
print('A. Waiting four quarters, persistent cost-push shock (rho .85): change in loss, percent, by shock size')
print('size  textbook  share.92  share.5  share.2   | W=4: textbook share.92')
for size in (0.5, 1, 2, 3, 4, 6):
    row = []
    rowalt = []
    for lam, th0 in ((1.0, REST), (None, REST), (None, 0.5), (None, 0.2)):
        p = dict(P)
        if lam: p['lambda_fire'] = lam
        eu = np.zeros(T); eu[1] = size/400
        r0 = solve(p, T, eu=eu, rho_u=0.85, theta0=th0)
        path = [0.0]*5 + [P['phi_pi']]*(T-5)
        r4 = solve(p, T, eu=eu, rho_u=0.85, theta0=th0, phi_pi_path=path)
        row.append(100*(loss(r4)/loss(r0)-1)); rowalt.append(100*(loss(r4,4)/loss(r0,4)-1))
        assert r0.converged and r4.converged
    print(f'{size:4.1f} ' + ' '.join(f'{x:+8.1f}' for x in row) + '   | ' + ' '.join(f'{x:+8.1f}' for x in rowalt[:2]))

print('\nB. Is the muted response the switching, or just a fixed share of agents expecting the target?')
def imp(size, at=4, n=80):
    e = np.zeros(n); e[at] = size; return e
for name, kw in (('demand up 8pt', dict(er=imp(0.02), rho_r=0.9)), ('demand down 8pt', dict(er=imp(-0.02), rho_r=0.9)),
                 ('cost-push 2pt rho .85', dict(eu=imp(0.005), rho_u=0.85))):
    out = []
    p = dict(P); p['lambda_fire'] = 1.0
    r = solve(p, 80, **kw); out.append(('textbook', r))
    r = solve(dict(P), 80, theta0=REST, **kw); out.append(('switching', r))
    lr = WindowLearner(P['k'], 0.0, EPS, PS, G, REST)
    r = solve(dict(P), 80, learner=lr, **kw); out.append(('share fixed at .92', r))
    lr = WindowLearner(P['k'], 0.0, EPS, PS, G, 0.5)
    r = solve(dict(P), 80, learner=lr, **kw); out.append(('share fixed at .5', r))
    print(name, ' | '.join(f'{n}: peak {400*r.pi.max():.2f} trough {400*r.pi.min():.2f} q>3 {(400*r.pi>3).sum()} q off .5 {(abs(400*r.pi-2)>.5).sum()} ymax {100*abs(r.y).max():.1f}' for n, r in out))

print('\nC. Sensitivity of the headline numbers to eta, k, eps, lambda (demand up 8pt; cost-push 2pt rho .85): peak / lowest share / quarters more than half a point away')
def show(label, **over):
    p = dict(P); p.update(over)
    rest = 1/(1+math.exp(-p['gamma']*p['epsilon']))
    a = solve(p, 120, er=imp(0.02, n=120), rho_r=0.9, theta0=rest)
    b = solve(p, 120, eu=imp(0.005, n=120), rho_u=0.85, theta0=rest)
    f = lambda r: f'{400*r.pi.max():5.2f} / {r.theta.min():.2f} / {(abs(400*r.pi-2)>.5).sum():3d} conv {r.converged}'
    print(f'{label:28s} demand: {f(a)}    cost-push: {f(b)}')
show('baseline')
for eta in (0.05, 0.2, 0.4): show(f'eta {eta}', eta=eta)
for k in (1, 2, 6, 12): show(f'k {k}', k=k)
for e in (0.25, 4.0, 9.0): show(f'eps x {e}', epsilon=EPS*e, gamma=G/e)
for lam in (0.1, 0.5): show(f'lambda {lam}', lambda_fire=lam)
for kap in (0.01, 0.05, 0.1): show(f'kappa {kap}', kappa=kap)
