"""Does the fixed-point iteration for the perfect-foresight path depend on the starting guess?"""
import sys, math
sys.path.insert(0, 'REPO/code/models')
import numpy as np
import solver as S
from parameters import get_default_params
P0 = get_default_params()
REST = 1/(1+math.exp(-P0['gamma']*P0['epsilon']))
orig = S._extended_path
GUESS = {'mode': 'default'}

def patched(learner, pim1, pim2, u0, r0, v0, rho_u, rho_r, rho_v, phi_pi, phi_y, P, tol=1e-11, max_iter=400):
    if GUESS['mode'] == 'default' or P['lam'] >= 1.0:
        return orig(learner, pim1, pim2, u0, r0, v0, rho_u, rho_r, rho_v, phi_pi, phi_y, P, tol, max_iter)
    H = len(phi_pi); ps = P['pi_star']
    c0 = learner.coeffs()
    th = GUESS['theta']                      # alternative starting guess for the share path
    alt = (th*ps, 1-th, 0.0)
    coef = [c0] + [alt]*(H-1)
    resid = 0.0
    for it in range(1, max_iter+1):
        pi, y = S._path_solve(coef, pim1, pim2, u0, r0, v0, rho_u, rho_r, rho_v, phi_pi, phi_y, P, None, None)
        L = learner.copy(); new = [c0]*H
        for s in range(H-1):
            L.update(pi[s]); new[s+1] = L.coeffs()
        resid = max(max(abs(n[0]-o[0])/ps, abs(n[1]-o[1]), abs(n[2]-o[2])) for n, o in zip(new, coef))
        if resid < tol:
            return pi, y, True, resid, it
        if it > 60:
            w = 0.5 if it <= 200 else 0.2
            coef = [tuple(w*n[j]+(1-w)*o[j] for j in range(3)) for n, o in zip(new, coef)]
        else:
            coef = new
    return pi, y, False, resid, max_iter
S._extended_path = patched

def run(label, T=80, **kw):
    out = {}
    for mode, th in (('default', None), ('alt', 0.0), ('alt', 1.0), ('alt', 0.5)):
        GUESS['mode'] = mode; GUESS['theta'] = th
        p = dict(P0); p.update(kw.get('params', {}))
        r = S.solve(p, T, **{k: v for k, v in kw.items() if k != 'params'})
        out[(mode, th)] = r
    base = out[('default', None)]
    line = f'{label:38s} default: peak {400*base.pi.max():6.2f} low {400*base.pi.min():6.2f} minshare {base.theta.min():.3f} conv {base.converged}'
    for key, r in out.items():
        if key[0] == 'default': continue
        d = float(np.abs(400*(r.pi-base.pi)).max())
        line += f' | guess {key[1]}: maxdiff {d:.2e} conv {r.converged}'
    print(line)

def imp(size, T=80, at=4):
    e = np.zeros(T); e[at] = size; return e

run('demand up 8pt rho .9', er=imp(0.02), rho_r=0.9, theta0=REST)
run('demand down 8pt rho .9', er=imp(-0.02), rho_r=0.9, theta0=REST)
run('cost-push 2pt rho .85', eu=imp(0.005), rho_u=0.85, theta0=REST)
run('cost-push 2pt rho .85, share .2', eu=imp(0.005), rho_u=0.85, theta0=0.2)
run('cost-push 4pt rho .7, share .2', eu=imp(0.01), rho_u=0.7, theta0=0.2)
for sz in (0.001, 0.002, 0.003, 0.004):
    run(f'cost-push {sz*400:.1f}pt rho .85', eu=imp(sz), rho_u=0.85, theta0=REST)
for lam in (0.5, 0.6, 0.8):
    run(f'cost-push 2pt rho .85 lam {lam}', eu=imp(0.005), rho_u=0.85, theta0=REST, params={'lambda_fire': lam})
    run(f'demand up lam {lam}', er=imp(0.02), rho_r=0.9, theta0=REST, params={'lambda_fire': lam})
# sharper choice
for ge in (5.0, 10.0, 25.0):
    g = ge/P0['epsilon']
    run(f'cost-push 2pt rho .85 gamma*eps {ge}', eu=imp(0.005), rho_u=0.85, theta0=1/(1+math.exp(-ge)), params={'gamma': g})
    run(f'demand up gamma*eps {ge}', er=imp(0.02), rho_r=0.9, theta0=1/(1+math.exp(-ge)), params={'gamma': g})
