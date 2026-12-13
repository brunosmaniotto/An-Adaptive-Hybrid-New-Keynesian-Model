import sys, math
import numpy as np
sys.path.insert(0, '/home/user/An-Adaptive-Hybrid-New-Keynesian-Model/code/models')
from parameters import get_default_params
from solver import solve, WindowLearner
P = get_default_params(); PS=P['pi_star']; EPS=P['epsilon']; G=P['gamma']; REST = 1/(1+math.exp(-G*EPS)); T=120
def imp(x, at=4):
    e = np.zeros(T); e[at] = x; return e
print('rest', REST)
for phi in (0.0, 0.5, 1.5):
    for kind in ('cost', 'demand'):
        row=[]
        for pts in (0.0125, 0.025, 0.05, 0.1, 0.2, 0.4):
            p = dict(P); p['phi_pi']=phi
            kw = dict(eu=imp(pts/400), rho_u=.85) if kind=='cost' else dict(er=imp(pts/400), rho_r=.9)
            r = solve(p, T, theta0=REST, **kw)
            fz = WindowLearner(P['k'], 0.0, EPS, PS, G, REST)
            rf = solve(dict(p), T, learner=fz, **kw)
            dth = np.abs(r.theta-REST).max(); dpi = 400*np.abs(r.pi-PS).max(); gap = 400*np.abs(r.pi-rf.pi).max()
            row.append((pts, dpi, dth, gap, r.converged))
        print(f'phi {phi} {kind}: ' + ' | '.join(f'{a:.4f}pt dpi {b:.4f} dth {c:.2e} gap-vs-fixed {d:.2e} {"ok" if e else "FAIL"}' for a,b,c,d,e in row))
        print('    ratios dth per doubling:', [round(row[i+1][2]/row[i][2],2) for i in range(len(row)-1)], ' dpi:', [round(row[i+1][1]/row[i][1],2) for i in range(len(row)-1)], ' gap:', [round(row[i+1][3]/max(row[i][3],1e-300),2) for i in range(len(row)-1)])
