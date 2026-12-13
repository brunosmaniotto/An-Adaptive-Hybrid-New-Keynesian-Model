import sys
sys.path.insert(0, sys.argv[1] + '/code/models')
import numpy as np
from parameters import get_default_params
from stability import spectral_radius, threshold, stationary_rule
p = get_default_params()
print("baseline:", {k: p[k] for k in ('beta','kappa','sigma','phi_pi','phi_y')}, 'lambda', p.get('lambda_fire', .35))
for lam in (0.0, 0.35, 0.6):
    print(f"--- lambda = {lam}")
    for nm, sh in (("all target", (1,0,0)), ("all backward", (0,1,0)), ("all trend", (0,0,1)), ("half BL half TF", (0,.5,.5)), ("20% CB 80% TF", (.2,0,.8)), ("50% CB 50% TF", (.5,0,.5)), ("50% CB 50% BL", (.5,.5,0))):
        th = threshold(p, sh, lam=lam)
        rad = [spectral_radius(p, sh, x, lam=lam) for x in (0.5, 1.0, 1.5, 3.0)]
        print(f"  {nm:18s} threshold phi_pi = {th:6.3f} | root modulus at phi_pi .5/1/1.5/3: " + " ".join(f"{r:.3f}" for r in rad))
# threshold as a function of TF share (rest BL), and of kappa, phi_y
for lam in (0.0, 0.35):
    print(f"lambda={lam}: threshold by trend share (rest backward): " + ", ".join(f"{tf:.1f}: {threshold(p, (0, 1-tf, tf), lam=lam):.2f}" for tf in np.arange(0, 1.01, 0.1)))
    print(f"lambda={lam}: threshold by trend share (rest target):   " + ", ".join(f"{tf:.1f}: {threshold(p, (1-tf, 0, tf), lam=lam):.2f}" for tf in np.arange(0, 1.01, 0.1)))
for kap in (0.024, 0.05, 0.1, 0.3):
    q = dict(p); q['kappa'] = kap
    print(f"kappa={kap}: thresholds BL {threshold(q,(0,1,0),lam=0.35):.2f} TF {threshold(q,(0,0,1),lam=0.35):.2f} | lambda=0: BL {threshold(q,(0,1,0),lam=0.0):.2f} TF {threshold(q,(0,0,1),lam=0.0):.2f}")
for fy in (0.0, 0.125, 0.5):
    print(f"phi_y={fy}: thresholds BL {threshold(p,(0,1,0),phi_y=fy,lam=0.35):.2f} TF {threshold(p,(0,0,1),phi_y=fy,lam=0.35):.2f}")
