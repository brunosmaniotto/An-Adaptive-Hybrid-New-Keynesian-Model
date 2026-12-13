import sys
sys.path.insert(0, sys.argv[1] + '/code/models')
import numpy as np
from parameters import get_default_params
from stability import classify
p = get_default_params()
def thr(sh, lam):
    """smallest phi_pi on a grid for which BK says stable for all larger phi on the grid"""
    grid = np.round(np.arange(0.0, 8.001, 0.05), 2)
    cl = [classify(p, sh, x, lam=lam) == 'stable' for x in grid]
    if all(cl): return 0.0
    last_bad = max(i for i, c in enumerate(cl) if not c)
    return np.inf if last_bad == len(grid) - 1 else grid[last_bad + 1]
for lam in (0.0, 0.2, 0.35, 0.5):
    print(f"lambda = {lam}: minimum phi_pi for a unique stable solution, by share on the target rule")
    print("   CB share:          " + " ".join(f"{s:5.2f}" for s in np.arange(0, 1.01, 0.1)))
    print("   rest backward:     " + " ".join(f"{thr((s, 1 - s, 0), lam):5.2f}" for s in np.arange(0, 1.01, 0.1)))
    print("   rest trend:        " + " ".join(f"{thr((s, 0, 1 - s), lam):5.2f}" for s in np.arange(0, 1.01, 0.1)))
    print("   rest half/half:    " + " ".join(f"{thr((s, (1 - s)/2, (1 - s)/2), lam):5.2f}" for s in np.arange(0, 1.01, 0.1)))
print("fine grid near zero, lambda .35, rest trend: " + " ".join(f"{s:.2f}:{thr((s, 0, 1 - s), .35):.2f}" for s in np.arange(0, 0.31, 0.02)))
print("fine grid near zero, lambda .35, rest backward: " + " ".join(f"{s:.2f}:{thr((s, 1 - s, 0), .35):.2f}" for s in np.arange(0, 0.11, 0.01)))
