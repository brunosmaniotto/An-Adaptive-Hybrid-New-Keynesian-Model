"""
Simulation: Credibility Buffer (Figure 13)
==========================================

Immediate vs Delayed policy response.
"""

import sys
import pickle
import numpy as np
from pathlib import Path

# Project imports
PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT / 'code' / 'models'))

from full_model import FullModel
from mab_learning import MABLearning
from parameters import get_default_params

def run_scenario(theta_0, delay):
    """Persistent cost-push shock; Taylor rule switched off for `delay` quarters.

    During the delay the nominal rate is held at neutral (phi_pi = phi_y = 0).
    The delay is known, so rational agents expect the rule to engage afterwards.
    """
    from solver import solve
    params = get_default_params()
    T = 60
    eu = np.zeros(T)
    eu[1] = 0.001   # 0.4 points annualized; larger shocks de-anchor at any credibility
    fpi = np.full(T, params['phi_pi'])
    fy = np.full(T, params['phi_y'])
    fpi[1:delay + 1] = 0.0
    fy[1:delay + 1] = 0.0
    r = solve(params, T, eu=eu, rho_u=0.95, theta0=theta_0,
              phi_pi_path=fpi, phi_y_path=fy)
    return {'pi': r.pi, 'y': r.y, 'theta': r.theta, 'converged': r.converged}


if __name__ == "__main__":
    print("Running simulations for Figure 13 (Credibility Buffer)...")
    
    scenarios = [
        {'label': 'High Cred (Immediate)', 'theta': 0.92, 'delay': 0},
        {'label': 'High Cred (Delayed)', 'theta': 0.92, 'delay': 8},
        {'label': 'Low Cred (Immediate)', 'theta': 0.50, 'delay': 0},
        {'label': 'Low Cred (Delayed)', 'theta': 0.50, 'delay': 8}
    ]
    
    results = {}
    for s in scenarios:
        results[s['label']] = run_scenario(s['theta'], s['delay'])
        
    output_dir = PROJECT_ROOT / 'output' / 'simulations' / 'section_3'
    output_dir.mkdir(parents=True, exist_ok=True)
    
    output_path = output_dir / 'credibility_buffer.pkl'
    with open(output_path, 'wb') as f:
        pickle.dump(results, f)
        
    print(f"Saved results to {output_path}")
