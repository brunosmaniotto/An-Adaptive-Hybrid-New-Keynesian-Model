"""
Full adaptive-hybrid New Keynesian model
========================================

Thin wrapper around :func:`solver.solve`, which holds the single solution
method used for every exhibit (see solver.py for the model and algorithm).

Special cases: lambda_fire = 1 is the standard New Keynesian model;
lambda_fire = 0 has no rational inflation forecasters.
"""

from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np

from parameters import get_default_params, validate_params
from solver import solve


@dataclass
class SimulationResult:
    """Container for simulation results."""
    pi: np.ndarray
    y: np.ndarray
    i: np.ndarray
    theta: np.ndarray
    converged: bool = True
    iterations: int = 1

    @property
    def T(self) -> int:
        return len(self.pi)


class FullModel:
    """Adaptive-hybrid NK model with a share lambda_fire of rational agents."""

    def __init__(self, params: Optional[Dict[str, float]] = None):
        if params is None:
            params = get_default_params()
        params.setdefault('lambda_fire', 0.35)
        validate_params(params)
        self.params = params
        self.lam = params['lambda_fire']
        self.pi_star = params['pi_star']
        self.rn_bar = params['rn_bar']

    def simulate(self, T: int, shock_path=None, rn_path=None, v_path=None,
                 rho_u=None, initial_theta: float = 1.0, pi0=None,
                 phi_pi_path=None, phi_y_path=None, learner=None,
                 rho_r=None, **_unused) -> SimulationResult:
        """Simulate T quarters (index 0 is the initial condition).

        shock_path : innovations to the cost-push shock, u_t = rho_u u_{t-1} + e_t.
        rn_path    : innovations to the natural rate, in deviations from rn_bar.
        v_path     : innovations to the policy shock.
        """
        res = solve(self.params, T, eu=shock_path, er=rn_path, ev=v_path,
                    rho_u=rho_u, rho_r=rho_r, learner=learner,
                    theta0=initial_theta, pi0=pi0, phi_pi_path=phi_pi_path,
                    phi_y_path=phi_y_path)
        self.last = res
        return SimulationResult(pi=res.pi, y=res.y, i=res.i, theta=res.theta,
                                converged=res.converged,
                                iterations=res.iterations)
