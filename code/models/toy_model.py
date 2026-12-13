"""
Toy Model (λ=0)
===============

Simplified adaptive New Keynesian model where all agents are boundedly rational.
This corresponds to λ=0 in the full model, eliminating FIRE agents entirely.

Model equations:
    Phillips Curve: π_t = β·E_t[π_{t+1}] + κ·y_t + u_t
    IS Curve:       y_t = E_t[y_{t+1}] - σ·(i_t - E_t[π_{t+1}] - r^n_t)
    Taylor Rule:    i_t = r^n + π* + φ_π·(π_t - π*) + φ_y·y_t

Aggregate expectations (all agents boundedly rational):
    E_t[π_{t+1}] = θ_t·π* + (1-θ_t)·π_{t-1}
    E_t[y_{t+1}] = FIRE output expectation (isolates credibility to inflation only)

Learning dynamics:
    θ_{t+1} = (1-η)·θ_t + η·𝟙[L^CB_t ≤ L^BL_t + ε]

The model is solved as a simultaneous equation system each period.
"""

import numpy as np
from typing import Dict, Optional
from dataclasses import dataclass

from mab_learning import MABLearning
from parameters import get_default_params, validate_params


@dataclass
class SimulationResult:
    """Container for simulation results."""
    pi: np.ndarray      # Inflation path
    y: np.ndarray       # Output gap path
    i: np.ndarray       # Interest rate path
    theta: np.ndarray   # CB credibility path

    @property
    def T(self) -> int:
        """Simulation length."""
        return len(self.pi)


class ToyModel:
    """All agents boundedly rational about inflation (lambda_fire = 0).

    Same solver as the full model; kept as a named special case.
    """

    def __init__(self, params: Optional[Dict[str, float]] = None):
        from parameters import get_default_params
        params = dict(get_default_params() if params is None else params)
        params['lambda_fire'] = 0.0
        self.params = params
        self.pi_star = params['pi_star']

    def simulate(self, T: int, shock_path=None, rho_u=None,
                 initial_theta: float = 1.0) -> SimulationResult:
        from solver import solve
        r = solve(self.params, T, eu=shock_path, rho_u=rho_u, theta0=initial_theta)
        return SimulationResult(pi=r.pi, y=r.y, i=r.i, theta=r.theta)


class FIREBenchmark:
    """Standard New Keynesian model (lambda_fire = 1), same solver."""

    def __init__(self, params: Optional[Dict[str, float]] = None):
        from parameters import get_default_params
        params = dict(get_default_params() if params is None else params)
        params['lambda_fire'] = 1.0
        self.params = params
        self.pi_star = params['pi_star']

    def simulate(self, T: int, shock_path=None, rho_u: float = 0.0) -> SimulationResult:
        from solver import solve
        r = solve(self.params, T, eu=shock_path, rho_u=rho_u)
        return SimulationResult(pi=r.pi, y=r.y, i=r.i, theta=r.theta)
