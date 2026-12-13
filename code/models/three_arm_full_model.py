"""
Three-rule extension (target, last inflation, trend)
====================================================

Thin wrapper around :func:`solver.solve` with :class:`solver.ThreeRuleLearner`.
Same solution method as the baseline model.
"""

from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np

from parameters import get_default_params
from solver import solve, ThreeRuleLearner


@dataclass
class ThreeArmResult:
    pi: np.ndarray
    y: np.ndarray
    i: np.ndarray
    theta_cb: np.ndarray
    theta_bl: np.ndarray
    theta_tf: np.ndarray
    converged: bool = True

    @property
    def theta(self) -> np.ndarray:
        return self.theta_cb

    @property
    def T(self) -> int:
        return len(self.pi)


class ThreeArmFullModel:
    def __init__(self, params: Optional[Dict[str, float]] = None):
        self.params = dict(get_default_params() if params is None else params)
        self.params.setdefault('epsilon_bl', self.params['epsilon'])
        self.params.setdefault('epsilon_tf', 2 * self.params['epsilon'])

    def simulate(self, T, shock_path=None, rho_u=None, initial_theta_cb=1.0,
                 initial_theta_bl=0.0, initial_pi=None, **_unused):
        p = self.params
        lr = ThreeRuleLearner(p['k'], p['eta'], p['epsilon_bl'], p['epsilon_tf'],
                              p['pi_star'], initial_theta_cb, initial_theta_bl)
        r = solve(p, T, eu=shock_path, rho_u=rho_u, learner=lr, pi0=initial_pi)
        return ThreeArmResult(pi=r.pi, y=r.y, i=r.i, theta_cb=r.shares[:, 0],
                              theta_bl=r.shares[:, 1], theta_tf=r.shares[:, 2],
                              converged=r.converged)
