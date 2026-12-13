"""
Policy Experiments Module
=========================

Provides specialized simulation capabilities for policy experiments:
1. Time-varying policy (phi_pi as function of time)
2. Separate anchor vs policy targets (for undershooting experiments)

This module extends the base model capabilities without modifying FullModel,
keeping the core simulation code clean while enabling policy analysis.

Author: Bruno Cittolin Smaniotto
"""

import numpy as np
from typing import Dict, Optional, Callable, Tuple
from dataclasses import dataclass

from mab_learning import MABLearning
from parameters import get_default_params, override_params
from parameters import LOSS_WEIGHT_Y


@dataclass
class PolicySimResult:
    """Container for policy experiment results."""
    pi: np.ndarray          # Inflation path
    y: np.ndarray           # Output gap path
    i: np.ndarray           # Interest rate path
    theta: np.ndarray       # CB credibility path
    phi_pi_path: np.ndarray # Policy aggressiveness path

    @property
    def T(self) -> int:
        return len(self.pi)


def simulate_policy_experiment(
    params: Dict,
    T: int,
    shock_path: Optional[np.ndarray] = None,
    rho_u: float = 0.5,
    initial_theta: float = 1.0,
    initial_inflation: Optional[float] = None,
    phi_pi_func: Optional[Callable[[int], float]] = None,
    **_unused,
) -> PolicySimResult:
    """Announced path for phi_pi, solved with the baseline solver."""
    from solver import solve
    if phi_pi_func is None:
        c = params['phi_pi']
        phi_pi_func = lambda t: c
    phi_path = np.array([phi_pi_func(t) for t in range(T)])
    r = solve(params, T, eu=shock_path, rho_u=rho_u, theta0=initial_theta,
              pi0=initial_inflation, phi_pi_path=phi_path)
    return PolicySimResult(pi=r.pi, y=r.y, i=r.i, theta=r.theta,
                           phi_pi_path=phi_path)


# =============================================================================

def constant_policy(phi_pi: float) -> Callable[[int], float]:
    """Create constant policy function."""
    return lambda t: phi_pi


def shock_therapy_policy(phi_pi_aggressive: float) -> Callable[[int], float]:
    """Create shock therapy policy: aggressive from day one."""
    return lambda t: phi_pi_aggressive


def gradual_policy(
    phi_pi_start: float,
    phi_pi_end: float,
    ramp_duration: int
) -> Callable[[int], float]:
    """
    Create gradual ramp-up policy.

    Linear increase from phi_pi_start to phi_pi_end over ramp_duration quarters.
    """
    def policy(t):
        if t >= ramp_duration:
            return phi_pi_end
        return phi_pi_start + (phi_pi_end - phi_pi_start) * (t / ramp_duration)
    return policy


# =============================================================================
# Analysis utilities
# =============================================================================

def compute_welfare(
    result: PolicySimResult,
    pi_target: float,
    lambda_y: float = LOSS_WEIGHT_Y
) -> float:
    """
    Compute welfare loss.

    Parameters
    ----------
    result : PolicySimResult
        Simulation output
    pi_target : float
        Target inflation for welfare evaluation
    lambda_y : float
        Weight on output gap in loss function

    Returns
    -------
    loss : float
        Welfare loss (sum of squared deviations)
    """
    pi_dev = result.pi - pi_target
    return np.sum(pi_dev**2) + lambda_y * np.sum(result.y**2)


def find_recovery_time(theta: np.ndarray, threshold: float = 0.5) -> Optional[int]:
    """
    Find first quarter when credibility exceeds threshold.

    Returns None if threshold never reached.
    """
    crossings = np.where(theta >= threshold)[0]
    if len(crossings) > 0:
        return int(crossings[0])
    return None


# =============================================================================
# Testing
# =============================================================================

if __name__ == "__main__":
    print("Testing Policy Experiments Module")
    print("=" * 60)

    params = override_params(get_default_params(), {
        'eta': 0.10,
        'k': 3,
        'epsilon': 6.25e-6,
        'gamma': None,
    })

    # Test 1: Shock therapy vs gradualism
    print("\n--- Test: Shock therapy vs gradualism ---")
    T = 80
    shock_path = np.zeros(T)
    shock_path[0:4] = 0.006

    result_shock = simulate_policy_experiment(
        params, T, shock_path, rho_u=0.8,
        initial_theta=0.05, initial_inflation=0.035,
        phi_pi_func=constant_policy(3.5)
    )

    result_gradual = simulate_policy_experiment(
        params, T, shock_path, rho_u=0.8,
        initial_theta=0.05, initial_inflation=0.035,
        phi_pi_func=gradual_policy(1.5, 3.5, 20)
    )

    print(f"Shock therapy: Welfare={compute_welfare(result_shock, 0.005):.4f}, "
          f"Recovery={find_recovery_time(result_shock.theta)}")
    print(f"Gradualism: Welfare={compute_welfare(result_gradual, 0.005):.4f}, "
          f"Recovery={find_recovery_time(result_gradual.theta)}")

    # Test 2: Undershooting
    print("\n--- Test: Undershooting ---")
    T = 80
    shock_path = np.zeros(T)
    shock_path[0:4] = 0.003

    result_standard = simulate_policy_experiment(
        params, T, shock_path, rho_u=0.7,
        initial_theta=0.1, initial_inflation=0.025,
        pi_anchor=0.005, pi_policy=0.005
    )

    result_undershoot = simulate_policy_experiment(
        params, T, shock_path, rho_u=0.7,
        initial_theta=0.1, initial_inflation=0.025,
        pi_anchor=0.005, pi_policy=0.0
    )

    print(f"Standard (2%): Welfare={compute_welfare(result_standard, 0.005):.4f}, "
          f"Recovery={find_recovery_time(result_standard.theta)}")
    print(f"Undershoot (0%): Welfare={compute_welfare(result_undershoot, 0.005):.4f}, "
          f"Recovery={find_recovery_time(result_undershoot.theta)}")

    print("\n" + "=" * 60)
    print("All tests completed!")
