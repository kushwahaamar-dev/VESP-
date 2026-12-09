"""
Epileptor Neural Mass Model
===========================
6D model of seizure dynamics with Numba JIT acceleration.
Based on Jirsa et al. (2014) and TVB implementation.
"""

import numpy as np
from .config import physics_config
from vep_core.models.epileptor import dfun as _dfun


def epileptor_dfun(state, coupling, x0, Iext1, Iext2, tau0, r):
    """Compute derivatives for the 6D Epileptor model."""
    return _dfun(state, coupling, x0, Iext1, Iext2, r, tau0)


class Epileptor:
    """Epileptor neural mass model with network coupling."""

    def __init__(self, n_regions, config=None):
        self.n_regions = n_regions
        self.config = config or physics_config
        self.x0 = np.ones(n_regions, dtype=np.float64) * self.config.x0_healthy

    def set_epileptogenic_zones(self, indices, x0_value=None):
        """Mark regions as epileptogenic."""
        if x0_value is None:
            x0_value = self.config.x0_ez
        self.x0[indices] = x0_value

    def initial_state(self):
        """Generate initial conditions (interictal state)."""
        state = np.zeros((self.n_regions, 6), dtype=np.float64)
        state[:, 0] = -1.6 + np.random.normal(0, 0.05, self.n_regions)
        state[:, 1] = -10.0
        state[:, 2] = 3.0
        state[:, 3] = -1.0
        state[:, 4] = 0.0
        state[:, 5] = 0.0
        return state

    def step(self, state, coupling, dt):
        """Single Euler-Maruyama integration step."""
        deriv = epileptor_dfun(
            state,
            coupling,
            self.x0,
            self.config.Iext1,
            self.config.Iext2,
            self.config.tau0,
            self.config.r,
        )
        new_state = state + deriv * dt
        noise_amp = self.config.noise * np.sqrt(dt)
        if noise_amp > 0.0:
            new_state[:, 0] += np.random.normal(0, noise_amp, self.n_regions)
            new_state[:, 3] += np.random.normal(0, noise_amp, self.n_regions)
        return new_state
