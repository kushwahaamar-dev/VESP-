"""
Epileptor Neural Mass Model
===========================
6D model of seizure dynamics with Numba JIT acceleration.

Based on:
    Jirsa et al. (2014) "On the nature of seizure dynamics", Brain 137(8):2210-2230
    Proix et al. (2014) "Permittivity coupling across brain regions", J. Neurosci. 34(45):15009-15021
    Jirsa et al. (2017) "The Virtual Epileptic Patient", NeuroImage 145:377-388
    El Houssaini et al. (2020) "Systematic mathematical analysis of Epileptor", eNeuro 7(2)
    Wang et al. (2025) "Virtual brain twins for stimulation", Nat. Comp. Sci. 5:754-768

Key corrections from paper:
    - Coupling enters the SLOW permittivity variable z (not fast x1)
    - Noise is additive on x2 and y2 with variance 0.0025 (std=0.05)
    - LFP signal is defined as -x1 + x2
"""

import numpy as np
from numba import jit
from .config import physics_config


@jit(nopython=True, fastmath=True, cache=True)
def epileptor_dfun(state, coupling, x0, Iext1, Iext2, r, tau2,
                   a, b, c, d, aa, bb, slope, tt):
    """
    Compute derivatives for the 6D Epileptor model.

    State variables per region: [x1, y1, z, x2, y2, g]
        x1, y1 : fast population (seizure discharges)
        z      : slow permittivity variable (controls seizure on/off)
        x2, y2 : spike-wave population (intermediate timescale)
        g      : low-pass filtered drive from x1 into population 2

    Equations (Jirsa et al. 2014, Brain 137:2210, Eq. 1-6; network coupling in
    the permittivity variable per Jirsa et al. 2017, NeuroImage 145:377):

        dx1/dt = tt * (y1 - z + Iext1 + f1(x1,x2,z) * x1)
        dy1/dt = tt * (c - d*x1^2 - y1)
        dz/dt  = tt * r * (h(x1,z) - z - coupling)
        dx2/dt = tt * (-y2 + x2 - x2^3 + Iext2 + bb*g - 0.3*(z - 3.5))
        dy2/dt = tt * (-y2 + f2(x2)) / tau2
        dg/dt  = tt * (-0.01 * (g - 0.1*x1))

    with the piecewise nonlinearities

        f1 = -a*x1^2 + b*x1                     if x1 <  0   (interictal)
           = slope - x2 + 0.6*(z - 4)^2         if x1 >= 0   (ictal)

        f2 = 0                                  if x2 <  -0.25
           = aa * (x2 + 0.25)                   if x2 >= -0.25

        h  = 4*(x1 - x0) - 0.1*z^7              if z < 0    (keeps z bounded below)
           = 4*(x1 - x0)                        if z >= 0

    ``coupling`` is the already-scaled permittivity coupling term
    ``K * Σ_j w_ij * (x1_j(t-τ) - x1_i)``. It enters with a MINUS sign and sits
    inside ``r*()`` so it acts on the slow timescale: when neighbour j seizes,
    x1_j rises, coupling > 0, so -coupling drives z down and region i is
    recruited. TVB writes the same term as ``+Ks*c_pop1``, i.e. our
    ``coupling == -Ks * c_pop1``.

    Verified against ``tvb.simulator.models.Epileptor`` to machine precision by
    ``tests/test_tvb_equivalence.py``.
    """
    n = state.shape[0]
    dx = np.zeros((n, 6))

    x1 = state[:, 0]
    y1 = state[:, 1]
    z  = state[:, 2]
    x2 = state[:, 3]
    y2 = state[:, 4]
    g  = state[:, 5]

    for i in range(n):
        # Population 1 — piecewise f1 switches at x1 = 0
        if x1[i] < 0.0:
            f1 = -a * x1[i] ** 2 + b * x1[i]
        else:
            f1 = slope - x2[i] + 0.6 * (z[i] - 4.0) ** 2
        dx[i, 0] = tt * (y1[i] - z[i] + Iext1 + f1 * x1[i])

        # Slow permittivity variable — the z^7 branch only engages below zero
        h = 4.0 * (x1[i] - x0[i])
        if z[i] < 0.0:
            h -= 0.1 * z[i] ** 7
        dx[i, 2] = tt * r * (h - z[i] - coupling[i])

        # Population 2 — piecewise f2 switches at x2 = -0.25
        if x2[i] < -0.25:
            f2 = 0.0
        else:
            f2 = aa * (x2[i] + 0.25)
        dx[i, 4] = tt * (-y2[i] + f2) / tau2

    dx[:, 1] = tt * (c - d * x1**2 - y1)
    dx[:, 3] = tt * (-y2 + x2 - x2**3 + Iext2 + bb * g - 0.3 * (z - 3.5))
    dx[:, 5] = tt * (-0.01 * (g - 0.1 * x1))

    return dx


@jit(nopython=True, fastmath=True, cache=True)
def epileptor_dfun_with_stimulation(state, coupling, x0, Iext1, Iext2, r, tau2,
                                    a, b, c, d, aa, bb, slope, tt,
                                    stim_current):
    """
    Epileptor with external stimulation current on z.

    Paper (Jirsa et al. 2017): "a rectangular function in time was applied
    on the z variable of the stimulated region (amplitude: 0.5, length: 2s)."

    stim_current: (n_regions,) array of stimulation current to add to dz/dt
    """
    dx = epileptor_dfun(state, coupling, x0, Iext1, Iext2, r, tau2,
                        a, b, c, d, aa, bb, slope, tt)

    # Stimulation pushes z DOWN (subtract) to promote seizure onset.
    # Scaled by r to stay on the slow timescale — consistent with
    # the coupling convention inside r*().
    n = state.shape[0]
    for i in range(n):
        dx[i, 2] -= tt * r * stim_current[i]

    return dx


class Epileptor:
    """
    Epileptor neural mass model with permittivity network coupling.

    Implements the full 6D Epileptor (Jirsa et al. 2014) with:
        - Saddle-node bifurcation at x0_c ≈ -2.05
        - Permittivity coupling through z (Proix et al. 2014)
        - Additive noise on x2 and y2 (variance 0.0025)
        - Stimulation support on z variable
    """

    def __init__(self, n_regions, config=None, seed=None):
        self.n_regions = n_regions
        self.config = config or physics_config

        # Excitability parameters: x0 < x0_c → healthy, x0 > x0_c → epileptogenic
        self.x0 = np.ones(n_regions) * self.config.x0_healthy

        # Stimulation state
        self._stim_current = np.zeros(n_regions)

        # All stochasticity flows through this generator. Pass a seed to make a
        # run reproducible; seed=None draws from OS entropy.
        self.seed = seed
        self.rng = np.random.default_rng(seed)

    def set_epileptogenic_zones(self, indices, x0_value=None):
        """
        Mark regions as epileptogenic by setting x0 above critical threshold.

        Args:
            indices: region indices to set as EZ
            x0_value: excitability value (default: config.x0_ez = -1.6)
        """
        if x0_value is None:
            x0_value = self.config.x0_ez
        self.x0[indices] = x0_value

    def set_propagation_zones(self, indices, x0_value=None):
        """Mark regions as propagation zone (elevated but sub-threshold excitability)."""
        if x0_value is None:
            x0_value = self.config.x0_pz
        self.x0[indices] = x0_value

    def set_excitability_map(self, x0_map):
        """Set the full excitability map directly (e.g. from Bayesian inference)."""
        assert len(x0_map) == self.n_regions
        self.x0 = np.array(x0_map, dtype=np.float64)

    def set_stimulation(self, indices, amplitude=None):
        """
        Enable stimulation on specified regions.

        Paper: rectangular pulse on z variable (amplitude 0.5, duration 2s).
        Call clear_stimulation() to stop.
        """
        if amplitude is None:
            amplitude = self.config.stim_amplitude
        self._stim_current[:] = 0.0
        self._stim_current[indices] = amplitude

    def clear_stimulation(self):
        """Stop all stimulation."""
        self._stim_current[:] = 0.0

    # Canonical interictal starting point, inside TVB's documented
    # state_variable_range for every variable (notably z ∈ [2, 5]).
    INTERICTAL_STATE = (-1.6, -10.0, 3.0, -1.0, 0.0, 0.0)

    def initial_state(self):
        """
        Generate initial conditions at the interictal (resting) state.

        All regions start from the same canonical point. Whether a region seizes
        is set by its excitability x0, not by its initial z — an epileptogenic
        node (x0 > x0_c) has no stable interictal equilibrium and departs on its
        own, which is the whole point of the bifurcation.

        An earlier version initialised z at the nullcline value 4*(x1 - x0) per
        region. For an epileptogenic node that evaluates to z ≈ 0, which sits on
        the boundary of the stiff -0.1*z^7 branch and diverges within a few
        milliseconds at any timestep. State clamping hid the divergence rather
        than preventing it.
        """
        state = np.zeros((self.n_regions, 6), dtype=np.float64)
        state[:, :] = np.asarray(self.INTERICTAL_STATE)

        # Small perturbations for symmetry breaking
        state[:, 0] += self.rng.normal(0, 0.05, self.n_regions)

        return state

    def _params(self):
        """Physics parameters in the order epileptor_dfun expects them."""
        cfg = self.config
        return (cfg.Iext1, cfg.Iext2, cfg.r, cfg.tau2,
                cfg.a, cfg.b, cfg.c, cfg.d, cfg.aa, cfg.bb, cfg.slope, cfg.tt)

    def _compute_deriv(self, state, coupling):
        """Compute derivatives, with or without stimulation."""
        if np.any(self._stim_current != 0.0):
            return epileptor_dfun_with_stimulation(
                state, coupling, self.x0, *self._params(), self._stim_current
            )
        return epileptor_dfun(state, coupling, self.x0, *self._params())

    def _add_noise(self, state, dt):
        """
        Apply additive noise to x2 and y2.

        Paper: "Additive white Gaussian noise was introduced in the variables
        x2 and y2 with mean 0 and variance 0.0025." → std = 0.05
        Euler-Maruyama: noise ~ N(0, σ * sqrt(dt))
        """
        noise_amp = self.config.noise_std * np.sqrt(dt)
        state[:, 3] += self.rng.normal(0, noise_amp, self.n_regions)
        state[:, 4] += self.rng.normal(0, noise_amp, self.n_regions)
        return state

    def _clamp_state(self, state):
        """
        Optionally clamp state variables to a plausible box.

        This was introduced to contain a runaway produced by an incorrect
        dy2/dt. The canonical f2 is bounded and the -0.1*z^7 branch keeps z from
        diverging downward, so clamping is unnecessary and biases the dynamics —
        it is disabled unless config.clamp_state is set.
        """
        if not self.config.clamp_state:
            return state
        state[:, 0] = np.clip(state[:, 0], -4.0, 4.0)    # x1
        state[:, 1] = np.clip(state[:, 1], -20.0, 10.0)   # y1
        state[:, 2] = np.clip(state[:, 2], -2.0, 12.0)    # z
        state[:, 3] = np.clip(state[:, 3], -4.0, 4.0)     # x2
        state[:, 4] = np.clip(state[:, 4], -4.0, 4.0)     # y2
        state[:, 5] = np.clip(state[:, 5], -2.0, 2.0)     # g
        return state

    def step(self, state, coupling, dt):
        """
        Single Euler-Maruyama integration step.

        Uses: x(t+dt) = x(t) + f(x)*dt + noise
        """
        deriv = self._compute_deriv(state, coupling)
        new_state = state + deriv * dt
        new_state = self._clamp_state(new_state)
        return self._add_noise(new_state, dt)

    def step_heun(self, state, coupling, dt):
        """
        Heun's method (improved Euler / stochastic RK2) integration step.

        Heun's method evaluates the derivative at both the current point
        and a predicted point, then averages:
            k1 = f(x_n)
            x_pred = x_n + dt * k1
            k2 = f(x_pred)
            x_{n+1} = x_n + (dt/2) * (k1 + k2) + noise

        This gives second-order accuracy for the deterministic part while
        maintaining the same noise model as Euler-Maruyama.

        Reference: Proix et al. (2014) used Heun's method for the Epileptor.
        """
        k1 = self._compute_deriv(state, coupling)
        state_pred = self._clamp_state(state + dt * k1)
        k2 = self._compute_deriv(state_pred, coupling)
        new_state = state + (dt / 2.0) * (k1 + k2)
        new_state = self._clamp_state(new_state)
        return self._add_noise(new_state, dt)

    @staticmethod
    def compute_lfp(state):
        """
        Compute Local Field Potential from state variables.

        Paper (Jirsa et al. 2017): "The LFP is the directed sum of
        discharges, -x1 + x2."
        """
        return -state[:, 0] + state[:, 3]
