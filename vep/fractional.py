"""
Fractional-Order Epileptor
==========================
Extends the standard 6D Epileptor with fractional (non-integer) order
derivatives using Grunwald-Letnikov discretization.

Fractional derivatives introduce power-law memory into the dynamics:
the current state depends on the weighted history of the system, not
just the instantaneous rate of change. This captures:
    - Power-law temporal correlations in EEG/SEEG signals
    - Long-memory effects in seizure dynamics
    - Anomalous diffusion in neural tissue
    - More realistic inter-seizure interval distributions

Biological justification:
    Lundstrom et al. (2008) "Fractional differentiation by neocortical
    pyramidal neurons", Nature Neuroscience 11:1335-1342
    — Showed that pyramidal neurons inherently perform fractional-order
    differentiation (alpha ~ 0.1-0.5) of their input signals.

    Teka et al. (2014) "Neuronal spike timing adaptation described with
    a fractional leaky integrate-and-fire model", PLoS Comp Biol 10:e1003526
    — Fractional order naturally produces spike-frequency adaptation and
    power-law firing rate curves without additional slow variables.

Numerical method:
    Grunwald-Letnikov (GL) discretization with short-memory principle.

    The Caputo fractional derivative of order alpha (0 < alpha <= 1):
        D^alpha f(t) = (1/Gamma(1-alpha)) * integral_0^t f'(tau)/(t-tau)^alpha dtau

    GL discretization:
        D^alpha f(t_n) ~ (1/h^alpha) * sum_{j=0}^{min(n,L)} w_j * f(t_{n-j})

    where the GL weights are computed recursively:
        w_0 = 1
        w_j = (1 - (1 + alpha) / j) * w_{j-1}

    The short-memory principle truncates the sum at length L for O(L)
    computation per step instead of O(n).

    Reference: Diethelm, Ford & Freed (2002) "A predictor-corrector approach
    for the numerical solution of fractional differential equations",
    Nonlinear Dynamics 29:3-22.

Usage:
    The FractionalEpileptor class is a drop-in replacement for Epileptor.
    Set alpha < 1.0 to activate fractional dynamics; alpha = 1.0 recovers
    the standard integer-order model exactly.

    Configurable per variable group:
        alpha_fast:  fractional order for x1, y1 (fast population)
        alpha_slow:  fractional order for z (slow permittivity variable)
        alpha_spike: fractional order for x2, y2 (spike-wave population)

    Recommended starting point (from Lundstrom 2008):
        alpha_fast = 1.0   (keep fast dynamics integer-order)
        alpha_slow = 0.8   (fractional slow variable — most impactful)
        alpha_spike = 0.9  (slightly fractional spike-wave)
"""

import numpy as np
from numba import jit
from .epileptor import Epileptor


# ============================================================
# Grunwald-Letnikov Weights (precomputed)
# ============================================================

@jit(nopython=True, cache=True)
def compute_gl_weights(alpha, length):
    """
    Compute Grunwald-Letnikov binomial weights for fractional derivative.

    The GL weights encode the memory kernel of the fractional derivative:
        w_0 = 1
        w_j = (1 - (1 + alpha) / j) * w_{j-1}

    These weights decay as a power law: w_j ~ j^(-alpha-1) / Gamma(-alpha),
    which is the discrete analog of the Caputo kernel t^(-alpha).

    Args:
        alpha:  fractional order (0 < alpha <= 1)
        length: number of weights (memory depth)

    Returns:
        weights: (length,) GL coefficient array
    """
    w = np.zeros(length)
    w[0] = 1.0
    for j in range(1, length):
        w[j] = (1.0 - (1.0 + alpha) / j) * w[j - 1]
    return w


@jit(nopython=True, cache=True)
def gl_fractional_derivative(history, weights, n_used, h_alpha):
    """
    Compute the GL fractional derivative from a history buffer.

    D^alpha f(t_n) = (1/h^alpha) * sum_{j=0}^{n_used-1} w_j * f(t_{n-j})

    Args:
        history: (L, ...) ring buffer of past values, most recent first
        weights: (L,) GL weights
        n_used:  number of history steps actually filled
        h_alpha: h^alpha where h is the step size

    Returns:
        derivative: (...) fractional derivative at current time
    """
    result = np.zeros(history.shape[1])
    for j in range(n_used):
        result += weights[j] * history[j]
    return result / h_alpha


# ============================================================
# Fractional-Order Epileptor
# ============================================================

class FractionalEpileptor(Epileptor):
    """
    Fractional-order Epileptor neural mass model.

    Extends the standard Epileptor by replacing integer-order time
    derivatives with Caputo fractional derivatives of order alpha,
    discretized using the Grunwald-Letnikov scheme.

    The fractional Epileptor replaces:
        dx/dt = f(x)     (integer-order)
    with:
        D^alpha x = f(x)  (fractional-order, 0 < alpha <= 1)

    When alpha = 1.0, the GL weights reduce to [1, -1, 0, 0, ...]
    and the scheme becomes standard Euler, recovering the integer-order
    model exactly.

    When alpha < 1.0, the GL weights decay as a power law, introducing
    memory: the effective derivative at time t depends on the state
    history going back L steps (short-memory principle).

    Physical interpretation:
        - alpha = 1.0: memoryless (Markovian) dynamics
        - alpha = 0.9: short-range memory, slightly broader seizure transitions
        - alpha = 0.7: moderate memory, power-law inter-seizure intervals
        - alpha = 0.5: strong memory, long-tailed seizure statistics

    Args:
        n_regions:    number of brain regions
        config:       PhysicsConfig
        alpha_fast:   fractional order for x1, y1 (default: 1.0)
        alpha_slow:   fractional order for z (default: 0.9)
        alpha_spike:  fractional order for x2, y2 (default: 0.95)
        memory_length: GL history depth in steps (default: 512)
    """

    def __init__(self, n_regions, config=None,
                 alpha_fast=1.0, alpha_slow=0.9, alpha_spike=0.95,
                 memory_length=512, seed=None):
        super().__init__(n_regions, config, seed=seed)

        # Fractional orders per variable group
        self.alpha_fast = float(alpha_fast)    # x1, y1
        self.alpha_slow = float(alpha_slow)    # z
        self.alpha_spike = float(alpha_spike)  # x2, y2
        self.alpha_g = 1.0                     # g (keep integer-order, minor variable)

        # Memory depth (short-memory principle)
        self.memory_length = memory_length

        # Precompute GL weights for each fractional order
        self._w_fast = compute_gl_weights(self.alpha_fast, memory_length)
        self._w_slow = compute_gl_weights(self.alpha_slow, memory_length)
        self._w_spike = compute_gl_weights(self.alpha_spike, memory_length)

        # State history ring buffers: (memory_length, n_regions) per variable
        # Stored in reverse chronological order: index 0 = most recent
        self._history_x1 = None
        self._history_y1 = None
        self._history_z = None
        self._history_x2 = None
        self._history_y2 = None
        self._history_g = None
        self._history_step = 0

        # Track whether we're initialized
        self._initialized = False

    def _init_history(self, state):
        """Initialize history buffers from the initial state."""
        L = self.memory_length
        n = self.n_regions

        self._history_x1 = np.zeros((L, n))
        self._history_y1 = np.zeros((L, n))
        self._history_z = np.zeros((L, n))
        self._history_x2 = np.zeros((L, n))
        self._history_y2 = np.zeros((L, n))
        self._history_g = np.zeros((L, n))

        # Fill history with the initial state (constant past assumption)
        for j in range(L):
            self._history_x1[j] = state[:, 0]
            self._history_y1[j] = state[:, 1]
            self._history_z[j] = state[:, 2]
            self._history_x2[j] = state[:, 3]
            self._history_y2[j] = state[:, 4]
            self._history_g[j] = state[:, 5]

        self._history_step = 0
        self._initialized = True

    def _push_history(self, state):
        """Push current state to front of history (shift older values back)."""
        # Shift everything back by one position
        self._history_x1[1:] = self._history_x1[:-1]
        self._history_y1[1:] = self._history_y1[:-1]
        self._history_z[1:] = self._history_z[:-1]
        self._history_x2[1:] = self._history_x2[:-1]
        self._history_y2[1:] = self._history_y2[:-1]
        self._history_g[1:] = self._history_g[:-1]

        # Insert current state at position 0
        self._history_x1[0] = state[:, 0]
        self._history_y1[0] = state[:, 1]
        self._history_z[0] = state[:, 2]
        self._history_x2[0] = state[:, 3]
        self._history_y2[0] = state[:, 4]
        self._history_g[0] = state[:, 5]

        self._history_step += 1

    def step_fractional(self, state, coupling, dt):
        """
        Single fractional-order integration step using Grunwald-Letnikov.

        The GL scheme for D^alpha x = f(x) gives:
            x(t_n) = h^alpha * f(x(t_n)) - sum_{j=1}^{L} w_j * x(t_{n-j})

        which is rearranged (since w_0 = 1) as:
            x(t_n) = dt^alpha * f(x_current) - sum_{j=1}^{n_used} w_j * x(t_{n-j})

        This is an implicit scheme (x_n appears on both sides through f),
        but we use an explicit predictor: evaluate f at the current state
        and solve for the next state.

        Args:
            state:    (n_regions, 6) current state
            coupling: (n_regions,) coupling from delayed neighbors
            dt:       integration time step

        Returns:
            new_state: (n_regions, 6) updated state
        """
        if not self._initialized:
            self._init_history(state)

        # Number of history steps available
        n_used = min(self._history_step + 1, self.memory_length)

        # Compute the integer-order derivative (RHS of the fractional ODE)
        deriv = self._compute_deriv(state, coupling)

        new_state = np.copy(state)

        # --- x1, y1 (fast population) ---
        h_alpha_fast = dt ** self.alpha_fast
        if self.alpha_fast < 1.0 and n_used > 1:
            # GL: x1_new = h^alpha * f - sum_{j=1}^{n_used} w_j * x1_{n-j}
            mem_x1 = np.zeros(self.n_regions)
            mem_y1 = np.zeros(self.n_regions)
            for j in range(1, n_used):
                mem_x1 += self._w_fast[j] * self._history_x1[j - 1]
                mem_y1 += self._w_fast[j] * self._history_y1[j - 1]
            new_state[:, 0] = h_alpha_fast * deriv[:, 0] - mem_x1
            new_state[:, 1] = h_alpha_fast * deriv[:, 1] - mem_y1
        else:
            new_state[:, 0] = state[:, 0] + dt * deriv[:, 0]
            new_state[:, 1] = state[:, 1] + dt * deriv[:, 1]

        # --- z (slow permittivity) ---
        h_alpha_slow = dt ** self.alpha_slow
        if self.alpha_slow < 1.0 and n_used > 1:
            mem_z = np.zeros(self.n_regions)
            for j in range(1, n_used):
                mem_z += self._w_slow[j] * self._history_z[j - 1]
            new_state[:, 2] = h_alpha_slow * deriv[:, 2] - mem_z
        else:
            new_state[:, 2] = state[:, 2] + dt * deriv[:, 2]

        # --- x2, y2 (spike-wave) ---
        h_alpha_spike = dt ** self.alpha_spike
        if self.alpha_spike < 1.0 and n_used > 1:
            mem_x2 = np.zeros(self.n_regions)
            mem_y2 = np.zeros(self.n_regions)
            for j in range(1, n_used):
                mem_x2 += self._w_spike[j] * self._history_x2[j - 1]
                mem_y2 += self._w_spike[j] * self._history_y2[j - 1]
            new_state[:, 3] = h_alpha_spike * deriv[:, 3] - mem_x2
            new_state[:, 4] = h_alpha_spike * deriv[:, 4] - mem_y2
        else:
            new_state[:, 3] = state[:, 3] + dt * deriv[:, 3]
            new_state[:, 4] = state[:, 4] + dt * deriv[:, 4]

        # --- g (coupling filter, always integer-order) ---
        new_state[:, 5] = state[:, 5] + dt * deriv[:, 5]

        # Clamp and add noise
        new_state = self._clamp_state(new_state)
        new_state = self._add_noise(new_state, dt)

        # Update history
        self._push_history(new_state)

        return new_state

    def get_fractional_info(self):
        """Return a summary of the fractional configuration."""
        return {
            'alpha_fast': self.alpha_fast,
            'alpha_slow': self.alpha_slow,
            'alpha_spike': self.alpha_spike,
            'memory_length': self.memory_length,
            'is_fractional': (
                self.alpha_fast < 1.0 or
                self.alpha_slow < 1.0 or
                self.alpha_spike < 1.0
            ),
        }

    def reset_history(self):
        """Reset the GL history buffers (call before re-running simulation)."""
        self._initialized = False
        self._history_step = 0
