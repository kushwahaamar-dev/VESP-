"""
The Epileptor Neural Mass Model (High-Performance Kernel)
=========================================================
JIT-compiled implementation of the 6D system using Numba.
"""

import numpy as np

try:
    from numba import jit
except ImportError:  # pragma: no cover - fallback when numba is unavailable
    def jit(*_args, **_kwargs):
        def _decorator(fn):
            return fn
        return _decorator

from ..config import default_physics, PhysicsConfig


@jit(nopython=True, fastmath=True, cache=True)
def dfun(state, coupling, param_x0, I_ext1, I_ext2, r_timescale, tau0):
    """Compute derivatives (deterministic part) for the 6D Epileptor."""
    n = state.shape[0]
    d_state = np.empty((n, 6), dtype=np.float64)

    for i in range(n):
        x1 = state[i, 0]
        y1 = state[i, 1]
        z = state[i, 2]
        x2 = state[i, 3]
        y2 = state[i, 4]
        g = state[i, 5]

        x1_sq = x1 * x1
        x2_sq = x2 * x2

        d_state[i, 0] = y1 - x1_sq * x1 + 3.0 * x1_sq - z + I_ext1 + coupling[i]
        d_state[i, 1] = 1.0 - 5.0 * x1_sq - y1
        d_state[i, 2] = r_timescale * (4.0 * (x1 - param_x0[i]) - z)
        d_state[i, 3] = -y2 + x2 - x2_sq * x2 + I_ext2 + 0.002 * g - 0.3 * (z - 3.5)
        d_state[i, 4] = (-y2 + x2_sq * x2_sq) / tau0
        d_state[i, 5] = -0.01 * (g - 0.1 * x1)

    return d_state


def extract_sparse_edges(weights, delays):
    """Extract CSR-format non-zero connectivity edges (w > 0) for fast coupling."""
    n = weights.shape[0]
    rows, cols = np.nonzero(weights > 0)
    indptr = np.zeros(n + 1, dtype=np.int32)
    np.add.at(indptr[1:], rows, 1)
    np.cumsum(indptr, out=indptr)
    cols = cols.astype(np.int32)
    edge_weights = np.ascontiguousarray(weights[rows, cols], dtype=np.float64)
    edge_delays = np.ascontiguousarray(delays[rows, cols], dtype=np.int32)
    return indptr, cols, edge_weights, edge_delays


@jit(nopython=True, fastmath=True, cache=True)
def run_epileptor_loop(
    state,
    history,
    indptr,
    cols,
    edge_weights,
    edge_delays,
    x0,
    n_steps,
    dt,
    downsample,
    n_saved,
    global_coupling,
    Iext1,
    Iext2,
    tau0,
    r,
    noise_sig,
    onset_threshold,
):
    """Fused Numba integration loop with CSR delayed coupling and onset tracking."""
    n = state.shape[0]
    buffer_size = history.shape[0]
    data = np.zeros((n_saved, n), dtype=np.float32)
    onset_times = np.full(n, -1.0, dtype=np.float64)
    noise_amp = noise_sig * np.sqrt(dt)
    inv_tau0 = 1.0 / tau0

    for t in range(n_steps):
        curr_idx = t % buffer_size
        next_idx = (t + 1) % buffer_size
        save_step = (t % downsample == 0)
        save_idx = t // downsample
        do_save = save_step and (save_idx < n_saved)
        t_ms = t * dt

        for i in range(n):
            x1_curr = history[curr_idx, i]
            c = 0.0
            w_sum = 0.0
            start = indptr[i]
            end = indptr[i + 1]
            for e in range(start, end):
                hist_idx = curr_idx - edge_delays[e]
                if hist_idx < 0:
                    hist_idx += buffer_size
                w = edge_weights[e]
                c += w * history[hist_idx, cols[e]]
                w_sum += w
            coupling_i = global_coupling * (c - w_sum * x1_curr)

            x1 = state[i, 0]
            y1 = state[i, 1]
            z = state[i, 2]
            x2 = state[i, 3]
            y2 = state[i, 4]
            g = state[i, 5]

            x1_sq = x1 * x1
            x2_sq = x2 * x2

            dx1 = y1 - x1_sq * x1 + 3.0 * x1_sq - z + Iext1 + coupling_i
            dy1 = 1.0 - 5.0 * x1_sq - y1
            dz = r * (4.0 * (x1 - x0[i]) - z)
            dx2 = -y2 + x2 - x2_sq * x2 + Iext2 + 0.002 * g - 0.3 * (z - 3.5)
            dy2 = (-y2 + x2_sq * x2_sq) * inv_tau0
            dg = -0.01 * (g - 0.1 * x1)

            nx1 = x1 + dx1 * dt
            ny1 = y1 + dy1 * dt
            nz = z + dz * dt
            nx2 = x2 + dx2 * dt
            ny2 = y2 + dy2 * dt
            ng = g + dg * dt

            if noise_amp > 0.0:
                nx1 += np.random.normal(0.0, noise_amp)
                nx2 += np.random.normal(0.0, noise_amp)

            state[i, 0] = nx1
            state[i, 1] = ny1
            state[i, 2] = nz
            state[i, 3] = nx2
            state[i, 4] = ny2
            state[i, 5] = ng

            history[next_idx, i] = nx1

            if nx1 > onset_threshold and onset_times[i] < 0.0:
                onset_times[i] = t_ms

            if do_save:
                data[save_idx, i] = np.float32(nx1)

    return data, onset_times


class Epileptor:
    def __init__(self, n_regions, config: PhysicsConfig = default_physics):
        self.n_regions = n_regions
        self.config = config
        self.param_x0 = np.ones(n_regions) * self.config.x0_critical

    def set_epileptogenicity(self, x0):
        self.param_x0 = np.asarray(x0, dtype=np.float64)

    def initial_state(self):
        state = np.zeros((self.n_regions, 6), dtype=np.float64)
        state[:, 0] = -1.6 + np.random.normal(0, 0.1, self.n_regions)
        state[:, 1] = -10.0
        state[:, 2] = 3.0
        state[:, 3] = -1.5
        state[:, 4] = 0.0
        state[:, 5] = 0.0
        return state

    def integrate_step(self, state, coupling, dt=None):
        """Euler-Maruyama step (Python wrapper around JIT kernel)."""
        if dt is None:
            dt = 0.05

        derivs = dfun(
            state,
            coupling,
            self.param_x0,
            self.config.Iext1,
            self.config.Iext2,
            self.config.r,
            self.config.tau0,
        )

        sig = self.config.noise_sig
        state += derivs * dt
        if sig > 0.0:
            noise_scale = sig * np.sqrt(dt)
            noise = np.random.normal(0.0, noise_scale, (self.n_regions, 2))
            state[:, 0] += noise[:, 0]
            state[:, 3] += noise[:, 1]

        return state
