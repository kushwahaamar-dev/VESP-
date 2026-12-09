"""
Forward Simulator
=================
Time integration with transmission delays and seizure detection.
"""

import logging
import numpy as np

from .config import sim_config, physics_config
from .epileptor import Epileptor
from vep_core.models.epileptor import jit, extract_sparse_edges, run_epileptor_loop

logger = logging.getLogger(__name__)


@jit(nopython=True, fastmath=True, cache=True)
def compute_coupling(history, weights, delays, step, buffer_size, coupling_strength):
    """Compute delayed network coupling for all regions."""
    n = weights.shape[0]
    coupling = np.zeros(n)

    curr_idx = step % buffer_size
    current_x1 = history[curr_idx, :]

    for i in range(n):
        c = 0.0
        for j in range(n):
            w = weights[i, j]
            if w > 0:
                hist_idx = (step - delays[i, j]) % buffer_size
                c += w * (history[hist_idx, j] - current_x1[i])
        coupling[i] = coupling_strength * c

    return coupling


class Simulator:
    """Forward simulation engine with transmission delays."""

    def __init__(self, anatomy, sim_cfg=None, phys_cfg=None):
        self.anatomy = anatomy
        self.sim_cfg = sim_cfg or sim_config
        self.phys_cfg = phys_cfg or physics_config

        dt = self.sim_cfg.dt
        v = self.phys_cfg.velocity
        self.delays = np.maximum(0, (anatomy.distances / (v * dt)).astype(np.int32))
        self.max_delay = int(np.max(self.delays)) if self.delays.size > 0 else 0
        self.buffer_size = self.max_delay + 10
        self._edges = extract_sparse_edges(anatomy.weights, self.delays)

        self.model = Epileptor(anatomy.n_regions, self.phys_cfg)
        logger.info(f"Simulator ready: max delay {self.max_delay} steps ({self.max_delay * dt:.1f} ms)")

    def run(self, ez_indices, duration=None):
        """Run simulation with specified epileptogenic zones.

        Returns: time, data, onset_times
        """
        duration = duration if duration is not None else self.sim_cfg.duration
        dt = self.sim_cfg.dt
        n_steps = int(duration / dt)
        n_regions = self.anatomy.n_regions

        self.model.set_epileptogenic_zones(ez_indices)
        logger.info(f"Running {n_steps} steps ({duration} ms)...")

        state = self.model.initial_state()
        history = np.empty((self.buffer_size, n_regions), dtype=np.float64)
        history[:] = state[:, 0]

        downsample = max(1, int(1.0 / dt))
        n_saved = n_steps // downsample
        time = np.linspace(0, duration, n_saved)

        indptr, cols, edge_weights, edge_delays = self._edges
        data, onset_times = run_epileptor_loop(
            state,
            history,
            indptr,
            cols,
            edge_weights,
            edge_delays,
            self.model.x0,
            n_steps,
            dt,
            downsample,
            n_saved,
            self.phys_cfg.coupling,
            self.phys_cfg.Iext1,
            self.phys_cfg.Iext2,
            self.phys_cfg.tau0,
            self.phys_cfg.r,
            self.phys_cfg.noise,
            -1.0,
        )

        n_onset = int(np.sum(onset_times >= 0))
        logger.info(f"Simulation complete: {n_onset} regions recruited")
        return time, data, onset_times

    def save_checkpoint(self, path, time, data, onset_times):
        """Save simulation results."""
        np.savez_compressed(
            path,
            time=time,
            data=data,
            onset_times=onset_times,
            x0=self.model.x0,
            labels=self.anatomy.labels,
        )
        logger.info(f"Saved checkpoint: {path}")

    def load_checkpoint(self, path):
        """Load simulation results."""
        npz = np.load(path, allow_pickle=True)
        logger.info(f"Loaded checkpoint: {path}")
        return npz["time"], npz["data"], npz["onset_times"]
