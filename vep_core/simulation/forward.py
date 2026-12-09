"""
Forward Simulation Engine
=========================
High-Performance Time-Integration with Transmission Delays.
"""

import logging
import numpy as np

from ..config import default_physics, default_sim, PhysicsConfig, SimConfig
from ..models.epileptor import Epileptor, extract_sparse_edges, run_epileptor_loop
from vep.simulator import compute_coupling as compute_delay_coupling

logger = logging.getLogger(__name__)


class ForwardSimulator:
    def __init__(
        self,
        weights,
        lengths,
        n_regions,
        phys_config: PhysicsConfig = default_physics,
        sim_config: SimConfig = default_sim,
    ):
        self.weights = weights
        self.lengths = lengths
        self.n_regions = n_regions
        self.phys_config = phys_config
        self.sim_config = sim_config
        self.model = Epileptor(n_regions, config=phys_config)

        velocity = self.phys_config.conduction_velocity
        dt = self.sim_config.dt

        self.delays = np.maximum(0, (lengths / (velocity * dt)).astype(np.int32))
        self.max_delay_steps = int(np.max(self.delays)) if self.delays.size > 0 else 0
        self.buffer_size = self.max_delay_steps + 10
        self._edges = extract_sparse_edges(weights, self.delays)

        max_len = float(np.max(lengths)) if lengths.size > 0 else 0.0
        logger.info(f"Max Delay: {max_len/velocity:.1f}ms ({self.max_delay_steps} steps)")

    def run(self, x0_parameters, duration=None):
        """Execute the simulation with delays."""
        if duration is None:
            duration = self.sim_config.duration

        dt = self.sim_config.dt
        steps = int(duration / dt)

        logger.info("Running HPCI kernel (Delays enabled, JIT compiled)...")

        self.model.set_epileptogenicity(x0_parameters)
        current_state = self.model.initial_state()

        history_x1 = np.empty((self.buffer_size, self.n_regions), dtype=np.float64)
        history_x1[:] = current_state[:, 0]

        downsample = max(1, int(2.0 / dt))
        n_saved = steps // downsample
        saved_time = np.linspace(0, duration, n_saved)

        indptr, cols, edge_weights, edge_delays = self._edges
        saved_data, onset_times = run_epileptor_loop(
            current_state,
            history_x1,
            indptr,
            cols,
            edge_weights,
            edge_delays,
            self.model.param_x0,
            steps,
            dt,
            downsample,
            n_saved,
            self.phys_config.global_coupling,
            self.phys_config.Iext1,
            self.phys_config.Iext2,
            self.phys_config.tau0,
            self.phys_config.r,
            self.phys_config.noise_sig,
            -1.2,
        )

        return saved_time, saved_data, onset_times

    def save_checkpoint(self, path, time, history, onset_times):
        """Save simulation results to compressed NPZ."""
        np.savez_compressed(path, time=time, history=history, onset_times=onset_times)
        logger.info(f"Checkpoint saved: {path}")

    def load_checkpoint(self, path):
        """Load simulation results."""
        if not path.endswith(".npz"):
            path += ".npz"
        data = np.load(path)
        logger.info(f"Checkpoint loaded: {path}")
        return data["time"], data["history"], data["onset_times"]
