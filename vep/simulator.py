"""
Forward Simulator
=================
Time integration with permittivity coupling, transmission delays,
stimulation, bandpass filtering, and seizure detection.

Based on:
    Jirsa et al. (2017) — Numerical Methods section
    Proix et al. (2014) — Permittivity coupling formulation
"""

import numpy as np
from numba import jit
from tqdm import tqdm
import logging

from .config import sim_config, physics_config, filter_config
from .epileptor import Epileptor

logger = logging.getLogger(__name__)


@jit(nopython=True, fastmath=True, cache=True)
def compute_coupling(history, weights, delays, step, buffer_size, coupling_strength):
    """
    Compute delayed permittivity coupling for all regions.

    Implements: C_i = K * Σ_j w_ij * (x1_j(t - τ_ij) - x1_i(t))

    This coupling value is added to the dz/dt equation (permittivity coupling),
    NOT to dx1/dt. The slow permittivity variable z mediates realistic
    seizure propagation timescales.

    Reference: Proix et al. (2014), Jirsa et al. (2017) Eq. 7-8.

    Args:
        history: (buffer_size, n_regions) ring buffer of x1 values
        weights: (n, n) structural connectivity matrix (normalized)
        delays:  (n, n) delay matrix in time steps
        step:    current integration step
        buffer_size: ring buffer length
        coupling_strength: global coupling K

    Returns:
        coupling: (n,) coupling contribution to dz/dt for each region
    """
    n = weights.shape[0]
    coupling = np.zeros(n)

    curr_idx = step % buffer_size
    current_x1 = history[curr_idx, :]

    for i in range(n):
        c = 0.0
        for j in range(n):
            w = weights[i, j]
            if w > 0:
                delay = delays[i, j]
                hist_idx = (step - delay) % buffer_size
                delayed_x1 = history[hist_idx, j]
                c += w * (delayed_x1 - current_x1[i])
        coupling[i] = coupling_strength * c

    return coupling


def bandpass_filter(signal, fs, low_freq, high_freq, order=5):
    """
    Apply Butterworth bandpass filter.

    Paper: "a bandpass Butterworth filter of order 5, with cut-off
    frequencies of 0.16 Hz and 97 Hz at -3 dB."

    Args:
        signal: (T, N) time series array
        fs: sampling frequency (Hz)
        low_freq: low cut-off (Hz)
        high_freq: high cut-off (Hz)
        order: filter order

    Returns:
        filtered: (T, N) filtered signal
    """
    from scipy.signal import butter, sosfiltfilt

    nyq = 0.5 * fs
    low = low_freq / nyq
    high = high_freq / nyq

    # Clamp to valid Butterworth range
    low = max(low, 1e-5)
    high = min(high, 1.0 - 1e-5)

    if low >= high:
        logger.warning("Filter frequencies invalid, skipping filter")
        return signal

    sos = butter(order, [low, high], btype='band', output='sos')

    if signal.ndim == 1:
        return sosfiltfilt(sos, signal)
    else:
        filtered = np.zeros_like(signal)
        for col in range(signal.shape[1]):
            filtered[:, col] = sosfiltfilt(sos, signal[:, col])
        return filtered


def auto_detect_propagation_zone(weights, ez_indices, weight_threshold=0.01, max_pz=8):
    """
    Identify propagation zone from structural connectivity neighbors of EZ.

    Paper (Proix et al. 2017, Brain): The propagation zone consists of regions
    with strong structural connections to the EZ that receive sufficient
    excitatory drive to be recruited during a seizure.

    Paper (Wang et al. 2023, Sci. Transl. Med.): PZ regions are identified as
    the strongest connectivity neighbors of the EZ, filtered by a minimum
    connection weight threshold.

    Args:
        weights:          (N, N) structural connectivity matrix
        ez_indices:       list of EZ region indices
        weight_threshold: minimum connection weight to qualify as PZ
        max_pz:           maximum number of PZ regions

    Returns:
        pz_indices: list of PZ region indices (sorted by total EZ connection strength)
    """
    ez_set = set(ez_indices)
    n = weights.shape[0]

    # Score each non-EZ region by its total connectivity to EZ regions
    pz_scores = {}
    for j in range(n):
        if j in ez_set:
            continue
        total_ez_weight = sum(weights[j, i] + weights[i, j] for i in ez_indices)
        if total_ez_weight > weight_threshold:
            pz_scores[j] = total_ez_weight

    # Sort by descending connectivity to EZ
    sorted_pz = sorted(pz_scores.keys(), key=lambda x: pz_scores[x], reverse=True)
    return sorted_pz[:max_pz]


class Simulator:
    """
    Forward simulation engine with permittivity coupling and transmission delays.

    Features:
        - Permittivity coupling (coupling on slow z variable)
        - Transmission delays via ring buffer
        - Stimulation support (rectangular pulse on z)
        - LFP output (-x1 + x2) per the paper
        - Optional bandpass filtering
        - Seizure onset detection and recruitment tracking
    """

    def __init__(self, anatomy, sim_cfg=None, phys_cfg=None, filt_cfg=None,
                 seed=None):
        self.anatomy = anatomy
        self.sim_cfg = sim_cfg or sim_config
        self.phys_cfg = phys_cfg or physics_config
        self.filt_cfg = filt_cfg or filter_config
        self.seed = seed

        # Compute delay matrix (in integration steps)
        dt = self.sim_cfg.dt
        v = self.phys_cfg.velocity
        self.delays = (anatomy.distances / (v * dt)).astype(np.int32)
        self.max_delay = max(1, int(np.max(self.delays)))
        self.buffer_size = self.max_delay + 10

        # Model — use FractionalEpileptor when integrator is 'fractional'
        if self.sim_cfg.integrator == 'fractional':
            from .fractional import FractionalEpileptor
            self.model = FractionalEpileptor(
                anatomy.n_regions, self.phys_cfg,
                alpha_fast=self.phys_cfg.alpha_fast,
                alpha_slow=self.phys_cfg.alpha_slow,
                alpha_spike=self.phys_cfg.alpha_spike,
                memory_length=self.phys_cfg.frac_memory_length,
                seed=seed,
            )
            logger.info(
                f"Fractional Epileptor: alpha_fast={self.phys_cfg.alpha_fast}, "
                f"alpha_slow={self.phys_cfg.alpha_slow}, "
                f"alpha_spike={self.phys_cfg.alpha_spike}, "
                f"memory={self.phys_cfg.frac_memory_length}"
            )
        else:
            self.model = Epileptor(anatomy.n_regions, self.phys_cfg, seed=seed)

        logger.info(
            f"Simulator ready: {anatomy.n_regions} regions, "
            f"max delay {self.max_delay} steps ({self.max_delay * dt:.1f} ms)"
        )

    def run(self, ez_indices, pz_indices=None, duration=None,
            stim_indices=None, stim_start=None, stim_end=None,
            apply_filter=None, x0_map=None):
        """
        Run full forward simulation.

        Args:
            ez_indices: list of EZ region indices
            pz_indices: optional list of PZ region indices
            duration: simulation time in ms (default: config)
            stim_indices: regions to stimulate (optional)
            stim_start: stimulation start time in ms
            stim_end: stimulation end time in ms
            apply_filter: apply bandpass filter to output (default: config)
            x0_map: full excitability map (overrides ez/pz indices if given)

        Returns:
            time:        (T,)    time vector in ms
            lfp:         (T, N)  LFP signal (-x1 + x2) per region
            raw_state:   (T, N, 6) full state if needed, or None
            onset_times: (N,)    seizure onset time per region (-1 = none)
        """
        duration = duration or self.sim_cfg.duration
        dt = self.sim_cfg.dt
        n_steps = int(duration / dt)
        n_regions = self.anatomy.n_regions

        # Set excitability
        if x0_map is not None:
            self.model.set_excitability_map(x0_map)
        else:
            self.model.set_epileptogenic_zones(ez_indices)
            if pz_indices is not None:
                self.model.set_propagation_zones(pz_indices)
            elif ez_indices:
                # Auto-detect PZ from connectivity (Proix et al. 2017):
                # Strongest structural connectivity neighbors of EZ regions
                # that exceed a minimum connection weight threshold.
                auto_pz = auto_detect_propagation_zone(
                    self.anatomy.weights, ez_indices
                )
                if auto_pz:
                    self.model.set_propagation_zones(auto_pz)
                    pz_labels = [self.anatomy.labels[i] for i in auto_pz]
                    logger.info(f"Auto-detected PZ: {pz_labels}")

        logger.info(f"Running {n_steps} steps ({duration} ms), {n_regions} regions...")

        # Initialize
        state = self.model.initial_state()
        history = np.zeros((self.buffer_size, n_regions), dtype=np.float64)
        history[:] = state[:, 0]  # Fill buffer with initial x1

        # Output storage (downsample: save every ~1ms)
        downsample = max(1, int(1.0 / dt))
        n_saved = n_steps // downsample
        lfp_data = np.zeros((n_saved, n_regions), dtype=np.float32)
        x1_data = np.zeros((n_saved, n_regions), dtype=np.float32)
        time = np.linspace(0, duration, n_saved)

        # Onset detection — Paper (Proix et al. 2017): seizure onset is defined
        # as the time when x1 crosses above the critical threshold sustainably.
        # We use a two-stage detector: x1 must exceed threshold AND remain
        # elevated for a minimum duration (debounce) to avoid false triggers
        # from noise transients.
        onset_times = np.full(n_regions, -1.0)
        onset_threshold = -1.0  # x1 above this → candidate seizure activity
        onset_debounce = int(5.0 / dt)  # 5ms sustained above threshold
        onset_counter = np.zeros(n_regions, dtype=np.int32)

        # Stimulation timing (convert ms → steps)
        stim_active = stim_indices is not None and len(stim_indices) > 0
        if stim_active:
            stim_start_step = int((stim_start or 500.0) / dt)
            stim_end_step = int((stim_end or (stim_start or 500.0) + self.phys_cfg.stim_duration) / dt)
        else:
            stim_start_step = stim_end_step = -1

        # Integration loop
        for t in tqdm(range(n_steps), desc="Simulating", mininterval=0.5):
            # Handle stimulation on/off
            if stim_active:
                if t == stim_start_step:
                    self.model.set_stimulation(stim_indices)
                    logger.info(f"  Stimulation ON at {t * dt:.0f} ms")
                elif t == stim_end_step:
                    self.model.clear_stimulation()
                    logger.info(f"  Stimulation OFF at {t * dt:.0f} ms")

            # Compute permittivity coupling
            coupling = compute_coupling(
                history, self.anatomy.weights, self.delays,
                t, self.buffer_size, self.phys_cfg.coupling
            )

            # Step the Epileptor model
            if self.sim_cfg.integrator == 'fractional':
                state = self.model.step_fractional(state, coupling, dt)
            elif self.sim_cfg.integrator == 'heun':
                state = self.model.step_heun(state, coupling, dt)
            else:
                state = self.model.step(state, coupling, dt)

            # Update history ring buffer with x1
            idx = (t + 1) % self.buffer_size
            history[idx, :] = state[:, 0]

            # Detect seizure onsets (debounced: must stay above threshold
            # for onset_debounce steps to count as true onset)
            above = state[:, 0] > onset_threshold
            onset_counter[above & (onset_times < 0)] += 1
            onset_counter[~above & (onset_times < 0)] = 0
            triggered = (onset_counter >= onset_debounce) & (onset_times < 0)
            onset_times[triggered] = (t - onset_debounce) * dt

            # Store downsampled output
            if t % downsample == 0:
                save_idx = t // downsample
                if save_idx < n_saved:
                    # LFP = -x1 + x2 (Paper: "directed sum of discharges")
                    lfp_data[save_idx] = Epileptor.compute_lfp(state).astype(np.float32)
                    x1_data[save_idx] = state[:, 0].astype(np.float32)

        # Statistics
        n_onset = int(np.sum(onset_times > 0))
        logger.info(f"Simulation complete: {n_onset}/{n_regions} regions recruited")

        # Apply bandpass filter if requested
        should_filter = apply_filter if apply_filter is not None else self.filt_cfg.enabled
        if should_filter:
            try:
                fs = self.filt_cfg.sampling_rate
                lfp_filtered = bandpass_filter(
                    lfp_data, fs,
                    self.filt_cfg.low_freq, self.filt_cfg.high_freq,
                    self.filt_cfg.order
                )
                logger.info(f"Applied Butterworth bandpass [{self.filt_cfg.low_freq}-{self.filt_cfg.high_freq} Hz]")
            except ImportError:
                logger.warning("scipy not available, skipping filter")
                lfp_filtered = lfp_data
            except Exception as e:
                logger.warning(f"Filter failed: {e}, using unfiltered")
                lfp_filtered = lfp_data
        else:
            lfp_filtered = lfp_data

        return time, lfp_filtered, x1_data, onset_times

    def save_checkpoint(self, path, time, lfp, x1_data, onset_times):
        """Save simulation results."""
        np.savez_compressed(
            path,
            time=time, lfp=lfp, x1=x1_data, onset_times=onset_times,
            x0=self.model.x0, labels=self.anatomy.labels,
            weights=self.anatomy.weights, distances=self.anatomy.distances
        )
        logger.info(f"Saved checkpoint: {path}")

    def load_checkpoint(self, path):
        """Load simulation results."""
        npz = np.load(path, allow_pickle=True)
        logger.info(f"Loaded checkpoint: {path}")
        return npz['time'], npz['lfp'], npz.get('x1', npz['lfp']), npz['onset_times']
