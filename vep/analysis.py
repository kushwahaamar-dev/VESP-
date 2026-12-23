"""
Signal Analysis & Parameter Space Exploration
==============================================
Epileptogenicity Index (EI) computation, recruitment analysis,
and systematic parameter space exploration.

Based on:
    Bartolomei et al. (2008) — Epileptogenicity Index (EI)
    Jirsa et al. (2017) — Parameter space exploration (Fig. 4)
    Makhalova et al. (2022) — EI combined with VEP analysis
"""

import numpy as np
import logging


logger = logging.getLogger(__name__)


# ============================================================
# Epileptogenicity Index (EI)
# ============================================================

def compute_epileptogenicity_index(seeg_data, fs, seizure_onset_time,
                                    gamma_band=(30.0, 100.0),
                                    baseline_duration=5.0,
                                    detection_threshold=3.0):
    """
    Compute the Epileptogenicity Index (EI) per SEEG channel.

    Paper (Bartolomei et al. 2008): The EI quantifies the propensity of
    a brain structure to generate fast oscillatory activity (gamma/HF)
    at seizure onset. It combines:
        1. Energy ratio: proportion of high-frequency activity vs baseline
        2. Onset delay: time from first detection to channel involvement

    EI = Σ_t [ER(t) > threshold] / (1 + delay_to_first_detection)

    Normalized to [0, 1] where 1 = maximally epileptogenic.

    Args:
        seeg_data:          (T, N_channels) SEEG recordings (bipolar montage)
        fs:                 sampling frequency (Hz)
        seizure_onset_time: global seizure onset time (seconds from recording start)
        gamma_band:         (low, high) frequency band for fast activity (Hz)
        baseline_duration:  pre-ictal baseline duration (seconds)
        detection_threshold: z-score threshold for activity detection

    Returns:
        ei_values:   (N_channels,) EI per channel, normalized [0, 1]
        onset_times: (N_channels,) detected onset time per channel (s)
        er_traces:   (T, N_channels) energy ratio time series
    """
    from scipy.signal import butter, sosfiltfilt

    n_samples, n_channels = seeg_data.shape

    # Bandpass filter for gamma/high-frequency band
    nyq = 0.5 * fs
    low = gamma_band[0] / nyq
    high = min(gamma_band[1] / nyq, 0.99)

    sos = butter(4, [low, high], btype='band', output='sos')

    # Compute energy ratio per channel
    er_traces = np.zeros((n_samples, n_channels))

    baseline_samples = int(baseline_duration * fs)
    onset_sample = int(seizure_onset_time * fs)

    # Sliding window for energy computation
    window_ms = 250  # 250ms window
    window_samples = int(window_ms * fs / 1000.0)
    window_samples = max(window_samples, 10)

    for ch in range(n_channels):
        # Filter to gamma band
        filtered = sosfiltfilt(sos, seeg_data[:, ch])

        # Compute instantaneous energy (squared amplitude)
        energy = filtered ** 2

        # Sliding window average
        kernel = np.ones(window_samples) / window_samples
        smoothed_energy = np.convolve(energy, kernel, mode='same')

        # Baseline energy statistics
        baseline_start = max(0, onset_sample - baseline_samples)
        baseline_end = onset_sample
        if baseline_end <= baseline_start:
            baseline_end = min(baseline_start + baseline_samples, n_samples)

        baseline_mean = np.mean(smoothed_energy[baseline_start:baseline_end])
        baseline_std = np.std(smoothed_energy[baseline_start:baseline_end]) + 1e-10

        # Energy ratio: z-score relative to baseline
        er_traces[:, ch] = (smoothed_energy - baseline_mean) / baseline_std

    # Detect onset per channel (first time ER exceeds threshold after seizure onset)
    onset_times = np.full(n_channels, np.nan)
    for ch in range(n_channels):
        above = np.where(
            (er_traces[onset_sample:, ch] > detection_threshold)
        )[0]
        if len(above) > 0:
            onset_times[ch] = seizure_onset_time + above[0] / fs

    # Compute EI
    # First detected channel defines t0
    valid_onsets = onset_times[~np.isnan(onset_times)]
    if len(valid_onsets) == 0:
        logger.warning("No channels detected above threshold")
        return np.zeros(n_channels), onset_times, er_traces

    t0 = np.min(valid_onsets)

    ei_values = np.zeros(n_channels)
    for ch in range(n_channels):
        if np.isnan(onset_times[ch]):
            ei_values[ch] = 0.0
            continue

        # Delay from first detection
        delay = onset_times[ch] - t0

        # Cumulative energy ratio above threshold after onset
        ch_onset_sample = int(onset_times[ch] * fs)
        # Integration window: 2 seconds after channel onset
        integration_end = min(ch_onset_sample + int(2.0 * fs), n_samples)
        er_above = er_traces[ch_onset_sample:integration_end, ch]
        cumulative_er = np.sum(er_above > detection_threshold) / max(len(er_above), 1)

        # EI formula: activity strength normalized by delay
        ei_values[ch] = cumulative_er / (1.0 + delay)

    # Normalize to [0, 1]
    max_ei = np.max(ei_values)
    if max_ei > 0:
        ei_values /= max_ei

    logger.info(
        f"EI computed: {np.sum(ei_values > 0.4)} channels above threshold (EI>0.4), "
        f"max EI={np.max(ei_values):.3f}"
    )

    return ei_values, onset_times, er_traces


def classify_regions_by_ei(ei_values, sensor_to_region_map, n_regions,
                           ez_threshold=0.4, pz_threshold=0.1):
    """
    Classify brain regions as EZ, PZ, or NIZ based on EI values.

    Paper (Makhalova et al. 2022):
        - EI ≥ 0.4 → Epileptogenic Zone Network (EZN)
        - 0.1 < EI < 0.4 with sustained discharge → Propagation Zone (PZN)
        - Otherwise → Non-Involved Zone (NIZ)

    Args:
        ei_values:           (N_channels,) EI per SEEG channel
        sensor_to_region_map: dict mapping region_idx → list of channel indices
        n_regions:           total number of brain regions
        ez_threshold:        EI threshold for EZ (default 0.4)
        pz_threshold:        EI threshold for PZ (default 0.1)

    Returns:
        region_ei:   (N_regions,) max EI per region
        ez_indices:  EZ region indices
        pz_indices:  PZ region indices
        niz_indices: NIZ region indices
    """
    region_ei = np.zeros(n_regions)

    for region_idx, channel_indices in sensor_to_region_map.items():
        if len(channel_indices) > 0:
            # Use max EI from channels sampling this region
            region_ei[region_idx] = np.max(ei_values[channel_indices])

    ez_indices = np.where(region_ei >= ez_threshold)[0]
    pz_indices = np.where((region_ei >= pz_threshold) & (region_ei < ez_threshold))[0]
    niz_indices = np.where(region_ei < pz_threshold)[0]

    logger.info(
        f"Region classification: {len(ez_indices)} EZ, "
        f"{len(pz_indices)} PZ, {len(niz_indices)} NIZ"
    )

    return region_ei, ez_indices, pz_indices, niz_indices


# ============================================================
# Recruitment Analysis
# ============================================================

def analyze_recruitment(onset_times, labels=None):
    """
    Analyze seizure recruitment order and timing.

    Paper (Jirsa et al. 2017): Seizure recruitment is characterized by
    the order and timing of region involvement.

    Args:
        onset_times: (N,) onset time per region (-1 = not recruited)
        labels:      (N,) region labels (optional)

    Returns:
        recruitment: list of (index, label, onset_time) sorted by onset
        n_recruited: total number of recruited regions
        propagation_delay: time from first to last recruitment
    """
    recruited = np.where(onset_times > 0)[0]
    n_recruited = len(recruited)

    if n_recruited == 0:
        return [], 0, 0.0

    # Sort by onset time
    sorted_idx = recruited[np.argsort(onset_times[recruited])]

    recruitment = []
    for idx in sorted_idx:
        label = labels[idx] if labels is not None else f"Region_{idx}"
        recruitment.append((int(idx), label, float(onset_times[idx])))

    propagation_delay = onset_times[sorted_idx[-1]] - onset_times[sorted_idx[0]]

    return recruitment, n_recruited, propagation_delay


# ============================================================
# Parameter Space Exploration
# ============================================================

def explore_parameter_space(anatomy, ez_indices, pz_indices=None,
                            G_range=(0.01, 0.5, 5),
                            G_hyp_range=(1.0, 20.0, 5),
                            x0_ez_range=(-1.2, -0.5, 4),
                            x0_other_range=(-2.5, -2.0, 4),
                            duration=4000.0, dt=0.05,
                            hyp_indices=None):
    """
    Systematic parameter space exploration.

    Paper (Jirsa et al. 2017, Fig. 4): "A systematic parameter space
    exploration was performed by varying: (i) global coupling G,
    (ii) local coupling G_hyp, (iii) x0 of right hippocampus,
    (iv) x0 of other regions."

    Quantifier: frequency of recruitment per region over fixed simulation.

    Args:
        anatomy:       BrainAnatomy object
        ez_indices:    epileptogenic zone region indices
        pz_indices:    propagation zone indices (optional)
        G_range:       (min, max, n_points) for global coupling
        G_hyp_range:   (min, max, n_points) for hypothalamic coupling
        x0_ez_range:   (min, max, n_points) for EZ excitability
        x0_other_range:(min, max, n_points) for non-EZ excitability
        duration:      simulation duration per run (ms)
        dt:            integration step
        hyp_indices:   hypothalamic/lesion region indices (for G_hyp)

    Returns:
        results: dict with parameter grid and recruitment maps
    """
    from .simulator import Simulator

    G_values = np.linspace(*G_range)
    G_hyp_values = np.linspace(*G_hyp_range)
    x0_ez_values = np.linspace(*x0_ez_range)
    x0_other_values = np.linspace(*x0_other_range)

    n_total = len(G_values) * len(G_hyp_values) * len(x0_ez_values) * len(x0_other_values)
    logger.info(f"Parameter space exploration: {n_total} simulations")

    results = {
        'G_values': G_values,
        'G_hyp_values': G_hyp_values,
        'x0_ez_values': x0_ez_values,
        'x0_other_values': x0_other_values,
        'recruitment_counts': {},  # region → 4D array of recruitment counts
        'onset_times': {},         # region → 4D array of mean onset times
    }

    n_regions = anatomy.n_regions
    all_indices = range(n_regions)

    for ig, G in enumerate(G_values):
        for ih, G_hyp in enumerate(G_hyp_values):
            for ie, x0_ez in enumerate(x0_ez_values):
                for io, x0_other in enumerate(x0_other_values):
                    # Configure physics
                    from .config import PhysicsConfig, SimulationConfig
                    phys = PhysicsConfig(coupling=G, x0_ez=x0_ez, x0_healthy=x0_other)
                    sim_cfg = SimulationConfig(dt=dt, duration=duration)

                    # Modify connectivity for hypothalamic coupling
                    modified_weights = anatomy.weights.copy()
                    if hyp_indices is not None:
                        for hi in hyp_indices:
                            modified_weights[hi, :] *= G_hyp
                            modified_weights[:, hi] *= G_hyp
                        # Re-normalize
                        max_w = np.max(modified_weights)
                        if max_w > 0:
                            modified_weights /= max_w

                    # Create temporary anatomy with modified weights
                    import copy
                    temp_anatomy = copy.copy(anatomy)
                    temp_anatomy.weights = modified_weights

                    # Simulate
                    simulator = Simulator(temp_anatomy, sim_cfg, phys)
                    _, _, x1_data, onset_times = simulator.run(
                        ez_indices, pz_indices, duration=duration,
                        apply_filter=False
                    )

                    # Count recruitments per region
                    for r in all_indices:
                        if r not in results['recruitment_counts']:
                            shape = (len(G_values), len(G_hyp_values),
                                     len(x0_ez_values), len(x0_other_values))
                            results['recruitment_counts'][r] = np.zeros(shape)
                            results['onset_times'][r] = np.full(shape, -1.0)

                        if onset_times[r] > 0:
                            results['recruitment_counts'][r][ig, ih, ie, io] += 1
                            results['onset_times'][r][ig, ih, ie, io] = onset_times[r]

                    run_idx = (ig * len(G_hyp_values) * len(x0_ez_values) * len(x0_other_values) +
                               ih * len(x0_ez_values) * len(x0_other_values) +
                               ie * len(x0_other_values) + io + 1)
                    if run_idx % 10 == 0:
                        logger.info(f"  Progress: {run_idx}/{n_total}")

    logger.info("Parameter space exploration complete")
    return results
