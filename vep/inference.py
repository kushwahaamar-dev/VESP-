"""
Bayesian Inference for Epileptogenicity Estimation
===================================================
Estimates the spatial distribution of excitability parameter x0
from empirical SEEG recordings using Bayesian model inversion.

Based on:
    Jirsa et al. (2017) — "Data fitting" section
    Hashemi et al. (2020) — "The Bayesian Virtual Epileptic Patient", NeuroImage 217:116839
    Hashemi et al. (2021) — Prior information & Bayesian model comparison, PLOS Comp Biol 17(7)
    Vattikonda et al. (2021) — Spatio-temporal seizure propagation, Commun. Biol. 4:1244
    Jha et al. (2022) — Self-tuning HMC, ML: Sci. Technol. 3(3):035016
    Hashemi et al. (2023) — SBI-VEP amortized inference, Neural Networks 163:178-194
    Penas et al. (2024) — Global optimization comparison, PLOS Comp Biol 20(7)
    Makhalova et al. (2022) — VEP workflow with model inversion
    Ziaeemehr et al. (2025) — VBI toolkit, eLife (GPU-accelerated SBI)

Paper approach:
    1. Extract high-frequency power envelope from SEEG seizure recordings
    2. Use reduced Epileptor model (slow manifold) as generative model
    3. Bayesian inference (variational or MCMC) for x0 per region
    4. Structural connectivity provides gamma prior on coupling

This implementation provides:
    - Feature extraction from SEEG (power envelope)
    - Prior computation from spectral content (52 frequency bands)
    - Reduced Epileptor model for tractable inference
    - MAP estimation via gradient-based optimization
    - Optional MCMC sampling for posterior distributions
    - SBI placeholder for amortized neural density estimation
"""

import numpy as np
from scipy.optimize import minimize
from scipy.signal import hilbert
import logging

from .config import inference_config, physics_config

logger = logging.getLogger(__name__)


# ============================================================
# Feature Extraction
# ============================================================

def extract_power_envelope(seeg_data, fs, high_pass=10.0, smoothing_ms=100.0):
    """
    Extract high-frequency power envelope from SEEG recordings.

    Paper (Jirsa et al. 2017): "The SEEG data are windowed and Fourier
    transformed to obtain estimates of their spectral density over time.
    Then SEEG power above 10 Hz is summed to capture the temporal variation
    of the fast activity."

    Args:
        seeg_data:    (T, N_channels) raw SEEG recordings
        fs:           sampling frequency (Hz)
        high_pass:    cutoff for high-frequency power (Hz)
        smoothing_ms: smoothing window for envelope (ms)

    Returns:
        envelope: (T, N_channels) smoothed power envelope
    """
    from scipy.signal import butter, sosfiltfilt

    n_samples, n_channels = seeg_data.shape

    # High-pass filter
    nyq = 0.5 * fs
    hp = high_pass / nyq
    if hp < 1.0:
        sos = butter(4, hp, btype='high', output='sos')
        filtered = np.zeros_like(seeg_data)
        for ch in range(n_channels):
            filtered[:, ch] = sosfiltfilt(sos, seeg_data[:, ch])
    else:
        filtered = seeg_data

    # Analytic signal → power envelope via Hilbert transform
    envelope = np.zeros_like(seeg_data)
    for ch in range(n_channels):
        analytic = hilbert(filtered[:, ch])
        envelope[:, ch] = np.abs(analytic) ** 2

    # Smooth envelope
    smooth_samples = max(1, int(smoothing_ms * fs / 1000.0))
    kernel = np.ones(smooth_samples) / smooth_samples
    for ch in range(n_channels):
        envelope[:, ch] = np.convolve(envelope[:, ch], kernel, mode='same')

    # Log-transform and baseline correct (Paper: "log-transformed and linearly detrended")
    envelope = np.log1p(envelope)

    # Baseline correction: subtract pre-ictal mean
    baseline_samples = min(int(0.1 * n_samples), int(2.0 * fs))
    if baseline_samples > 0:
        baseline = np.mean(envelope[:baseline_samples], axis=0, keepdims=True)
        envelope -= baseline

    return envelope


def extract_spectral_prior(seeg_data, fs, onset_delays, gain_matrix,
                           n_bands=52, freq_range=(10.0, 110.0)):
    """
    Compute epileptogenicity prior from spectral content of SEEG.

    Paper (Makhalova et al. 2022): "The prior is computed using signal
    processing of raw SEEG data based on the channels' spectral content
    across 52 different frequency bands (10-110 Hz), weighted by the
    seizure onset delay in each channel. It maps a weighted sum of the
    prior epileptogenicity values of all sensors to each source, based
    on their distance."

    Args:
        seeg_data:     (T, N_channels) SEEG recordings around seizure
        fs:            sampling frequency (Hz)
        onset_delays:  (N_channels,) seizure onset delay per channel (s)
        gain_matrix:   (N_channels, N_sources) forward gain matrix
        n_bands:       number of frequency bands
        freq_range:    (low, high) frequency range (Hz)

    Returns:
        prior_x0: (N_sources,) prior epileptogenicity per source region
    """
    n_samples, n_channels = seeg_data.shape

    # Compute spectral power in each frequency band
    freq_edges = np.linspace(freq_range[0], freq_range[1], n_bands + 1)
    spectral_power = np.zeros(n_channels)

    # FFT-based power spectral density
    freqs = np.fft.rfftfreq(n_samples, d=1.0 / fs)
    for ch in range(n_channels):
        fft_vals = np.abs(np.fft.rfft(seeg_data[:, ch])) ** 2
        for b in range(n_bands):
            band_mask = (freqs >= freq_edges[b]) & (freqs < freq_edges[b + 1])
            spectral_power[ch] += np.sum(fft_vals[band_mask])

    # Normalize spectral power
    spectral_power /= (np.max(spectral_power) + 1e-10)

    # Weight by inverse onset delay (earlier onset → more epileptogenic)
    max_delay = np.max(onset_delays) + 1e-10
    delay_weights = 1.0 - (onset_delays / max_delay)
    delay_weights = np.clip(delay_weights, 0.0, 1.0)

    # Combine spectral power and delay weighting
    sensor_epileptogenicity = spectral_power * delay_weights

    # Map sensor-level to source-level using transpose of gain (distance-based)
    # G^T maps sensors → sources, weighted by proximity
    gain_T = gain_matrix.T  # (N_sources, N_channels)
    gain_T_norm = gain_T / (gain_T.sum(axis=1, keepdims=True) + 1e-10)
    prior_x0 = gain_T_norm @ sensor_epileptogenicity

    # Scale to x0 range
    prior_x0 = inference_config.x0_prior_min + prior_x0 * (
        inference_config.x0_prior_max - inference_config.x0_prior_min
    )

    return prior_x0


# ============================================================
# Reduced Epileptor Model (for tractable inference)
# ============================================================

def reduced_epileptor_simulate(x0, weights, duration_steps, dt, coupling_K, r):
    """
    Simulate the reduced Epileptor on the slow manifold.

    Paper (Jirsa et al. 2017, Proix et al. 2014): Uses a 2D reduced model
    tracking (x1, z) on the slow manifold for tractable data fitting.
    The fast dynamics are replaced by their slow-manifold approximation:
        x1 ≈ slow manifold function of z

    The slow system:
        dz/dt = r * (4*(x1(z) - x0) - z) + K * Σ w_ij * (x1_j - x1_i)

    Args:
        x0:             (N,) excitability per region
        weights:        (N, N) connectivity matrix
        duration_steps: number of integration steps
        dt:             time step
        coupling_K:     global coupling strength
        r:              timescale parameter

    Returns:
        x1_trace: (T, N) x1 time series (from slow manifold)
        z_trace:  (T, N) z time series
    """
    n = len(x0)
    downsample = max(1, int(1.0 / dt))
    n_saved = duration_steps // downsample

    x1 = np.ones(n) * (-1.6)
    z = np.ones(n) * 3.0

    x1_trace = np.zeros((n_saved, n))
    z_trace = np.zeros((n_saved, n))

    for t in range(duration_steps):
        # Slow manifold: x1 determined by z via cubic nullcline
        # From y1-nullcline: y1 = 1 - 5*x1^2
        # From x1-nullcline: 0 = y1 - x1^3 + 3*x1^2 - z + Iext1
        # Combined: x1^3 - 3*x1^2 + 5*x1^2 + z - Iext1 - 1 = 0
        # Simplified: x1^3 + 2*x1^2 + (z - Iext1 - 1) = 0
        # We use Newton's method to find x1 from z
        Iext1 = 3.1
        for _ in range(3):  # Newton iterations
            f = x1 ** 3 + 2.0 * x1 ** 2 + (z - Iext1 - 1.0)
            fp = 3.0 * x1 ** 2 + 4.0 * x1
            fp = np.where(np.abs(fp) < 1e-10, 1e-10, fp)
            x1 = x1 - f / fp

        # Clamp x1 to prevent divergence
        x1 = np.clip(x1, -3.0, 2.0)

        # Coupling on z (permittivity coupling)
        coupling = np.zeros(n)
        for i in range(n):
            c = 0.0
            for j in range(n):
                if weights[i, j] > 0:
                    c += weights[i, j] * (x1[j] - x1[i])
            coupling[i] = coupling_K * c

        # Slow z dynamics
        dz = r * (4.0 * (x1 - x0) - z) + coupling
        z = z + dz * dt

        # Store
        if t % downsample == 0:
            idx = t // downsample
            if idx < n_saved:
                x1_trace[idx] = x1
                z_trace[idx] = z

    return x1_trace, z_trace


# ============================================================
# Bayesian Inference
# ============================================================

class BayesianInference:
    """
    Bayesian estimation of excitability parameter x0 from SEEG data.

    Implements the model inversion described in:
        - Jirsa et al. (2017) — Data fitting section
        - Hashemi et al. (2020) — Probabilistic framework
        - Makhalova et al. (2022) — VEP workflow

    Approach:
        1. Observation model: SEEG power ~ G @ x1(x0) + noise
        2. Prior: x0 ~ N(prior_mean, prior_std) constrained to [-4, -1]
        3. Likelihood: Normal with estimated noise variance
        4. Posterior: MAP estimation via L-BFGS-B, optional MCMC
    """

    def __init__(self, weights, gain_matrix, config=None, phys_config=None):
        """
        Args:
            weights:      (N, N) structural connectivity matrix
            gain_matrix:  (N_sensors, N_sources) forward gain matrix
            config:       InferenceConfig
            phys_config:  PhysicsConfig
        """
        self.weights = weights
        self.gain_matrix = gain_matrix
        self.config = config or inference_config
        self.phys = phys_config or physics_config
        self.n_sources = weights.shape[0]
        self.n_sensors = gain_matrix.shape[0]

        # Results
        self.x0_map = None         # MAP estimate
        self.x0_samples = None     # MCMC samples
        self.x0_mean = None        # Posterior mean
        self.x0_std = None         # Posterior std
        self.log_posterior_trace = None

    def _negative_log_posterior(self, x0, observed_envelope, dt, n_steps):
        """
        Compute negative log-posterior for optimization.

        log p(x0 | data) ∝ log p(data | x0) + log p(x0)
        """
        # Simulate reduced model
        x1_sim, _ = reduced_epileptor_simulate(
            x0, self.weights, n_steps, dt,
            self.phys.coupling, self.phys.r
        )

        # Project to sensor space
        predicted = x1_sim @ self.gain_matrix.T  # (T, N_sensors)

        # Match lengths
        T_obs = observed_envelope.shape[0]
        T_sim = predicted.shape[0]
        T = min(T_obs, T_sim)

        obs = observed_envelope[:T]
        pred = predicted[:T]

        # Normalize both for comparison
        obs_norm = obs / (np.std(obs) + 1e-10)
        pred_norm = pred / (np.std(pred) + 1e-10)

        # Log-likelihood: sum of squared errors (Gaussian noise model)
        residuals = obs_norm - pred_norm
        noise_var = 1.0  # Estimated noise variance
        log_likelihood = -0.5 * np.sum(residuals ** 2) / noise_var

        # Log-prior: Gaussian on x0
        prior_mean = self.config.x0_prior_mean
        prior_std = self.config.x0_prior_std
        log_prior = -0.5 * np.sum(((x0 - prior_mean) / prior_std) ** 2)

        # Connectivity prior (gamma prior on coupling structure)
        # Paper: "Structural connectivity specifies a gamma prior"
        # Regularize: penalize x0 values that are inconsistent with connectivity
        connectivity_strength = np.sum(self.weights, axis=1)
        connectivity_strength /= (np.max(connectivity_strength) + 1e-10)
        # Weakly connected epileptogenic regions are less plausible
        conn_penalty = -0.1 * np.sum(
            (x0 > self.phys.x0_critical) * (1.0 - connectivity_strength)
        )

        neg_log_post = -(log_likelihood + log_prior + conn_penalty)
        return neg_log_post

    def fit_map(self, observed_envelope, dt=0.05, duration=None):
        """
        Maximum A Posteriori estimation of x0.

        Uses L-BFGS-B optimization with box constraints on x0.

        Args:
            observed_envelope: (T, N_sensors) SEEG power envelope from seizure
            dt:                integration time step
            duration:          simulation duration (if None, inferred from data)

        Returns:
            x0_map: (N_sources,) MAP estimate of excitability
        """
        T_obs = observed_envelope.shape[0]
        if duration is None:
            duration = T_obs * dt * 20  # rough estimate
        n_steps = int(duration / dt)

        logger.info(
            f"MAP estimation: {self.n_sources} sources, "
            f"{self.n_sensors} sensors, {n_steps} steps"
        )

        # Initial guess: prior mean
        x0_init = np.ones(self.n_sources) * self.config.x0_prior_mean

        # Bounds: [-4, -1] per paper
        bounds = [(self.config.x0_prior_min, self.config.x0_prior_max)] * self.n_sources

        # Optimize
        result = minimize(
            self._negative_log_posterior,
            x0_init,
            args=(observed_envelope, dt, n_steps),
            method='L-BFGS-B',
            bounds=bounds,
            options={
                'maxiter': self.config.max_iter,
                'ftol': self.config.convergence_tol,
                'disp': False
            }
        )

        self.x0_map = result.x
        logger.info(
            f"MAP estimation converged: {result.success}, "
            f"iterations: {result.nit}, "
            f"x0 range: [{self.x0_map.min():.3f}, {self.x0_map.max():.3f}]"
        )

        return self.x0_map

    def fit_mcmc(self, observed_envelope, dt=0.05, duration=None,
                 n_samples=None, n_warmup=None):
        """
        MCMC sampling of posterior distribution over x0.

        Uses Metropolis-Hastings with Gaussian proposals.
        Paper uses Stan (HMC/VI); this is a simpler but valid alternative.

        Args:
            observed_envelope: (T, N_sensors) SEEG power envelope
            dt:                integration time step
            duration:          simulation duration
            n_samples:         number of posterior samples
            n_warmup:          burn-in samples to discard

        Returns:
            x0_samples: (n_samples, N_sources) posterior samples
        """
        n_samples = n_samples or self.config.n_samples
        n_warmup = n_warmup or self.config.n_warmup
        total = n_samples + n_warmup

        T_obs = observed_envelope.shape[0]
        if duration is None:
            duration = T_obs * dt * 20
        n_steps = int(duration / dt)

        logger.info(f"MCMC sampling: {total} iterations ({n_warmup} warmup)")

        # Start from MAP if available, else prior mean
        if self.x0_map is not None:
            x0_current = self.x0_map.copy()
        else:
            x0_current = np.ones(self.n_sources) * self.config.x0_prior_mean

        current_nlp = self._negative_log_posterior(
            x0_current, observed_envelope, dt, n_steps
        )

        samples = np.zeros((total, self.n_sources))
        log_posts = np.zeros(total)
        n_accepted = 0
        proposal_std = 0.05  # Adaptive

        for i in range(total):
            # Propose
            x0_proposed = x0_current + np.random.normal(0, proposal_std, self.n_sources)
            x0_proposed = np.clip(
                x0_proposed,
                self.config.x0_prior_min,
                self.config.x0_prior_max
            )

            # Evaluate
            proposed_nlp = self._negative_log_posterior(
                x0_proposed, observed_envelope, dt, n_steps
            )

            # Accept/reject (Metropolis criterion)
            log_alpha = current_nlp - proposed_nlp  # Note: negative log posterior
            if np.log(np.random.uniform()) < log_alpha:
                x0_current = x0_proposed
                current_nlp = proposed_nlp
                n_accepted += 1

            samples[i] = x0_current
            log_posts[i] = -current_nlp

            # Adapt proposal during warmup
            if i < n_warmup and i > 0 and i % 50 == 0:
                accept_rate = n_accepted / (i + 1)
                if accept_rate < 0.2:
                    proposal_std *= 0.8
                elif accept_rate > 0.5:
                    proposal_std *= 1.2

            if (i + 1) % 200 == 0:
                rate = n_accepted / (i + 1)
                logger.info(f"  MCMC step {i+1}/{total}, accept rate: {rate:.2%}")

        # Discard warmup
        self.x0_samples = samples[n_warmup:]
        self.log_posterior_trace = log_posts[n_warmup:]
        self.x0_mean = np.mean(self.x0_samples, axis=0)
        self.x0_std = np.std(self.x0_samples, axis=0)

        accept_rate = n_accepted / total
        logger.info(
            f"MCMC complete: accept rate {accept_rate:.2%}, "
            f"x0 mean range: [{self.x0_mean.min():.3f}, {self.x0_mean.max():.3f}]"
        )

        return self.x0_samples

    def get_epileptogenic_regions(self, threshold=None, method='map'):
        """
        Identify epileptogenic regions from estimated x0.

        Paper (Makhalova et al. 2022): "The regions are defined as
        epileptogenic with a threshold of EV > 0.5."

        Args:
            threshold: x0 threshold (default: x0_critical)
            method: 'map' (MAP estimate) or 'posterior' (posterior probability)

        Returns:
            ez_indices: indices of epileptogenic regions
            ez_values:  x0 values for those regions
        """
        threshold = threshold or self.phys.x0_critical

        if method == 'map' and self.x0_map is not None:
            x0_est = self.x0_map
            ez_mask = x0_est > threshold
            return np.where(ez_mask)[0], x0_est[ez_mask]

        elif method == 'posterior' and self.x0_samples is not None:
            # Posterior probability of being epileptogenic
            prob_ez = np.mean(self.x0_samples > threshold, axis=0)
            ez_mask = prob_ez > 0.5  # Threshold on probability
            return np.where(ez_mask)[0], prob_ez[ez_mask]

        else:
            raise ValueError(f"No {method} estimate available. Run fit_map or fit_mcmc first.")

    def get_excitability_map(self, method='map'):
        """
        Get the full excitability map (for use in simulation).

        Args:
            method: 'map' or 'posterior_mean'

        Returns:
            x0: (N_sources,) excitability values
        """
        if method == 'map' and self.x0_map is not None:
            return self.x0_map
        elif method == 'posterior_mean' and self.x0_mean is not None:
            return self.x0_mean
        else:
            raise ValueError(f"No {method} estimate available.")


# ============================================================
# Simulation-Based Inference (SBI-VEP)
# ============================================================

class SimulationBasedInference:
    """
    Amortized Bayesian inference using deep neural density estimators.

    Based on:
        Hashemi et al. (2023) — "Amortized Bayesian inference on generative
        dynamical network models of epilepsy using deep neural density
        estimators", Neural Networks 163:178-194.

        Ziaeemehr et al. (2025) — "Virtual Brain Inference (VBI): A flexible
        and integrative toolkit", eLife.

    Approach:
        1. Generate a training dataset of (x0, SEEG_summary) pairs by
           running many forward simulations with sampled x0 values
        2. Train a conditional neural density estimator (normalizing flow)
           to learn p(x0 | SEEG_summary)
        3. At inference time, pass observed SEEG summary → instant posterior

    Advantages over MCMC:
        - Amortized: train once, infer instantly for new patients
        - Handles non-linear latent dynamics and parameter degeneracy
        - Scales to high-dimensional parameter spaces (89+ parameters)
        - GPU-accelerated (VBI toolkit achieves 100% EZ accuracy on synthetic data)

    This class provides the simulation dataset generation step. For the
    neural density estimator, use the VBI toolkit or sbi Python package:
        pip install sbi           # https://github.com/sbi-dev/sbi
        pip install vbi           # https://github.com/ins-amu/vbi
    """

    def __init__(self, weights, gain_matrix, config=None, phys_config=None):
        self.weights = weights
        self.gain_matrix = gain_matrix
        self.config = config or inference_config
        self.phys = phys_config or physics_config
        self.n_sources = weights.shape[0]
        self.n_sensors = gain_matrix.shape[0]

        # Training data
        self.x0_samples = None
        self.summary_features = None

    def generate_training_data(self, n_simulations=1000, duration=4000.0, dt=0.05):
        """
        Generate (x0, summary_statistic) training pairs for SBI.

        Samples x0 vectors from the prior, runs reduced Epileptor simulations,
        projects to sensor space, and extracts summary statistics.

        Paper (Hashemi et al. 2023): "We use the neural posterior estimation
        (NPE) algorithm ... training on simulated data pairs (θ, x) where
        θ = x0 parameters and x = summary statistics of simulated SEEG."

        Args:
            n_simulations: number of training simulations
            duration:      simulation duration per run (ms)
            dt:            integration time step

        Returns:
            x0_samples:       (n_simulations, N_sources) sampled x0 vectors
            summary_features: (n_simulations, n_features) summary statistics
        """
        n_steps = int(duration / dt)

        x0_samples = np.zeros((n_simulations, self.n_sources))
        feature_list = []

        logger.info(
            f"SBI training data: {n_simulations} simulations, "
            f"{self.n_sources} sources, {self.n_sensors} sensors"
        )

        for i in range(n_simulations):
            # Sample x0 from prior
            # Most regions healthy, a few epileptogenic
            x0 = np.random.normal(
                self.config.x0_prior_mean,
                self.config.x0_prior_std,
                self.n_sources
            )
            # Randomly set 1-5 regions as epileptogenic
            n_ez = np.random.randint(1, min(6, self.n_sources))
            ez_idx = np.random.choice(self.n_sources, n_ez, replace=False)
            x0[ez_idx] = np.random.uniform(-1.8, -1.2, n_ez)
            x0 = np.clip(x0, self.config.x0_prior_min, self.config.x0_prior_max)

            x0_samples[i] = x0

            # Simulate reduced model
            x1_trace, z_trace = reduced_epileptor_simulate(
                x0, self.weights, n_steps, dt,
                self.phys.coupling, self.phys.r
            )

            # Project to sensor space
            sensor_signal = x1_trace @ self.gain_matrix.T  # (T, N_sensors)

            # Extract summary statistics per sensor
            features = self._extract_summary(sensor_signal)
            feature_list.append(features)

            if (i + 1) % 100 == 0:
                logger.info(f"  Generated {i+1}/{n_simulations} simulations")

        self.x0_samples = x0_samples
        self.summary_features = np.array(feature_list)

        logger.info(
            f"Training data ready: {self.x0_samples.shape}, "
            f"features: {self.summary_features.shape}"
        )
        return self.x0_samples, self.summary_features

    def _extract_summary(self, sensor_signal):
        """
        Extract summary statistics from simulated sensor signals.

        Paper (Hashemi et al. 2023): Summary statistics capture the
        onset timing, amplitude envelope, and spectral content of
        the simulated SEEG.

        Returns a feature vector combining:
            - Mean and std of each sensor channel
            - Max amplitude per channel
            - Time of max activity per channel (proxy for onset delay)
            - Variance ratio (ictal vs baseline)
        """
        n_time, n_sensors = sensor_signal.shape

        # Basic statistics
        means = np.mean(sensor_signal, axis=0)
        stds = np.std(sensor_signal, axis=0)
        maxvals = np.max(np.abs(sensor_signal), axis=0)

        # Time of max activity (normalized to [0, 1])
        max_times = np.argmax(np.abs(sensor_signal), axis=0) / max(n_time, 1)

        # Variance ratio: second half vs first half (proxy for ictal change)
        mid = n_time // 2
        var_first = np.var(sensor_signal[:mid], axis=0) + 1e-10
        var_second = np.var(sensor_signal[mid:], axis=0)
        var_ratio = var_second / var_first

        features = np.concatenate([means, stds, maxvals, max_times, var_ratio])
        return features

    def save_training_data(self, path):
        """Save training data for use with external SBI libraries."""
        if self.x0_samples is None:
            raise ValueError("No training data. Call generate_training_data first.")
        np.savez(
            path,
            x0_samples=self.x0_samples,
            summary_features=self.summary_features,
            n_sources=self.n_sources,
            n_sensors=self.n_sensors,
        )
        logger.info(f"SBI training data saved: {path}")

    @staticmethod
    def load_training_data(path):
        """Load previously generated training data."""
        data = np.load(path)
        logger.info(
            f"Loaded SBI training data: {data['x0_samples'].shape[0]} simulations"
        )
        return data['x0_samples'], data['summary_features']
