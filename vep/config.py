"""
VEP Configuration
=================
Simulation parameters, physical constants, and clinical settings.
Based on Jirsa et al. (2017) and Makhalova et al. (2022).
"""

from dataclasses import dataclass


@dataclass
class SimulationConfig:
    """Time integration settings (Jirsa et al. 2017, Numerical Methods)."""
    dt: float = 0.05          # Integration step (ms) — Paper: 0.05
    duration: float = 4000.0  # Total simulation time (ms)
    integrator: str = 'heun'  # 'euler', 'heun' (stochastic RK2), or 'fractional' (GL scheme)

    @property
    def n_steps(self) -> int:
        return int(self.duration / self.dt)


@dataclass
class PhysicsConfig:
    """
    Epileptor model parameters (Jirsa et al. 2014, Brain 137:2210).

    Defaults match tvb-library's ``tvb.simulator.models.Epileptor`` exactly, so
    ``tests/test_tvb_equivalence.py`` can assert our derivatives equal TVB's to
    machine precision. Do not change a default here without rerunning that test.
    """
    # Conduction
    velocity: float = 3.0       # mm/ms — Proix et al. (2017)
    coupling: float = 5.0       # Global coupling strength G (tuned for piecewise Epileptor;
                                # Paper used G=10 with simplified cubic f1, but the full
                                # piecewise model with ictal-regime cross-population coupling
                                # requires lower G to prevent universal propagation)

    # Epileptor constants (Jirsa et al. 2014, Methods; TVB Epileptor defaults)
    Iext1: float = 3.1          # External input to Population 1 (TVB: Iext)
    Iext2: float = 0.45         # External input to Population 2
    tau0: float = 2857.0        # Permittivity (z) time constant; r = 1/tau0
    tau2: float = 10.0          # Population 2 time constant (TVB: tau)
    r: float = 0.00035          # Slow timescale for z, = 1/tau0
    gamma: float = 0.01         # Low-pass filter constant for g

    # Nullcline shape constants (TVB: a, b, c, d, aa, bb)
    a: float = 1.0              # x1 quadratic coefficient
    b: float = 3.0              # x1 linear coefficient
    c: float = 1.0              # y1 offset
    d: float = 5.0              # y1 quadratic coefficient
    aa: float = 6.0             # slope of f2 in the active branch
    bb: float = 2.0             # gain of the filtered variable g into Population 2
    slope: float = 0.0          # offset of the ictal branch of f1
    tt: float = 1.0             # global time scaling

    # Noise — Paper: "variance 0.0025" on x2 and y2 (std = 0.05)
    noise_std: float = 0.05     # Standard deviation of additive Gaussian noise

    # State clamping. Originally added to contain a runaway caused by an
    # incorrect dy2/dt; with the canonical bounded f2 it is no longer needed and
    # distorts the dynamics, so it is off by default.
    clamp_state: bool = False

    # Excitability thresholds
    x0_critical: float = -2.05  # Critical value x0_c (Paper: -2.05)
    x0_healthy: float = -2.4    # Healthy tissue (below critical; lowered for piecewise model)
    x0_ez: float = -1.6         # Epileptogenic zone (well above critical)
    x0_pz: float = -1.85        # Propagation zone (slightly above critical)

    # Stimulation defaults
    stim_amplitude: float = 0.5   # Rectangular pulse amplitude on z
    stim_duration: float = 2000.0 # Stimulation duration (ms) — Paper: 2s

    # Fractional-order parameters (Lundstrom et al. 2008, Teka et al. 2014)
    # alpha = 1.0 recovers standard integer-order dynamics
    alpha_fast: float = 1.0       # Fractional order for x1, y1 (fast population)
    alpha_slow: float = 0.9       # Fractional order for z (slow permittivity)
    alpha_spike: float = 0.95     # Fractional order for x2, y2 (spike-wave)
    frac_memory_length: int = 512 # GL history depth (short-memory principle)


@dataclass
class FilterConfig:
    """Bandpass filter settings (Paper: Butterworth order 5, 0.16–97 Hz)."""
    enabled: bool = True
    order: int = 5
    low_freq: float = 0.16     # Hz — hardware high-pass
    high_freq: float = 97.0    # Hz — hardware anti-aliasing
    sampling_rate: float = 256.0  # Hz — Paper: "256 time steps = 1 second"


@dataclass
class InferenceConfig:
    """Bayesian inference settings (Jirsa et al. 2017, Data Fitting)."""
    # Prior on x0
    x0_prior_min: float = -4.0
    x0_prior_max: float = -1.0
    x0_prior_mean: float = -2.5
    x0_prior_std: float = 1.0

    # MCMC / Optimization
    n_samples: int = 2000       # MCMC samples
    n_warmup: int = 500         # Burn-in samples
    learning_rate: float = 0.01 # For variational inference
    max_iter: int = 500         # Max optimization iterations
    convergence_tol: float = 1e-4

    # Feature extraction
    n_frequency_bands: int = 52      # Paper 2: 52 bands from 10-110 Hz
    freq_range: tuple = (10.0, 110.0)
    power_threshold: float = 10.0    # Hz — high-pass for power features

    # Reduced model
    use_reduced_model: bool = True   # Use slow-manifold reduction for tractability


@dataclass
class SEEGConfig:
    """SEEG forward model settings (Sarvas 1987)."""
    conductivity: float = 0.33     # Brain tissue conductivity (S/m)
    min_distance: float = 1.0      # Minimum source-sensor distance (mm) to avoid singularity
    bipolar: bool = True            # Use bipolar montage (standard clinical)
    nodes_per_contact: int = 3      # Paper: "three nodes per contact"


@dataclass
class VisualizationConfig:
    """Rendering settings."""
    mesh_opacity: float = 0.15
    mesh_color: str = "lightblue"
    ez_color: str = "#ff3333"        # Red
    pz_color: str = "#ffaa00"        # Orange
    healthy_color: str = "#4488ff"   # Blue
    node_size_min: float = 8.0
    node_size_max: float = 25.0
    animation_fps: int = 30


# Default instances
sim_config = SimulationConfig()
physics_config = PhysicsConfig()
filter_config = FilterConfig()
inference_config = InferenceConfig()
seeg_config = SEEGConfig()
viz_config = VisualizationConfig()
