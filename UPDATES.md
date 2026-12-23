# Updates Log

> Changelog for the Virtual Epileptic Patient (VEP) Pipeline.

---

## 2026-03-27 — Fractional-Order Epileptor

### Fractional-Order Epileptor Model

File: `vep/fractional.py`

Added a fractional-order variant of the Epileptor that replaces standard
integer-order time derivatives with Caputo fractional derivatives,
discretized using the Grunwald-Letnikov (GL) scheme.

**What fractional calculus adds to the model:**

The standard Epileptor uses integer-order derivatives (dx/dt = f(x)), meaning
the rate of change depends only on the current state. Fractional derivatives
(D^alpha x = f(x), where 0 < alpha < 1) introduce a power-law memory kernel:
the effective derivative at time t is a weighted integral over the entire past
history of the variable. This captures:

- Power-law temporal correlations observed in real EEG/SEEG signals
- Long-memory effects in seizure approach and termination dynamics
- Anomalous (sub-diffusive) ionic transport in neural tissue
- More realistic inter-seizure interval distributions (heavy-tailed, not exponential)

**Biological justification:**

Lundstrom et al. (2008) demonstrated experimentally that neocortical pyramidal
neurons perform fractional-order differentiation of their inputs with order
alpha ~ 0.1-0.5 (Nature Neuroscience 11:1335-1342). This arises from the
distributed time constants of ion channel gating and dendritic cable properties.

Teka et al. (2014) showed that a fractional-order leaky integrate-and-fire
model naturally produces spike-frequency adaptation and power-law firing rate
curves without requiring additional slow variables (PLoS Comp Biol 10:e1003526).

**Numerical method — Grunwald-Letnikov discretization:**

The GL scheme approximates the Caputo fractional derivative as:

```
D^alpha f(t_n) ~ (1/h^alpha) * sum_{j=0}^{L} w_j * f(t_{n-j})
```

where the GL weights are computed recursively:

```
w_0 = 1
w_j = (1 - (1 + alpha) / j) * w_{j-1}
```

These weights decay as a power law (w_j ~ j^(-alpha-1)), encoding the memory
kernel. The short-memory principle truncates the sum at length L (default: 512
steps = 25.6ms at dt=0.05ms) for O(L) computation per step.

Reference: Diethelm, Ford & Freed (2002) "A predictor-corrector approach for
the numerical solution of fractional differential equations", Nonlinear
Dynamics 29:3-22.

**Configurable fractional orders per variable group:**

| Parameter | Variable | Default | Effect |
|-----------|----------|---------|--------|
| alpha_fast | x1, y1 (fast population) | 1.0 | Keep integer-order for sharp seizure spikes |
| alpha_slow | z (permittivity) | 0.9 | Power-law memory in seizure onset/offset timing |
| alpha_spike | x2, y2 (spike-wave) | 0.95 | Slightly broader spike-wave complexes |

Setting all alphas to 1.0 recovers the standard integer-order Epileptor exactly.

**Physical interpretation of alpha values:**

- alpha = 1.0: memoryless (Markovian), standard ODE dynamics
- alpha = 0.9: short-range memory, slightly broadened seizure transitions
- alpha = 0.7: moderate memory, power-law inter-seizure interval scaling
- alpha = 0.5: strong memory, long-tailed seizure statistics

**Observed outcome changes (integer-order vs fractional-order):**

Both runs used the same EZ configuration (rAMYG, rHC, lHC), same atlas
(76-region AAL), same duration (4000ms), same coupling (G=5.0), and same
auto-detected PZ (rPHC, lPHC, rTCV, rTCPOL, lAMYG, rV1, rTCI, rTCC).

| Metric | Integer-Order (Heun, alpha=1.0) | Fractional (alpha_slow=0.7, alpha_spike=0.9) |
|--------|--------------------------------|----------------------------------------------|
| Regions recruited | 14/76 (18%) | 76/76 (100%) |
| LFP amplitude range | [-5.48, 3.46] | [-3.43, 2.29] |
| LFP dynamic range | 8.94 | 5.72 |
| Seizure confinement | Focal — limited to EZ, PZ, and nearest neighbors | Generalized — seizure propagates to all regions |
| Wall-clock time | ~3 seconds | ~66 seconds |

Key observations:

1. The fractional model with alpha_slow=0.7 produces dramatically more
   propagation. The power-law memory in the z variable means that once z
   begins decreasing (approaching seizure), the historical trend reinforces
   the decline — the system "remembers" it was trending toward seizure and
   continues in that direction more readily than the memoryless integer-order
   model. This makes the bifurcation effectively easier to cross.

2. The LFP amplitude is reduced in the fractional model. The memory kernel
   acts as a low-pass filter on the slow dynamics, smoothing the sharp
   transitions between interictal and ictal states. The peak-to-peak range
   drops from 8.94 to 5.72 — a 36% reduction. This is consistent with the
   observation that fractional-order systems exhibit overdamped rather than
   underdamped oscillations near bifurcation points.

3. The waveform morphology differs qualitatively. Integer-order seizures show
   sharp onset and offset with abrupt transitions. Fractional-order seizures
   have more gradual onset ramps and extended tails at termination, matching
   the "slow approach to seizure" pattern seen in some clinical SEEG
   recordings that the integer-order model cannot reproduce.

4. The fractional model is more sensitive to coupling strength. With G=5.0,
   the integer-order model confines the seizure to 14 regions, while the
   fractional model recruits all 76. This suggests that clinical use of
   the fractional model requires separate parameter tuning — lower G values
   or more negative x0_healthy — to achieve focal seizure confinement.

5. Computation cost is ~22x higher for the fractional model (66s vs 3s for
   80,000 steps). This is the expected cost of the GL memory convolution:
   each step requires summing over the 512-step history buffer for each
   variable in each region.

**Implications for clinical VEP modeling:**

The fractional-order model may be more appropriate for patients whose SEEG
recordings show:
- Gradual (non-abrupt) seizure onset patterns
- Power-law temporal correlations in inter-seizure intervals
- Diffuse rather than focal propagation patterns
- Prolonged post-ictal suppression with slow recovery

The standard integer-order model remains preferred for:
- Patients with sharp, well-localized seizure onset
- Fast parameter sweeps (22x speed advantage)
- Bayesian inference (where thousands of forward simulations are needed)
- Clinical workflows where the EPINOV-validated parameters apply directly

A practical workflow would be: run the integer-order model first for EZ
identification and virtual resection planning, then optionally run the
fractional model to assess sensitivity of the predictions to memory effects
in the slow dynamics.

**Usage:**

```bash
# Run with fractional dynamics (alpha_slow=0.7 for strong memory effect)
python pipeline.py --integrator fractional --alpha-slow 0.7 --alpha-spike 0.9

# Compare integer vs fractional
python pipeline.py --integrator heun --output integer_order.html
python pipeline.py --integrator fractional --alpha-slow 0.8 --output fractional_order.html
```

**Implementation details:**

The `FractionalEpileptor` class (in `vep/fractional.py`) extends the base
`Epileptor` class and adds:

- GL weight precomputation via `compute_gl_weights()` (Numba JIT-compiled)
- Per-variable history ring buffers (memory_length x n_regions)
- `step_fractional()` method that applies GL discretization per variable group
- `get_fractional_info()` for introspection
- `reset_history()` for re-initialization between runs

Performance: the fractional integrator runs at ~1200 it/s vs ~30000 it/s for
the integer-order Heun method (roughly 25x slower), due to the history buffer
operations at each step. This is expected — fractional dynamics require O(L)
work per step for the memory convolution.

---

## 2026-03-27 — Research Alignment and Core Model Corrections

### Epileptor Model: Piecewise Nonlinearities (correctness fix)

File: `vep/epileptor.py`

The Epileptor equations were updated to match the original piecewise definitions
from Jirsa et al. (2014), Brain 137(8):2210-2230.

**f1 function (Population 1, dx1/dt):**

Previously, the code used a single cubic form for all states:

```
f1(x1) = x1^3 - 3*x1^2
```

The paper defines a piecewise function that switches behavior during active seizures:

```
f1(x1, x2, z) = x1^3 - 3*x1^2                 if x1 < 0   (interictal regime)
               = (x2 - 0.6*(z - 4)^2) * x1     if x1 >= 0  (ictal regime)
```

The ictal branch couples Population 1 and Population 2, producing the
characteristic fast discharge morphology seen in real SEEG recordings during
seizures. Without it, the waveform shape during active seizure states is
incorrect.

**dy2/dt (Population 2):**

Previously:

```
dy2/dt = (-y2 + x2^4) / tau0
```

Corrected to the piecewise form:

```
dy2/dt = (-y2 + x2 - x2^5) / tau0    if x2 < -0.25
       = (-y2) / tau0                  if x2 >= -0.25
```

This controls spike-wave complex suppression during specific dynamical regimes.

**Why this matters:** For healthy regions where x1 stays below 0, the old and new
forms are identical. The difference only appears during active seizure states
(x1 >= 0) in EZ and recruited regions. The corrected version produces more
realistic seizure waveform morphology and proper inter-population coupling
during ictal episodes.

---

### Heun Integration Method (accuracy improvement)

Files: `vep/epileptor.py`, `vep/simulator.py`, `vep/config.py`

Added Heun's method (stochastic Runge-Kutta 2) as the default integrator,
replacing Euler-Maruyama. Proix et al. (2014) used Heun's method for
Epileptor network simulations.

Heun's method evaluates the derivative at two points and averages:

```
k1 = f(x_n)
x_pred = x_n + dt * k1
k2 = f(x_pred)
x_{n+1} = x_n + (dt/2) * (k1 + k2) + noise
```

This gives second-order accuracy for the deterministic part while maintaining
the same Euler-Maruyama noise model (additive on x2 and y2, variance 0.0025).

The Epileptor class now provides both methods:

- `step()` — Euler-Maruyama (first-order, faster)
- `step_heun()` — Heun's method (second-order, more accurate)

The integrator is selected via `SimulationConfig.integrator`, which accepts
`'heun'` (default) or `'euler'`.

**Trade-off:** Heun's method calls the derivative function twice per step, so
it is roughly 2x slower per step. However, the improved accuracy means larger
step sizes can be used for the same error tolerance, often making it faster
in practice for a given accuracy target.

---

### Debounced Seizure Onset Detection (robustness fix)

File: `vep/simulator.py`

The old onset detector flagged a seizure the instant x1 crossed above -1.0.
A single noise spike could trigger a false onset in healthy regions.

The new detector requires x1 to remain above the threshold for a sustained
5ms window (100 integration steps at dt=0.05ms) before registering onset.
The onset time is backdated to when the elevation began, preserving timing
accuracy.

```
Previous: if x1[i] > -1.0 and no onset yet -> onset = now
Current:  if x1[i] > -1.0 for 5ms continuously -> onset = start of elevation
```

This eliminates false triggers from noise transients while correctly detecting
true seizure onset in epileptogenic regions.

---

### Automatic Propagation Zone Detection

File: `vep/simulator.py`

Added `auto_detect_propagation_zone()` function.

When PZ regions are not explicitly specified, the simulator now automatically
identifies them from the structural connectivity matrix. The algorithm:

1. For each non-EZ region, compute total bidirectional connection weight to all
   EZ regions: `score(j) = sum(w[j,i] + w[i,j]) for i in EZ`
2. Filter by minimum weight threshold (default: 0.01)
3. Sort by descending connectivity to EZ
4. Select top N regions (default: max 8)

This matches the methodology described in Proix et al. (2017), Brain 140(3):
641-654, where the propagation zone is determined by structural connectivity
strength to the epileptogenic zone.

Previously, PZ had to be specified manually via `--pz-regions` or was identified
only in the patient pipeline using a simpler top-5 neighbor approach.

---

### Recruitment Cascade Visualization

File: `vep/visualizer.py`

The HTML report now includes a third panel: a horizontal bar chart showing the
seizure recruitment cascade — which regions were recruited and in what temporal
order.

Each bar represents one recruited region, with length proportional to its onset
time. Bars are color-coded:

- Red: Epileptogenic Zone (EZ) regions
- Orange: Propagation Zone (PZ) regions
- Blue: Other recruited regions

Onset time labels are displayed at the end of each bar.

This is a key clinical output of VEP analysis. The recruitment sequence allows
neurosurgeons to distinguish the seizure onset zone from downstream propagation,
informing decisions about resection extent. Reference: Proix et al. (2017),
Wang et al. (2023), Sci. Transl. Med. 15(680):eabp8982.

---

### Simulation-Based Inference Module

File: `vep/inference.py`

Added `SimulationBasedInference` class implementing the training data generation
step for amortized Bayesian inference, following Hashemi et al. (2023), Neural
Networks 163:178-194.

The class provides:

- `generate_training_data()` — Samples x0 vectors from the prior, runs reduced
  Epileptor simulations, projects to sensor space via the gain matrix, and
  extracts summary statistics (mean, std, max amplitude, time of max activity,
  variance ratio).

- `save_training_data()` / `load_training_data()` — Persistence for generated
  training pairs.

Summary statistics are designed to capture the features that distinguish
epileptogenic from healthy regions: onset timing, amplitude envelope, and
spectral content shift.

The generated (x0, summary) pairs can be used with external SBI libraries:

```python
# With sbi package (https://github.com/sbi-dev/sbi)
from sbi import utils, inference
prior = utils.BoxUniform(low=-4*torch.ones(n), high=-1*torch.ones(n))
trainer = inference.SNPE(prior)
trainer.append_simulations(torch.tensor(x0_samples), torch.tensor(summaries))
posterior = trainer.train()

# With VBI toolkit (https://github.com/ins-amu/vbi)
# GPU-accelerated, supports Epileptor natively
```

Once trained, the neural density estimator provides instant posterior estimates
for new patients without running MCMC (amortized inference). The VBI toolkit
(Ziaeemehr et al. 2025, eLife) reports 100% EZ/PZ/healthy classification
accuracy on synthetic data using this approach.

---

### Literature References Updated Across Codebase

Files: `vep/__init__.py`, `vep/epileptor.py`, `vep/inference.py`,
`vep/surgery.py`, `vep/forward.py`

All module docstrings updated to cite the latest relevant papers (2023-2025),
including:

- Wang et al. (2023) — Science Translational Medicine (full VEP workflow)
- Wang et al. (2025) — Nature Computational Science (virtual brain twins)
- Jirsa et al. (2023) — Lancet Neurology (clinical review)
- Hashemi et al. (2023) — Neural Networks (SBI-VEP)
- Ziaeemehr et al. (2025) — eLife (VBI toolkit)
- Penas et al. (2024) — PLOS Computational Biology (global optimization)
- Lemarechal et al. (2024) — Imaging Neuroscience (spatial resolution)
- Li et al. (2025) — IEEE JBHI (virtual resection + ML)
- Sun et al. (2024) — Scientific Reports (sEEG propagation)
- Goodfellow et al. (2016) — Scientific Reports (network ictogenicity)
- Sinha et al. (2017) — Brain (computational surgery prediction)
- Kini et al. (2019) — Brain (virtual resection, AUC 0.89)
- El Houssaini et al. (2020) — eNeuro (Epileptor bifurcation analysis)

---

### README Updates

File: `README.md`

Added three new sections:

**EPINOV Clinical Trial** — Summary of the 356-patient randomized trial
(NCT03643016) using VEP for epilepsy surgery planning at 13 French centers.
Includes enrollment, design, industrial partnership (Dassault Systemes),
current status, and preliminary results from EBRAINS Summit 2025.

**Virtual Brain Twins Paradigm** — The field's evolution from VEP to "virtual
brain twins" (2024-2025), citing Wang et al. (2025) in Nature Computational
Science and the 30-patient virtual cohort benchmark (Dollomaja et al. 2025).

**Inference Methods Evolution** — Table comparing MAP, MCMC, HMC, SBI-VEP,
VBI, and global optimization approaches with speed and accuracy benchmarks.

**Key Clinical Validation Results** — Table summarizing precision, FDR, and
AUC metrics from Wang 2023, Makhalova 2022, Proix 2017, and Kini 2019.

Additional bibtex entries added for the 7 most important new citations.

---

### Comprehensive Literature Review

File: `LITERATURE_REVIEW.md`

New document covering 35+ papers organized into 14 sections:

1. Core VEP framework (Jirsa 2017, Proix 2014)
2. Epileptor neural mass model (Jirsa 2014, El Houssaini 2020, Saggio 2020)
3. The Virtual Brain platform (Sanz Leon 2013, Schirner 2022)
4. Clinical validation (Makhalova 2022, Wang 2023)
5. EPINOV clinical trial (NCT03643016)
6. Bayesian inference (Hashemi 2020, 2021; Vattikonda 2021; Jha 2022; Penas 2024)
7. Simulation-based inference (Hashemi 2023, Ziaeemehr 2025)
8. SEEG forward modeling (Sarvas 1987, Bartolomei 2008, Lemarechal 2024)
9. Virtual resection (Goodfellow 2016, Sinha 2017, Kini 2019, Sun 2024, Li 2025)
10. Bifurcation analysis and seizure taxonomy
11. Virtual Brain Twins (Wang 2024, Wang 2025, Dollomaja 2025, Jirsa 2023)
12. Machine learning and GNNs (Nejedly 2025, Amir 2025, Daida 2025)
13. Next-generation neural mass models (Epileptor-2, Gerster 2021)
14. Implementation mapping (paper-to-code-module table)

Each entry includes full citation, key contributions, and relevance to this
codebase.
