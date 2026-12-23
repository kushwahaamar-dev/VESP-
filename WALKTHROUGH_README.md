# Virtual Epileptic Patient (VEP) Pipeline Walkthrough

## What This Notebook Does

This Jupyter notebook (walkthrough.ipynb) walks through the complete VEP
simulation pipeline from start to finish. It is meant to be read and run
sequentially. Each section builds on the previous one, and the markdown
cells explain what is happening and why at each step.

The pipeline models how seizures start and spread through a patient's
brain, using real structural connectivity data and the Epileptor neural
mass model from published literature.


## Sections in the Notebook

### 1. Load the Brain
Loads the 76 region AAL atlas from the TVB (The Virtual Brain) dataset.
This includes a structural connectivity matrix (which regions are wired
together and how strongly) and a tract length matrix (physical distances
along white matter fibers in millimeters). Also loads a 16k vertex
cortical surface mesh for visualization.

### 2. Choose the Epileptogenic Zone
Selects left mesial temporal regions (amygdala, hippocampus,
parahippocampal cortex) as the epileptogenic zone (EZ), which is the
most common focus in temporal lobe epilepsy. Each region is assigned an
excitability parameter x0. Regions above the critical threshold
(x0 > ~2.05) will spontaneously generate seizures. The notebook also
auto detects a propagation zone (PZ) from the structural connectivity
neighbors of the EZ. Includes a bar chart showing the excitability
landscape across all 76 regions.

### 3. Run the Simulation
Runs a 4 second forward simulation using Heun's method (second order
stochastic integration). The Epileptor model has 6 state variables per
region. Regions are coupled through the slow permittivity variable z
with transmission delays computed from tract lengths. The output is the
local field potential (LFP = ~x1 + x2) for each region, plus seizure
onset times.

### 4. Visualize the Results
Two main figures:

1. LFP time series for EZ, PZ, and healthy regions stacked vertically.
   Color coded so you can see which regions seize (red), which get
   recruited (orange), and which stay quiet (blue).

2. Recruitment cascade: a horizontal bar chart showing the order and
   timing in which regions get pulled into the seizure. This directly
   maps to what clinicians observe in SEEG recordings.

### 5. Virtual Resection
Disconnects the EZ regions from the network (zeroes out all their
connections) and re runs the simulation. Compares recruitment counts
before and after surgery. Includes side by side LFP plots showing PZ
regions that were seizing before surgery and whether they stay quiet
after. This is the same approach used in the EPINOV clinical trial
(356 patients, 13 French epilepsy centers).

### 6. Coupling Strength Sweep
Sweeps the global coupling parameter G from 1.0 to 20.0 and plots
how many regions get recruited at each level. This shows the model's
sensitivity to coupling and helps explain how we calibrate it to match
real patient data.

### 7. Interactive HTML Report
Generates a full interactive HTML visualization with a 3D brain model,
time series, and recruitment cascade. Can be opened in any browser.
Regions are color coded (red = EZ, orange = PZ, blue = healthy) and
are hoverable for details.


## How to Run

1. Open a terminal in the brain-modeling-research directory
2. Run: jupyter notebook walkthrough.ipynb
3. Execute cells in order from top to bottom (Shift+Enter)
4. The simulation cell (Section 3) takes about 30 to 60 seconds
5. The coupling sweep (Section 6) runs 6 simulations so it takes a few minutes


## Key Model Parameters

| Parameter | Value | Meaning |
|-----------|-------|---------|
| dt        | 0.05 ms | Integration time step |
| duration  | 4000 ms | Total simulation time (4 seconds) |
| G         | 5.0   | Global coupling strength |
| velocity  | 3.0 mm/ms | Conduction velocity along fibers |
| x0 (EZ)  | ~1.60 | Excitability of epileptogenic zone |
| x0 (PZ)  | ~1.85 | Excitability of propagation zone |
| x0 (healthy) | ~2.40 | Excitability of healthy tissue |
| x0 critical  | ~2.05 | Bifurcation threshold |
| integrator | Heun  | Second order stochastic Runge Kutta |


## Dependencies

Python 3.10+ with: numpy, scipy, matplotlib, numba, tqdm, plotly


## References

Jirsa et al. (2014). On the nature of seizure dynamics. Brain, 137(8):2210 2230.

Jirsa et al. (2017). The Virtual Epileptic Patient. NeuroImage, 145:377 388.

Proix et al. (2014). Permittivity coupling across brain regions. J. Neurosci., 34(45):15009 15021.

Wang et al. (2023). Clinical VEP validation (53 patients). Sci. Transl. Med., 15(680).

Kini et al. (2019). Virtual resection predicts surgical outcome (AUC 0.89). Brain, 142(12):3892 3905.
