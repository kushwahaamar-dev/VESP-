# Virtual Epileptic Patient (VEP) Pipeline

> **Production-grade implementation of personalized brain network modeling for epilepsy surgery planning.**

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![TVB](https://img.shields.io/badge/platform-The%20Virtual%20Brain-orange.svg)](https://www.thevirtualbrain.org/)

---

## 📖 Overview

This repository implements the **Virtual Epileptic Patient (VEP)** framework, a computational pipeline that simulates seizure propagation in individual patient brains. The VEP approach enables neurosurgeons to virtually test surgical interventions before performing irreversible resections.

### Scientific Foundation

This implementation is based on the following peer-reviewed publications:

| Paper | Authors | Journal | Key Contribution |
|-------|---------|---------|------------------|
| **The Virtual Epileptic Patient** | Jirsa et al. | *Lancet Neurology* (2017) | Core VEP framework and clinical validation |
| **Epileptor: A Phenomenological Model** | Jirsa et al. | *Brain* (2014) | 6D neural mass model of seizure dynamics |
| **Bayesian Inference of Epileptogenic Networks** | Hashemi et al. | *PLOS Computational Biology* (2020) | Probabilistic parameter estimation |
| **The Virtual Brain Platform** | Sanz-Leon et al. | *Frontiers in Neuroinformatics* (2013) | TVB simulation infrastructure |

---

## 🧠 The Epileptor Model

### Mathematical Formulation

The **Epileptor** is a phenomenological neural mass model that captures the essential dynamics of seizure generation and termination. Each brain region is modeled as a 6-dimensional dynamical system:

```
State Variables: [x₁, y₁, z, x₂, y₂, g]

Population 1 (Fast oscillations - seizure spikes):
    dx₁/dt = y₁ - f₁(x₁) - z + I_ext1 + K·Σⱼ wᵢⱼ(x₁ⱼ(t-τᵢⱼ) - x₁ᵢ)
    dy₁/dt = 1 - 5x₁² - y₁

Slow permittivity variable (seizure termination):
    dz/dt = r · (4(x₁ - x₀) - z)

Population 2 (Spike-wave complexes):
    dx₂/dt = -y₂ + x₂ - x₂³ + I_ext2 + 0.002g - 0.3(z - 3.5)
    dy₂/dt = (-y₂ + x₂⁴) / τ₀

Low-pass filter:
    dg/dt = -0.01(g - 0.1x₁)
```

### Key Parameters

| Parameter | Symbol | Default | Description |
|-----------|--------|---------|-------------|
| Excitability | x₀ | -2.2 (healthy), -1.6 (EZ) | Controls seizure threshold |
| Time constant | r | 0.00035 | Slow variable dynamics |
| External input 1 | I_ext1 | 3.1 | Baseline excitation (Pop 1) |
| External input 2 | I_ext2 | 0.45 | Baseline excitation (Pop 2) |
| Tau | τ₀ | 2857 | Spike-wave time scale |
| Coupling strength | K | 0.1 | Global network coupling |
| Conduction velocity | v | 3.0 mm/ms | Signal propagation speed |

### Bifurcation Dynamics

The Epileptor exhibits a **saddle-node bifurcation** controlled by the excitability parameter x₀:

- **x₀ < -2.0** → Stable fixed point (interictal/healthy state)
- **x₀ > -2.0** → Limit cycle (ictal/seizure state)

## 📊 Data Sources

### 1. Real Patient SEEG — HUP iEEG Epilepsy Dataset

This project integrates real patient intracranial EEG data from the **Hospital of the University of Pennsylvania (HUP) iEEG Dataset**, publicly available on OpenNeuro.

| Field | Value |
|-------|-------|
| **Dataset** | HUP iEEG Dataset |
| **OpenNeuro ID** | [ds004100](https://openneuro.org/datasets/ds004100) |
| **Patients** | 58 drug-resistant epilepsy patients |
| **Recording type** | SEEG (stereo-EEG) and ECoG |
| **Format** | BIDS (Brain Imaging Data Structure) |
| **Key files per patient** | EDF recordings, electrode positions (fsaverage), channel annotations (SOZ/resect), seizure event times |

#### Why This Dataset

The VEP framework requires specific data to validate patient-specific simulations. This dataset was chosen because it uniquely provides **all five** requirements in a single open-access package:

1. **SEEG recordings** — Depth electrode data (not just scalp EEG) for direct comparison with simulated local field potentials
2. **Electrode positions in standard space** — fsaverage surface RAS coordinates, allowing mapping to any brain atlas
3. **Clinically-determined SOZ channels** — Annotated in `channels.tsv` `status_description` field as `soz`, providing ground truth for the epileptogenic zone
4. **Resection zone annotations** — Channels marked `resect` identify what tissue was surgically removed
5. **Surgical outcome scores (Engel classification)** — In `participants.tsv`, enabling validation: if the model's EZ matches the resection in a seizure-free (Engel 1A) patient, the model is correct

#### Selected Patients

Two patients were downloaded for initial validation, chosen for SEEG implant type, mesial temporal lobe (MTL) target, and Engel 1A outcome (seizure-free, meaning the clinical SOZ identification was correct):

| Patient | Implant | Target | Engel | Channels | SOZ Channels | Resected Channels |
|---------|---------|--------|-------|----------|--------------|-------------------|
| **HUP116** | SEEG | MTL | 1A | 52 (50 good) | RA1-4, RH1-4 | RA3-4, RH2-4 |
| **HUP185** | SEEG | MTL | 1A | 120+ | (annotated in data) | (annotated in data) |

#### Dataset Structure (BIDS)

```
datasets/ds004100/
├── participants.tsv                    # All 58 patients: age, sex, implant, target, engel, outcome
├── sub-HUP116/
│   └── ses-presurgery/
│       └── ieeg/
│           ├── *_ieeg.edf              # Raw SEEG recording (EDF format)
│           ├── *_ieeg.json             # Recording metadata (500 Hz, 52 SEEG channels)
│           ├── *_channels.tsv          # Channel status: good/bad, soz, resect annotations
│           ├── *_electrodes.tsv        # Electrode positions in fsaverage space (mm)
│           ├── *_coordsystem.json      # Coordinate system description
│           └── *_events.tsv            # Seizure onset/offset times (seconds)
└── sub-HUP185/
    └── ...                             # Same structure
```

#### Downloading More Patients

The full dataset has 58 patients. To download additional ones:

```bash
pip install openneuro-py
openneuro-py download --dataset ds004100 --include sub-HUPXXX datasets/ds004100/
```

#### Coordinate System and the TVB-to-fsaverage Transform

A critical technical detail: the electrode positions from the dataset are in **fsaverage surface RAS** coordinates, but the TVB atlas (`centres.txt`) uses a **rotated coordinate system** where the y-axis separates hemispheres (right=negative, left=positive), unlike standard MNI/fsaverage where the x-axis does this.

**Evidence of mismatch** (from TVB atlas centres.txt):
```
rAMYG center: y = -11.7    (right hemisphere = negative y)
lAMYG center: y = +16.5    (left hemisphere = positive y)
```

In standard fsaverage/MNI, the x-axis separates hemispheres, not y.

**The transform applied before distance computation:**
```python
mapped_x = -TVB_y      # Flip hemisphere axis to standard x
mapped_y =  TVB_x      # Former x becomes y
mapped_z =  TVB_z      # z unchanged
```

**Validation** — Without the transform, right hippocampus electrodes (RH1-4) incorrectly mapped to cingulate cortex (18mm away). With the transform, they correctly map to `rHC` (right hippocampus, 4mm away).

> **Note on units:** The coordsystem JSON says coordinates are in meters, but the actual values (e.g., `[16.1, -4.4, -29.5]`) are already in millimeter-scale fsaverage surface RAS. No unit conversion is applied.

#### Parameter Tuning for Patient Simulations

Default VEP parameters cause universal seizure propagation (all 76 regions recruited within 1 second). The patient pipeline uses tuned parameters:

| Parameter | Default | Patient Pipeline | Why |
|-----------|---------|------------------|-----|
| Coupling (G) | 10.0 | **8.0** | Reduces network drive to prevent runaway propagation |
| x0_healthy | -2.2 | **-2.32** | Moves healthy regions further from seizure threshold (-2.05) |
| x0_ez | -1.6 | -1.6 | Unchanged — EZ regions still seize |

With these values, simulations show realistic focal-to-bilateral propagation with ~5-15 regions recruited (instead of all 76).

The **propagation zone (PZ)** is automatically identified as the strongest structural connectivity neighbors of the EZ regions, filtered by a minimum connection weight threshold of 0.01.

---

### 2. Extended TVB Dataset (Local)

The brain atlas data is about 400 MB, so it is not in this repository. It comes from [The Virtual Brain's tvb-data project](https://github.com/the-virtual-brain/tvb-data). Place it at:

```
tvb_data/tvb_data/
```

This is an **extended version** of The Virtual Brain's standard dataset, containing multiple species, atlas resolutions, and sensor configurations.

---

### 📁 Directory Structure (Detailed)

#### 1. `connectivity/` — Structural Connectivity Matrices

Each `.zip` file contains the brain's wiring diagram derived from diffusion MRI tractography:

| File | Regions | Size | Contents |
|------|---------|------|----------|
| `connectivity_66.zip` | 66 | 30 KB | Desikan-Killiany atlas |
| `connectivity_68.zip` | 68 | 14 KB | FreeSurfer default |
| `connectivity_76.zip` | 76 | 44 KB | **AAL atlas (default)** |
| `connectivity_80.zip` | 80 | 37 KB | Extended AAL |
| `connectivity_96.zip` | 96 | 53 KB | Fine-grained parcellation |
| `connectivity_192.zip` | 192 | 61 KB | High-resolution |
| `connectivity_998.zip` | 998 | 567 KB | Ultra high-resolution |

**Inside each ZIP:**
```
weights.txt        # N×N matrix of connection strengths (normalized 0-1)
tract_lengths.txt  # N×N matrix of fiber distances (mm)
centres.txt        # N×4 table: [label, x, y, z] MNI coordinates
```

---

#### 2. `surfaceData/` — Cortical Mesh Surfaces

3D triangulated meshes of the cortical surface for visualization:

| File | Vertices | Triangles | Size | Description |
|------|----------|-----------|------|-------------|
| `cortex_16384.zip` | 16,384 | 32,760 | 638 KB | Standard resolution |
| `cortex_80k.zip` | 81,924 | 163,840 | 2.7 MB | High resolution |
| `cortex_2x120k.zip` | 240,000 | ~480,000 | 13.5 MB | Ultra high-res (both hemispheres) |

**Inside each ZIP:**
```
vertices.txt    # V×3 matrix of [x, y, z] coordinates (mm)
triangles.txt   # T×3 matrix of vertex indices forming each triangle
normals.txt     # V×3 matrix of surface normal vectors
```

---

#### 3. `regionMapping/` — Vertex-to-Region Assignments

Maps each cortical mesh vertex to its corresponding brain region:

| File | Mesh | Atlas | Description |
|------|------|-------|-------------|
| `regionMapping_16k_76.txt` | 16k | 76 | Standard mapping |
| `regionMapping_16k_192.txt` | 16k | 192 | High-res atlas on standard mesh |
| `regionMapping_80k_80.txt` | 80k | 80 | High-res mesh mapping |

**Format:** Single column of integers (16,384 or 81,924 lines), one per vertex, indicating region index (0 to N-1).

---

#### 4. `macaque_v3/` — 🐵 Macaque Primate Brain

Non-human primate data for translational neuroscience:

| File | Size | Description |
|------|------|-------------|
| `connectivity_84.zip` | 355 KB | 84-region macaque structural connectivity |
| `surface_147k.zip` | 21.7 MB | High-resolution macaque cortex mesh |
| `regionMapping_147k_84.txt` | 3.7 MB | Vertex-to-region mapping |
| `volumeMap_inF99.nii.gz` | 113 KB | Volumetric parcellation (NIfTI) |

---

#### 5. `mouse/` — 🐭 Rodent Brain Data

Mouse brain atlases for small animal modeling:

```
mouse/
├── allen_2mm/                    # Allen Institute Mouse Brain Atlas
│   ├── Connectivity.h5           # 226 KB - HDF5 connectivity matrix
│   ├── ConnectivityAllen2mm.zip  # 368 KB - Alternative format
│   ├── RegionVolumeMapping.h5    # 14.5 MB - 3D volume labels
│   ├── StructuralMRI.h5          # 9.7 MB - Reference MRI
│   └── Volume.h5                 # 33 KB - Volume definition
│
└── calabrese/                    # Calabrese Mouse Atlas
    ├── Connectivity_Calabrese.zip # 783 KB - Connectivity
    ├── Structural_MRI.nii        # 9.6 MB - NIfTI MRI
    └── Vol_Calabrese.nii         # 9.6 MB - Volume
```

---

#### 6. `sensors/` — Electrode Configurations

Sensor positions for EEG, MEG, and SEEG recordings:

| File | Sensors | Modality | Description |
|------|---------|----------|-------------|
| `eeg_63.txt` | 63 | EEG | Standard 10-20 system |
| `eeg_brainstorm_65.txt` | 65 | EEG | Brainstorm format |
| `meg_248.txt` | 248 | MEG | 4D Neuroimaging system |
| `meg_brainstorm_276.txt` | 276 | MEG | CTF MEG system |
| `seeg_588.txt` | 588 | SEEG | Stereo-EEG depth electrodes |
| `seeg_brainstorm_960.txt` | 960 | SEEG | High-density SEEG |

**Format:** Each line contains `[label, x, y, z]` in MNI space (mm).

---

#### 7. `projectionMatrix/` — Lead Field Matrices

Pre-computed forward models mapping brain sources to sensor measurements:

| File | Size | Description |
|------|------|-------------|
| `projection_eeg_62_surface_16k.mat` | 7.8 MB | EEG 62-ch → 16k surface |
| `projection_eeg_65_surface_16k.npy` | 8.5 MB | EEG 65-ch → 16k surface |
| `projection_meg_276_surface_16k.npy` | 36.2 MB | MEG 276-ch → 16k surface |
| `projection_seeg_588_surface_16k.npy` | 77.1 MB | SEEG 588-ch → 16k surface |

---

#### 8. `dti_pipeline_toronto/` — Raw DTI Processing

Original diffusion tensor imaging data and processing pipeline:

| File | Size | Description |
|------|------|-------------|
| `InputDTI_Toronto.zip` | 5.6 MB | Raw DTI tensors (Toronto dataset) |
| `InputDTI_AnaSolodkin.zip` | 43.5 MB | Extended DTI dataset |
| `output_ConnectionCapacityMatrix.csv` | 50 KB | Derived connectivity weights |
| `output_ConnectionDistanceMatrix.csv` | 50 KB | Derived tract lengths |

---

### Available Brain Atlases Summary

| Regions | Species | Atlas Name | Mesh | Use Case |
|---------|---------|------------|------|----------|
| 66 | Human | Desikan-Killiany | 16k | Fast prototyping |
| 68 | Human | FreeSurfer default | 16k | Standard analysis |
| **76** | Human | AAL (Automated Anatomical Labeling) | 16k | **Clinical VEP (default)** |
| 80 | Human | Extended AAL | 80k | High-resolution |
| 96 | Human | Fine-grained | 16k | Detailed regional analysis |
| 192 | Human | High-resolution | 16k | Research applications |
| 998 | Human | Schaefer/HCP | 80k | Maximum spatial detail |
| 84 | Macaque | CoCoMac/F99 | 147k | Translational primate research |

---

### Data Origin & References

The connectivity data is derived from:

1. **Diffusion MRI Tractography**
   - Probabilistic streamline tracking through white matter
   - Connection weights = number of streamlines between regions
   - Source: Human Connectome Project (HCP), Toronto DTI pipeline

2. **Automated Anatomical Labeling (AAL) Atlas**
   - Tzourio-Mazoyer et al. (2002) *NeuroImage*
   - 76 cortical and subcortical regions
   - Standard parcellation for clinical epilepsy studies

3. **MNI Coordinate System**
   - Montreal Neurological Institute standard space
   - Region centers derived from atlas centroids

4. **Allen Brain Atlas** (Mouse data)
   - Allen Institute for Brain Science
   - 2mm resolution mouse connectivity

---

## 🔧 Implementation Details

### Architecture

```
brain-modeling-research/
├── tvb_data/               # Brain atlas data (connectivity, meshes, sensors)
│   └── tvb_data/
│
├── datasets/               # Real patient data (BIDS format)
│   └── ds004100/           # HUP iEEG Epilepsy Dataset
│       ├── participants.tsv
│       ├── sub-HUP116/     # Patient SEEG + electrodes + SOZ
│       └── sub-HUP185/
│
├── vep/                    # Core simulation package
│   ├── config.py           # Simulation parameters
│   ├── anatomy.py          # Multi-atlas data loading
│   ├── epileptor.py        # Neural mass model (JIT)
│   ├── simulator.py        # Time integration with delays
│   ├── forward.py          # SEEG forward model
│   ├── visualizer.py       # 3D brain + time series
│   ├── surgery.py          # Virtual resection modeling
│   ├── inference.py        # Bayesian parameter estimation
│   └── analysis.py         # Epileptogenicity index
│
├── pipeline.py             # CLI entry point (atlas simulation)
├── patient_pipeline.py     # Patient-specific VEP pipeline (real SEEG data)
└── app.py                  # PyQt6 GUI
```

### Performance Optimizations

1. **Numba JIT Compilation**: Epileptor equations compiled to LLVM machine code (~1000x speedup)
2. **Ring Buffer Delays**: Circular buffer for transmission delays (O(1) memory access)
3. **Downsampled Storage**: Save every 1ms to reduce memory (dt=0.05ms runtime)

### Transmission Delays

```
τᵢⱼ = Lᵢⱼ / v

where:
    Lᵢⱼ = tract length between regions (mm)
    v = conduction velocity (3.0 mm/ms)
    τᵢⱼ = delay (typically 0-50 ms)
```

---

## 🚀 Usage

### Installation

```bash
# Create virtual environment
python -m venv tvb_env
source tvb_env/bin/activate

# Install dependencies
pip install numpy numba plotly tqdm tvb-library mne
```

### Running the Atlas Pipeline

```bash
# List available atlases
python pipeline.py --list-atlases

# Standard 76-region human simulation
python pipeline.py --duration 4000 --output vep_report.html

# High-resolution 192-region simulation
python pipeline.py --atlas 192 --cortex 80k --duration 4000

# Macaque brain simulation
python pipeline.py --atlas 84 --duration 4000 --output macaque_report.html

# Resume from checkpoint
python pipeline.py --checkpoint checkpoint.npz --output from_checkpoint.html
```

### Running the Patient-Specific Pipeline

```bash
# List available patients (shows download status)
python patient_pipeline.py --list

# Run VEP simulation for patient HUP116 (default)
python patient_pipeline.py

# Run for a different patient
python patient_pipeline.py --patient HUP185

# Custom duration and output
python patient_pipeline.py --patient HUP116 --duration 6000 --output my_report.html
```

The patient pipeline:
1. Loads real SEEG recordings from the BIDS dataset (EDF format via MNE)
2. Reads electrode positions and maps them to TVB atlas regions (with coordinate transform)
3. Identifies the epileptogenic zone from clinically-annotated SOZ channels
4. Automatically determines propagation zone from structural connectivity neighbors
5. Runs VEP simulation with patient-specific EZ/PZ configuration
6. Generates a 4-panel HTML report comparing real SEEG vs simulated LFP

### CLI Arguments

**pipeline.py** (atlas simulation):

| Argument | Default | Description |
|----------|---------|-------------|
| `--atlas` | 76 | Brain atlas (66, 68, 76, 80, 96, 192, 998, 84) |
| `--cortex` | 16k | Cortex resolution (16k, 80k, 120k) |
| `--duration` | 4000 | Simulation time (ms) |
| `--output` | vep_report.html | Output HTML path |
| `--checkpoint` | None | Load saved simulation |
| `--list-atlases` | - | Show available atlases |

**patient_pipeline.py** (real patient data):

| Argument | Default | Description |
|----------|---------|-------------|
| `--patient` | HUP116 | Patient ID (e.g. HUP116, HUP185) |
| `--atlas` | 76 | Brain atlas regions |
| `--duration` | 4000 | Simulation duration (ms) |
| `--output` | patient_{ID}_report.html | Output HTML report |
| `--list` | - | List available patients |

---

## 📈 Visualization

The pipeline generates an interactive HTML report with:

### 1. 3D Brain Model
- Translucent light-blue cortical mesh (16k-80k vertices)
- Color-coded **region nodes** (spheres at atlas region centers):
  - **Red** (`#ff3333`): Epileptogenic Zone (EZ) — regions where seizures originate
  - **Orange** (`#ffaa00`): Propagation Zone (PZ) — regions recruited during seizure spread
  - **Blue** (`#4488ff`): Healthy regions — no seizure activity
- Color-coded **SEEG electrodes** (diamond markers, patient pipeline only):
  - **Red**: SOZ (Seizure Onset Zone) channels — clinically determined seizure contacts
  - **Green** (lime): Non-SOZ channels — electrodes not involved in seizure onset
- Hover tooltips with region/electrode names and status
- Interactive rotation, zoom, and pan

### 2. Time Series Plot
- Neural activity (x1) for EZ and top propagated regions
- Proper axis labels and non-overlapping legend

### 3. Patient Report (patient_pipeline.py) — Additional Panels
- **Real SEEG**: Actual ictal recording from patient, windowed around seizure onset, with SOZ channels in red and non-SOZ in blue
- **Simulated LFP**: VEP model output for EZ and PZ regions, for side-by-side comparison
- **SOZ Region Mapping**: Bar chart showing how many SOZ and resected channels map to each brain region

---

## 📊 Research Context & Clinical Translation

### EPINOV Clinical Trial (NCT03643016)

This pipeline implements the same computational methodology being validated in the **EPINOV clinical trial** — the largest randomized controlled trial ever conducted in epilepsy surgery:

| Field | Value |
|-------|-------|
| **Enrollment** | 356 patients (prospective) |
| **Centers** | 13 epilepsy surgery centers across France |
| **Design** | Randomized: VEP-guided surgery vs standard clinical evaluation |
| **PI** | Fabrice Bartolomei & Viktor K. Jirsa |
| **Industrial partner** | Dassault Systemes (3DEXPERIENCE platform) |
| **Status** | Enrollment complete; 166 VEP reports produced; evaluation phase concludes late 2026 |
| **First results** | Presented at EBRAINS Summit 2025 — "less invasive, more precise, more effective" |

**Source:** [ClinicalTrials.gov](https://clinicaltrials.gov/study/NCT03643016), [INS/EPINOV](https://ins-amu.fr/epinov)

### Virtual Brain Twins Paradigm (2024-2025)

The field has evolved from "Virtual Epileptic Patient" to **Virtual Brain Twins** — personalized, generative, and adaptive brain models. Key advances:

- **Wang et al. (2025)** — *Nature Computational Science*: Virtual brain twins for stimulation, introducing non-invasive temporal interference (TI) diagnostics
- **Wang et al. (2024)** — *National Science Review*: Comprehensive VBT framework for epilepsy, Alzheimer's, MS, Parkinson's
- **Dollomaja et al. (2025)** — *PLOS Computational Biology*: 30-patient virtual cohort with known ground truth (benchmark for VEP implementations)

### Key Clinical Validation Results

| Study | N | Key Result |
|-------|---|------------|
| Wang et al. 2023 (*Sci. Transl. Med.*) | 53 | VEP precision 0.6; FDR 0.028 in seizure-free patients |
| Makhalova et al. 2022 (*Epilepsia*) | 53 | Non-resected VEP regions predict persistent seizures |
| Proix et al. 2017 (*Brain*) | 15 | Patient-specific connectome predicts seizure propagation |
| Kini et al. 2019 (*Brain*) | 28 | Virtual resection AUC 0.89 for outcome prediction |

### Inference Methods Evolution

| Method | Paper | Speed | Accuracy |
|--------|-------|-------|----------|
| MAP (L-BFGS-B) | Jirsa 2017 | Minutes | Baseline |
| MCMC (Metropolis) | Hashemi 2020 | Hours | Good |
| HMC (Self-tuning) | Jha 2022 | Hours | Better convergence |
| SBI-VEP (Normalizing Flows) | Hashemi 2023 | **Instant** (after training) | Equivalent |
| VBI Toolkit (GPU-accelerated) | Ziaeemehr 2025 | **Instant** | **100% EZ accuracy** (synthetic) |
| Global Optimization (SaCeSS) | Penas 2024 | Minutes | **100% EZ classification** |

For the complete literature review, see [LITERATURE_REVIEW.md](LITERATURE_REVIEW.md).

---

## 📚 References

### Primary Citations

```bibtex
@article{jirsa2017virtual,
  title={The Virtual Epileptic Patient: Individualized whole-brain models of epilepsy spread},
  author={Jirsa, Viktor K and Proix, Timothée and Perdikis, Dionysios and others},
  journal={Neuroimage},
  volume={145},
  pages={377--388},
  year={2017},
  publisher={Elsevier}
}

@article{jirsa2014epileptor,
  title={On the nature of seizure dynamics},
  author={Jirsa, Viktor K and Stacey, William C and Quilichini, Pascale P and others},
  journal={Brain},
  volume={137},
  number={8},
  pages={2210--2230},
  year={2014},
  publisher={Oxford University Press}
}

@article{proix2014permittivity,
  title={Permittivity coupling across brain regions determines seizure recruitment in partial epilepsy},
  author={Proix, Timothée and Bartolomei, Fabrice and Chauvel, Patrick and Bernard, Christophe and Jirsa, Viktor K},
  journal={Journal of Neuroscience},
  volume={34},
  number={45},
  pages={15009--15021},
  year={2014}
}

@article{wang2023delineating,
  title={Delineating epileptogenic networks using brain imaging data and personalized modeling in drug-resistant epilepsy},
  author={Wang, Huifang E and Triebkorn, Paul and others},
  journal={Science Translational Medicine},
  volume={15},
  number={680},
  pages={eabp8982},
  year={2023}
}

@article{jirsa2023personalised,
  title={Personalised virtual brain models in epilepsy},
  author={Jirsa, Viktor K and Wang, Huifang E and Triebkorn, Paul and others},
  journal={The Lancet Neurology},
  volume={22},
  number={5},
  pages={443--454},
  year={2023}
}

@article{wang2025vbt,
  title={Virtual brain twins for stimulation in epilepsy},
  author={Wang, Huifang E and Dollomaja, Borana and others},
  journal={Nature Computational Science},
  volume={5},
  pages={754--768},
  year={2025}
}

@article{hashemi2020bvep,
  title={The Bayesian Virtual Epileptic Patient},
  author={Hashemi, Meysam and Vattikonda, Anirudh N and others},
  journal={NeuroImage},
  volume={217},
  pages={116839},
  year={2020}
}

@article{hashemi2023sbivep,
  title={Amortized Bayesian inference on generative dynamical network models of epilepsy using deep neural density estimators},
  author={Hashemi, Meysam and Vattikonda, Anirudh N and others},
  journal={Neural Networks},
  volume={163},
  pages={178--194},
  year={2023}
}

@article{makhalova2022validation,
  title={Virtual epileptic patient brain modeling: Relationships with seizure onset and surgical outcome},
  author={Makhalova, Julia and Wang, Huifang E and others},
  journal={Epilepsia},
  volume={63},
  number={8},
  pages={1942--1955},
  year={2022}
}

@article{sanzleon2013virtual,
  title={The Virtual Brain: a simulator of primate brain network dynamics},
  author={Sanz-Leon, Paula and Knock, Stuart A and Woodman, Marmaduke M and others},
  journal={Frontiers in Neuroinformatics},
  volume={7},
  pages={10},
  year={2013},
  publisher={Frontiers}
}
```

### Dataset Citation

If you use the patient pipeline with the HUP iEEG dataset, please also cite:

```bibtex
@misc{ds004100,
  title={HUP iEEG Dataset},
  author={Bernabei, John M and others},
  year={2022},
  publisher={OpenNeuro},
  doi={10.18112/openneuro.ds004100.v1.1.3}
}
```

### Additional Resources

- [The Virtual Brain Official Website](https://www.thevirtualbrain.org/)
- [TVB Documentation](https://docs.thevirtualbrain.org/)
- [EBRAINS Platform](https://ebrains.eu/)
- [EPINOV Clinical Trial](https://ins-amu.fr/epinov)
- [BVEP Code (GitHub)](https://github.com/ins-amu/BVEP)
- [VBI Toolkit (GitHub)](https://github.com/ins-amu/vbi)
- [Allen Brain Atlas](https://atlas.brain-map.org/) (Mouse data)

---

## 📄 License

This project is for research and educational purposes. TVB is distributed under GPL-3.0.

---

## 🤝 Acknowledgments

- **Institut de Neurosciences des Systèmes (INS)**, Marseille, France
- **The Virtual Brain Consortium**
- **Human Brain Project / EBRAINS**
- **Allen Institute for Brain Science** (Mouse atlas data)
