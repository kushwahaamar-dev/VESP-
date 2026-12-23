# Literature Review: Virtual Epileptic Patient Framework

> **Comprehensive survey of 35+ papers** underpinning the VEP pipeline for personalized brain network modeling and epilepsy surgery planning.
>
> Last updated: 2026-03-27

---

## Table of Contents

1. [Core VEP Framework](#1-core-vep-framework)
2. [The Epileptor Neural Mass Model](#2-the-epileptor-neural-mass-model)
3. [The Virtual Brain Platform](#3-the-virtual-brain-platform)
4. [Clinical Validation Studies](#4-clinical-validation-studies)
5. [EPINOV Clinical Trial](#5-epinov-clinical-trial)
6. [Bayesian Inference & Parameter Estimation](#6-bayesian-inference--parameter-estimation)
7. [Simulation-Based Inference (SBI)](#7-simulation-based-inference-sbi)
8. [SEEG Forward Modeling & Signal Analysis](#8-seeg-forward-modeling--signal-analysis)
9. [Virtual Resection & Surgery Prediction](#9-virtual-resection--surgery-prediction)
10. [Bifurcation Analysis & Seizure Taxonomy](#10-bifurcation-analysis--seizure-taxonomy)
11. [Virtual Brain Twins (2024-2025 Paradigm)](#11-virtual-brain-twins-2024-2025-paradigm)
12. [Machine Learning & Graph Neural Networks](#12-machine-learning--graph-neural-networks)
13. [Next-Generation Neural Mass Models](#13-next-generation-neural-mass-models)
14. [Implementation Mapping](#14-implementation-mapping)

---

## 1. Core VEP Framework

### 1.1 The Virtual Epileptic Patient (Foundational Paper)

**Jirsa VK, Proix T, Perdikis D, Woodman MM, Wang H, Gonzalez-Martinez J, Bernard C, Benar C, Guye M, Chauvel P, Bartolomei F.**
"The Virtual Epileptic Patient: Individualized whole-brain models of epilepsy spread."
*NeuroImage*, 145(B):377-388, 2017.
DOI: [10.1016/j.neuroimage.2016.04.049](https://doi.org/10.1016/j.neuroimage.2016.04.049)

**Key contributions:**
- Introduces the complete VEP pipeline: patient-specific structural connectivity (from T1 MRI + dMRI tractography) → Epileptor neural mass model at each node → seizure simulation → comparison with SEEG
- Demonstrates the framework on a patient with bitemporal epilepsy and hypothalamic hamartoma
- Establishes the concept of excitability parameter x₀ controlling the epileptogenic zone
- Introduces virtual resection and stimulation as in-silico surgical planning tools
- Parameter space exploration across coupling (G), local connectivity (G_hyp), and excitability (x₀)

**Pipeline mapping:** Defines the entire architecture — `pipeline.py`, `vep/anatomy.py`, `vep/epileptor.py`, `vep/simulator.py`, `vep/surgery.py`

---

### 1.2 Permittivity Coupling Mechanism

**Proix T, Bartolomei F, Chauvel P, Bernard C, Jirsa VK.**
"Permittivity Coupling across Brain Regions Determines Seizure Recruitment in Partial Epilepsy."
*Journal of Neuroscience*, 34(45):15009-15021, 2014.
DOI: [10.1523/JNEUROSCI.1570-14.2014](https://doi.org/10.1523/JNEUROSCI.1570-14.2014)

**Key contributions:**
- Demonstrates that seizure recruitment is governed by **permittivity coupling** — signaling through the slow variable z, not the fast variables x₁/y₁
- This captures extracellular ionic diffusion and metabolic effects (timescale of seconds), matching clinical seizure spread delays
- The MINUS sign before coupling in dz/dt ensures seizure propagation: when neighbor j seizes → coupling > 0 → −coupling < 0 → z decreases → x₁ rises → seizure propagates

**Pipeline mapping:** Critical implementation detail in `vep/epileptor.py:62`:
```python
dx[:, 2] = r * (4.0 * (x1 - x0) - z - coupling)
```

---

### 1.3 Individual Brain Structure Predicts Seizure Propagation

**Proix T, Bartolomei F, Guye M, Jirsa VK.**
"Individual brain structure and modelling predict seizure propagation."
*Brain*, 140(3):641-654, 2017.
DOI: [10.1093/brain/awx004](https://doi.org/10.1093/brain/awx004)

**Key contributions:**
- First large-scale validation (15 patients) that patient-specific structural connectivity determines seizure propagation patterns
- Patient-specific virtual brain models from diffusion MRI predicted individual seizure propagation validated against SEEG
- Establishes that the connectome is the primary determinant of which regions are recruited during a seizure

**Pipeline mapping:** Validates the core assumption behind `vep/anatomy.py` — that structural connectivity (weights.txt, tract_lengths.txt) drives realistic seizure simulation.

---

### 1.4 Spatiotemporal Diversity of Seizure Propagation

**Proix T, Jirsa VK, Bartolomei F, Guye M, Truccolo W.**
"Predicting the spatiotemporal diversity of seizure propagation and termination in human focal epilepsy."
*Nature Communications*, 9:1088, 2018.
DOI: [10.1038/s41467-018-02973-y](https://doi.org/10.1038/s41467-018-02973-y)

**Key contributions:**
- Introduces a unifying perspective: seizure diversity arises from co-existence of wave propagation in excitable media and coupled-oscillator dynamics
- Multiple timescale interactions explain why the same patient has seizures with different propagation patterns
- Justifies the need for transmission delays (τᵢⱼ = Lᵢⱼ / v) in network simulations

**Pipeline mapping:** Justifies the ring buffer delay implementation in `vep/simulator.py` and the conduction velocity parameter.

---

## 2. The Epileptor Neural Mass Model

### 2.1 The Epileptor (Mathematical Foundation)

**Jirsa VK, Stacey WC, Quilichini PP, Ivanov AI, Bernard C.**
"On the nature of seizure dynamics."
*Brain*, 137(8):2210-2230, 2014.
DOI: [10.1093/brain/awu133](https://doi.org/10.1093/brain/awu133)

**Key contributions:**
- Introduces the 6D Epileptor: phenomenological neural mass model capturing seizure generation and termination
- State variables [x₁, y₁, z, x₂, y₂, g] across three timescales:
  - Fast: x₁, y₁ (seizure discharges, spikes)
  - Intermediate: x₂, y₂ (spike-wave complexes)
  - Slow: z (permittivity variable, controls seizure onset/offset)
- Saddle-node bifurcation at x₀_c ≈ −2.05 separates healthy (stable fixed point) from epileptogenic (limit cycle)
- Additive white Gaussian noise on x₂ and y₂ with variance 0.0025 (std = 0.05)
- LFP defined as −x₁ + x₂

**Pipeline mapping:** Directly implemented in `vep/epileptor.py` — the `epileptor_dfun()` JIT-compiled function and the `Epileptor` class.

---

### 2.2 Systematic Bifurcation Analysis

**El Houssaini K, Bernard C, Jirsa VK.**
"The Epileptor Model: A Systematic Mathematical Analysis Linked to the Dynamics of Seizures, Refractory Status Epilepticus, and Depolarization Block."
*eNeuro*, 7(2):ENEURO.0485-18.2019, 2020.
DOI: [10.1523/ENEURO.0485-18.2019](https://doi.org/10.1523/ENEURO.0485-18.2019)

**Key contributions:**
- Complete bifurcation analysis of the Epileptor using dynamical systems theory
- Documents all dynamic regimes: normal activity → seizures → refractory status epilepticus → depolarization block
- Different bifurcation types at seizure offset when varying parameters
- Systematically archives all behaviors of the Epileptor

**Pipeline mapping:** Explains why x₀ = −2.2 (healthy) and x₀ = −1.6 (EZ) in `vep/config.py` place regions on different sides of the bifurcation.

---

### 2.3 Taxonomy of Seizure Dynamotypes

**Saggio ML, Crisp D, Scott JM, Karber P, Kurber E, Bhatt P, et al.**
"A taxonomy of seizure dynamotypes."
*eLife*, 9:e55632, 2020.
DOI: [10.7554/eLife.55632](https://doi.org/10.7554/eLife.55632)

**Key contributions:**
- First objective Taxonomy of Seizure Dynamics (TSD) based on bifurcation theory
- The "dynamotype" = how a seizure starts, evolves, and ends — defined by its dynamic composition
- Analyzed >2,000 focal-onset seizures: found evidence of all 16 predicted dynamotypes
- Patients' dynamotypes evolve during their lifetime

**Pipeline mapping:** Provides the theoretical classification for interpreting simulation outputs from `vep/simulator.py`.

---

## 3. The Virtual Brain Platform

### 3.1 TVB Simulator

**Sanz Leon P, Knock SA, Woodman MM, Domide L, Mersmann J, McIntosh AR, Jirsa VK.**
"The Virtual Brain: a simulator of primate brain network dynamics."
*Frontiers in Neuroinformatics*, 7:10, 2013.
DOI: [10.3389/fninf.2013.00010](https://doi.org/10.3389/fninf.2013.00010)

**Key contributions:**
- Open-source neuroinformatics platform for full brain network simulations
- Provides structural connectivity, cortical surfaces, region mappings, sensor configurations, and lead-field matrices
- Enables model-based inference of neurophysiological mechanisms

**Pipeline mapping:** The `tvb_data/` directory — connectivity matrices, cortical meshes, region mappings, and sensor data.

---

### 3.2 TVB as Cloud Service on EBRAINS

**Schirner M, Domide L, Perdikis D, Triebkorn P, Stefanovski L, et al.**
"Brain simulation as a cloud service: The Virtual Brain on EBRAINS."
*NeuroImage*, 251:118973, 2022.
DOI: [10.1016/j.neuroimage.2022.118973](https://doi.org/10.1016/j.neuroimage.2022.118973)

**Key contributions:**
- TVB fully integrated into EBRAINS as a cloud service with HPC backend
- Enables large-scale parameter sweeps and cohort-level simulations
- Funded by 10M EUR Horizon Health Europe 2023 grant for continued development

---

## 4. Clinical Validation Studies

### 4.1 53-Patient Retrospective Validation

**Makhalova J, Wang HE, Bartolomei F, Guye M, Jirsa VK, et al.**
"Virtual epileptic patient brain modeling: Relationships with seizure onset and surgical outcome."
*Epilepsia*, 63(8):1942-1955, 2022.
DOI: [10.1111/epi.17310](https://doi.org/10.1111/epi.17310)

**Key contributions:**
- Largest retrospective VEP validation: 53 patients with pharmacoresistant epilepsy
- VEP precision: 64%, recall: 44% against clinically-defined EZ
- In 28 operated patients: seizure-free patients had precision 77% vs lower in non-seizure-free
- **Critical finding:** Non-seizure-free patients had significantly more VEP-detected epileptogenic regions left unresected — VEP could have identified missed EZ tissue

**Pipeline mapping:** Provides benchmarks for evaluating VEP output. The `vep/surgery.py:compute_resection_completeness()` method implements the comparison metrics from this paper.

---

### 4.2 Complete VEP Workflow — Science Translational Medicine

**Wang HE, Triebkorn P, Breyton M, Dollomaja B, Lemarechal J-D, Petkoski S, Sorrentino P, Depannemaecker D, Hashemi M, Jirsa VK.**
"Delineating epileptogenic networks using brain imaging data and personalized modeling in drug-resistant epilepsy."
*Science Translational Medicine*, 15(680):eabp8982, 2023.
DOI: [10.1126/scitranslmed.abp8982](https://doi.org/10.1126/scitranslmed.abp8982)

**Key contributions:**
- **Cover paper** — most comprehensive VEP publication to date
- Complete workflow: structural connectivity → Epileptor → Bayesian inference → EZ delineation
- VEP reproduced clinically-defined EZNs with precision of 0.6
- False discovery rate in seizure-free patients: **0.028** vs 0.407 in non-seizure-free
- Announced the EPINOV clinical trial with 356 prospective patients

**Pipeline mapping:** Gold-standard reference for the full computational pipeline implemented in this repository.

---

## 5. EPINOV Clinical Trial

### 5.1 Trial Overview

**NCT03643016** — "Improving Epilepsy Surgery Management and Prognosis Using Virtual Brain Technology"
- **PI:** Fabrice Bartolomei, Viktor K. Jirsa
- **Centers:** 13 epilepsy surgery centers in France
- **Enrollment:** 356 patients (largest randomized trial ever in epilepsy surgery)
- **Design:** Randomized — half of surgical teams receive VEP model predictions, half standard clinical evaluation
- **Status:** Enrollment complete; 166 personalized VEP reports produced; closing ceremony November 2023; evaluation phase concludes late 2026
- **Industrial partner:** Dassault Systèmes (3DEXPERIENCE platform)
- **First results:** Presented at EBRAINS Summit 2025 — case studies showed VEP-guided surgery "less invasive, more precise, and more effective"

**Sources:**
- [ClinicalTrials.gov](https://clinicaltrials.gov/study/NCT03643016)
- [INS/EPINOV](https://ins-amu.fr/epinov)
- [EBRAINS Summit 2025](https://summit2025.ebrains.eu/news/epinov-clinical-trial-virtual-brain-technology-to-support-surgery-in-drug-resistant-epilepsy)

---

## 6. Bayesian Inference & Parameter Estimation

### 6.1 The Bayesian Virtual Epileptic Patient (BVEP)

**Hashemi M, Vattikonda AN, Sip V, Guye M, Bartolomei F, Woodman MM, Jirsa VK.**
"The Bayesian Virtual Epileptic Patient: A probabilistic framework designed to infer the spatial map of epileptogenicity in a personalized large-scale brain model of epilepsy spread."
*NeuroImage*, 217:116839, 2020.
DOI: [10.1016/j.neuroimage.2020.116839](https://doi.org/10.1016/j.neuroimage.2020.116839)

**Key contributions:**
- Fuses structural data with a generative model of epileptiform discharges
- Uses NUTS (No-U-Turn Sampler) and ADVI (Automatic Differentiation Variational Inference)
- Accurately estimates the degree of epileptogenicity of brain regions from SEEG

**Pipeline mapping:** The `vep/inference.py` `BayesianInference` class implements this approach. Code available at [github.com/ins-amu/BVEP](https://github.com/ins-amu/BVEP).

---

### 6.2 Prior Information and Bayesian Model Comparison

**Hashemi M, Vattikonda AN, Sip V, Diaz-Pier S, Peyser A, Wang H, Guye M, Bartolomei F, Woodman MM, Jirsa VK.**
"On the influence of prior information evaluated by fully Bayesian criteria in a personalized whole-brain model of epilepsy spread."
*PLOS Computational Biology*, 17(7):e1009129, 2021.
DOI: [10.1371/journal.pcbi.1009129](https://doi.org/10.1371/journal.pcbi.1009129)

**Key contributions:**
- Uses fully Bayesian information criteria and leave-one-out cross-validation
- Evaluates how different prior assumptions affect posterior inference
- Demonstrates importance of proper prior specification for x₀ estimation

**Pipeline mapping:** Informs prior distributions in `vep/config.py` (`InferenceConfig`).

---

### 6.3 Spatio-temporal Seizure Propagation via Bayesian Inference

**Vattikonda AN, Hashemi M, Sip V, Woodman MM, Bartolomei F, Jirsa VK.**
"Identifying spatio-temporal seizure propagation patterns in epilepsy using Bayesian inference."
*Communications Biology*, 4:1244, 2021.
DOI: [10.1038/s42003-021-02751-5](https://doi.org/10.1038/s42003-021-02751-5)

**Key contributions:**
- Extends BVEP to capture dynamic seizure propagation (not just static epileptogenicity maps)
- Hierarchical probabilistic model capturing temporal recruitment ordering

---

### 6.4 Self-Tuning Hamiltonian Monte Carlo

**Jha J, Hashemi M, Vattikonda AN, Wang H, Jirsa VK.**
"Fully Bayesian estimation of virtual brain parameters with self-tuning Hamiltonian Monte Carlo."
*Machine Learning: Science and Technology*, 3(3):035016, 2022.
DOI: [10.1088/2632-2153/ac9037](https://doi.org/10.1088/2632-2153/ac9037)

**Key contributions:**
- Reparameterization over model configuration space for efficient posterior exploration
- Self-tuning HMC handles metastability in the Epileptor state space

---

### 6.5 Global Optimization for VEP Parameters

**Penas DR, Hashemi M, Jirsa VK, Banga JR.**
"Parameter estimation in a whole-brain network model of epilepsy: Comparison of parallel global optimization solvers."
*PLOS Computational Biology*, 20(7):e1011642, 2024.
DOI: [10.1371/journal.pcbi.1011642](https://doi.org/10.1371/journal.pcbi.1011642)

**Key contributions:**
- SaCeSS cooperative metaheuristic achieves **100% accuracy** in EZ/PZ/healthy classification (deterministic conditions)
- Bayesian hyperparameter tuning for solver optimization
- Alternative to full Bayesian inference when computational resources are limited

---

### 6.6 Data-Driven Seizure Propagation Inference

**Sip V, Hashemi M, Vattikonda AN, Woodman MM, Wang H, Scholly J, Medina Villalon S, Bartolomei F, Jirsa VK.**
"Data-driven method to infer the seizure propagation patterns in an epileptic brain from intracranial electroencephalography."
*PLOS Computational Biology*, 17(2):e1008689, 2021.
DOI: [10.1371/journal.pcbi.1008689](https://doi.org/10.1371/journal.pcbi.1008689)

**Key contributions:**
- Infers seizure dynamics in **unobserved** brain regions from partial SEEG coverage
- Leave-one-out cross-validation on 45 patients shows improved predictions
- Addresses the fundamental SEEG sampling limitation (only ~20-30% of brain regions are recorded)

**Pipeline mapping:** Validates the assumption in `patient_pipeline.py` that we can model unsampled regions using structural connectivity.

---

## 7. Simulation-Based Inference (SBI)

### 7.1 SBI-VEP: Amortized Deep Learning Inference

**Hashemi M, Vattikonda AN, Jha J, Sip V, Woodman MM, Jirsa VK.**
"Amortized Bayesian inference on generative dynamical network models of epilepsy using deep neural density estimators."
*Neural Networks*, 163:178-194, 2023.
DOI: [10.1016/j.neunet.2023.03.040](https://doi.org/10.1016/j.neunet.2023.03.040)

**Key contributions:**
- Uses deep neural density estimators (normalizing flows) for conditional density estimation
- **Amortized** — once trained, provides instant posterior estimates for new patients (no re-running MCMC)
- Efficiently estimates EZ and PZ extent from sparse SEEG recordings
- Handles non-linear latent dynamics and parameter degeneracy

**Pipeline mapping:** Future extension of `vep/inference.py` — the `SimulationBasedInference` class references this approach.

---

### 7.2 Virtual Brain Inference (VBI) Toolkit

**Ziaeemehr A, Woodman M, Domide L, Petkoski S, Jirsa VK, Hashemi M.**
"Virtual Brain Inference (VBI): A flexible and integrative toolkit for efficient probabilistic inference on virtual brain models."
*eLife* (reviewed preprint), 2025.
DOI: [10.7554/eLife.106194.3](https://doi.org/10.7554/eLife.106194.3)

**Key contributions:**
- **GPU-accelerated** toolkit supporting multiple neural mass models (including Epileptor)
- Achieves **100% accuracy** in identifying EZ/PZ/healthy zones from synthetic data
- Scales to 89+ parameters
- Uses masked autoregressive flows and neural spline flows
- Production-ready drop-in replacement for classical MCMC inference

---

## 8. SEEG Forward Modeling & Signal Analysis

### 8.1 Epileptogenicity Index (EI)

**Bartolomei F, Chauvel P, Wendling F.**
"Epileptogenicity of brain structures in human temporal lobe epilepsy: a quantified study from intracerebral EEG."
*Brain*, 131(7):1818-1830, 2008.
DOI: [10.1093/brain/awn111](https://doi.org/10.1093/brain/awn111)

**Key contributions:**
- Introduces the Epileptogenicity Index (EI): combines spectral properties (gamma oscillation appearance) with temporal properties (onset delay)
- First rigorous quantification of epileptogenicity from depth electrode recordings
- Became the standard clinical method for quantifying epileptogenicity from SEEG

**Pipeline mapping:** Implemented in `vep/analysis.py:compute_epileptogenicity_index()` and `classify_regions_by_ei()`.

---

### 8.2 Epileptogenic Networks and SEEG Signal Analysis

**Bartolomei F, Lagarde S, Wendling F, McGonigal A, Jirsa VK, Guye M, Benar C.**
"Defining epileptogenic networks: Contribution of SEEG and signal analysis."
*Epilepsia*, 58(7):1131-1147, 2017.
DOI: [10.1111/epi.13791](https://doi.org/10.1111/epi.13791)

**Key contributions:**
- Comprehensive review of SEEG + computational signal analysis for defining epileptogenic networks
- Introduces the connectivity epileptogenicity index (cEI)
- Bridges clinical SEEG practice with computational modeling

---

### 8.3 SEEG Forward Solution (Sarvas 1987)

**Sarvas J.**
"Basic mathematical and electromagnetic concepts of the biomagnetic inverse problem."
*Physics in Medicine & Biology*, 32(1):11-22, 1987.
DOI: [10.1088/0031-9155/32/1/004](https://doi.org/10.1088/0031-9155/32/1/004)

**Key contributions:**
- Point dipole in homogeneous conducting medium — the basis for the gain matrix computation
- G(r_s, r_e) = 1 / (4π σ |r_s - r_e|²)

**Pipeline mapping:** Implemented in `vep/forward.py:compute_gain_matrix()`.

---

### 8.4 VEP Spatial Resolution Effects

**Lemarechal J-D, Triebkorn P, Vattikonda AN, Hashemi M, Woodman M, Guye M, Bartolomei F, Wang HE, Jirsa VK.**
"Effects of the spatial resolution of the Virtual Epileptic Patient on the identification of epileptogenic networks."
*Imaging Neuroscience*, 2024.
DOI: [10.1162/imag_a_00153](https://doi.org/10.1162/imag_a_00153)

**Key contributions:**
- Compared high-resolution neural field (81,942 nodes) with low-resolution neural mass (162 nodes)
- **Key finding:** Low-resolution models reliably recover EZ even from high-resolution forward-simulated data
- Validated on 14 patients + synthetic datasets

**Pipeline mapping:** Validates that the 76-region default atlas in this pipeline is sufficient for clinical EZ identification.

---

## 9. Virtual Resection & Surgery Prediction

### 9.1 Network Ictogenicity Predicts Surgical Outcome

**Goodfellow M, Rummel C, Abela E, Seeck M, Wiest R, Schindler K.**
"Estimation of brain network ictogenicity predicts outcome from epilepsy surgery."
*Scientific Reports*, 6:29215, 2016.
DOI: [10.1038/srep29215](https://doi.org/10.1038/srep29215)

**Key contributions:**
- In-silico framework to evaluate effects of surgery on ictogenic brain networks
- Model predictions for optimal resection align better with actual surgery when outcome is good

---

### 9.2 Computational Surgery Outcome Prediction

**Sinha N, Dauwels J, Kaiser M, Cash SS, Westover MB, Wang Y, Taylor PN.**
"Predicting neurosurgical outcomes in focal epilepsy patients using computational modelling."
*Brain*, 140(2):319-332, 2017.
DOI: [10.1093/brain/aww299](https://doi.org/10.1093/brain/aww299)

**Key contributions:**
- Predicts surgical outcomes by simulating surgery (node removal) in silico
- **81% accuracy** in predicting surgical outcomes
- Identifies critical nodes whose removal leads to seizure freedom

**Pipeline mapping:** Validates the approach in `vep/surgery.py:evaluate_surgery()`.

---

### 9.3 Virtual Resection Predicts Surgical Outcome

**Kini LG, Bernabei JM, Mikhail F, Hadar P, Shah P, Khambhati AN, et al.**
"Virtual resection predicts surgical outcome for drug-resistant epilepsy."
*Brain*, 142(12):3892-3905, 2019.
DOI: [10.1093/brain/awz303](https://doi.org/10.1093/brain/awz303)

**Key contributions:**
- Network model validated on 28 patients with drug-resistant epilepsy
- Control centrality-based resection planning
- **AUC 0.89** for predicting surgical benefit

---

### 9.4 sEEG Propagation-Based Virtual Resection (2024)

**Sun J, Niu Y, Dong Y, Zhou M, Yao R, Ma J, Wen X, Xiang J.**
"Virtual resection evaluation based on sEEG propagation network for drug-resistant epilepsy."
*Scientific Reports*, 14:25542, 2024.
DOI: [10.1038/s41598-024-77216-w](https://doi.org/10.1038/s41598-024-77216-w)

**Key contributions:**
- Transfer entropy achieves **97.9% accuracy** in identifying propagation pathways
- Virtual resection using control centrality validated across 16 patients/32 seizures

---

### 9.5 Autoregressive Connectivity + Virtual Resection (2025)

**Li C, Su H, Liu Y.**
"Predicting Surgical Outcome in Patients With Drug-Resistant Epilepsy Using Autoregressive Connectivity and Virtual Resection."
*IEEE Journal of Biomedical and Health Informatics*, 29(3):2199-2209, 2025.
DOI: [10.1109/JBHI.2024.3510134](https://doi.org/10.1109/JBHI.2024.3510134)

**Key contributions:**
- Autoregressive connectivity + virtual resection with bistable neural mass model
- **87.5% predictive accuracy**, correctly identified all 8 poor-outcome patients

---

## 10. Bifurcation Analysis & Seizure Taxonomy

See [Section 2.2](#22-systematic-bifurcation-analysis) and [Section 2.3](#23-taxonomy-of-seizure-dynamotypes).

---

## 11. Virtual Brain Twins (2024-2025 Paradigm)

### 11.1 Virtual Brain Twins: Comprehensive Review

**Wang HE, Triebkorn P, Breyton M, Dollomaja B, Lemarechal J-D, Petkoski S, Sorrentino P, Depannemaecker D, Hashemi M, Jirsa VK.**
"Virtual brain twins: from basic neuroscience to clinical use."
*National Science Review*, 11(5):nwae079, 2024.
DOI: [10.1093/nsr/nwae079](https://doi.org/10.1093/nsr/nwae079)

**Key contributions:**
- Formalizes "virtual brain twins" as personalized, generative, and adaptive brain models
- Three personalization approaches: (1) cortical/subcortical assembly in subject-specific space; (2) direct connectivity mapping; (3) probabilistic ML parameter estimation
- Applications across epilepsy, Alzheimer's, MS, Parkinson's, and psychiatry

---

### 11.2 Virtual Brain Twins for Stimulation (Cutting Edge)

**Wang HE, Dollomaja B, Triebkorn P, Hashemi M, Lemarechal J-D, Petkoski S, Jirsa VK, et al.**
"Virtual brain twins for stimulation in epilepsy."
*Nature Computational Science*, 5:754-768, 2025.
DOI: [10.1038/s43588-025-00841-6](https://doi.org/10.1038/s43588-025-00841-6)

**Key contributions:**
- Uses stimulation-induced seizures (SEEG + temporal interference) to estimate the epileptogenic network
- Proposes **non-invasive temporal interference (TI) stimulation** as complementary diagnostic tool
- Personalized whole-brain models for 30 real patients
- Comprehensive dataset: structural data + model parameters + synthetic SEEG for three brain states

**Pipeline mapping:** Extends the stimulation functionality in `vep/epileptor.py:epileptor_dfun_with_stimulation()`.

---

### 11.3 Personalised Virtual Brain Models — Lancet Neurology

**Jirsa VK, Wang HE, Triebkorn P, Hashemi M, Lemarechal J-D, et al.**
"Personalised virtual brain models in epilepsy."
*The Lancet Neurology*, 22(5):443-454, 2023.
DOI: [10.1016/S1474-4422(23)00008-X](https://doi.org/10.1016/S1474-4422(23)00008-X)

**Key contributions:**
- Landmark clinical review in the top clinical neurology journal
- End-to-end VEP workflow description
- Sets the roadmap for clinical digital twin technology

---

### 11.4 VBT Principles and Operation

**Hashemi M, Depannemaecker D, Saggio M, Triebkorn P, Rabuffo G, Fousek J, Ziaeemehr A, Sip V, Athanasiadis A, Breyton M, Woodman M, Wang HE, Petkoski S, Sorrentino P, Jirsa VK.**
"Principles and Operation of Virtual Brain Twins."
*IEEE Proceedings*, 2025.
DOI: [10.1109/JPROC.2025.3552123](https://doi.org/10.1109/JPROC.2025.3552123)

**Key contributions:**
- Technical blueprint for VBT construction
- Network modeling with mesoscopic neuronal activity coupled through white matter
- Bridge from molecular mechanisms to whole-brain dynamics

---

### 11.5 Virtual Epilepsy Patient Cohort (Benchmark)

**Dollomaja B, Wang HE, Guye M, Makhalova J, Bartolomei F, Jirsa VK.**
"Virtual epilepsy patient cohort: Generation and evaluation."
*PLOS Computational Biology*, 21(4):e1012911, 2025.
DOI: [10.1371/journal.pcbi.1012911](https://doi.org/10.1371/journal.pcbi.1012911)

**Key contributions:**
- Generated 30 virtual epilepsy patients from real patient data (known ground truth)
- Spontaneous seizures, stimulation-induced seizures, and interictal spikes
- Patient-specific EZ configurations significantly outperformed randomized models (p<0.0001)
- First standardized virtual patient cohort for benchmarking VEP implementations

---

## 12. Machine Learning & Graph Neural Networks

### 12.1 GNN for Automated Epilepsy Surgery Planning

**Nejedly P, Hrtonova V, Pail M, Cimbalnik J, Daniel P, et al.**
"Leveraging interictal multimodal features and graph neural networks for automated planning of epilepsy surgery."
*Brain Communications*, 7(3):fcaf140, 2025.
DOI: [10.1093/braincomms/fcaf140](https://doi.org/10.1093/braincomms/fcaf140)

**Key contributions:**
- GNN integrating interictal SEEG + electrode topology + MRI features
- Best GNN: **AUPRC = 0.6897** for Engel I patients vs 0.4367 for traditional approaches
- Topology-aware learning significantly outperforms conventional neural networks

---

### 12.2 Dual-Task GNN for SOZ Localization

**Amir SA, Agaronyan A, Gaillard W, Oluigbo C, Anwar SM.**
"Dual-Task Graph Neural Network for Joint Seizure Onset Zone Localization and Outcome Prediction using Stereo EEG."
*arXiv:2505.23669*, 2025.

**Key contributions:**
- Joint GNN: seizure-freedom prediction accuracy 89.31%, SOZ localization accuracy **94.72%**
- Functional connectivity graphs with spectral, statistical, wavelet, and Hjorth features

---

### 12.3 AI-Based EZ Localization — Review

**Daida A, Zhang Y, Kanai S, Staba R, Roychowdhury V, Nariai H.**
"AI-based localization of the epileptogenic zone using intracranial EEG."
*Epilepsia Open*, 2025.
DOI: [10.1002/epi4.70130](https://doi.org/10.1002/epi4.70130)

**Key contributions:**
- Comprehensive review of CNN, RNN-LSTM, transformer architectures for EZ localization
- Key emerging approaches: HFO detection, spike-ripple analysis, attention-based saliency mapping

---

## 13. Next-Generation Neural Mass Models

### 13.1 Epileptor-2 (Biophysically Grounded)

**Chizhov AV, Zefirov AV, Amakhin DV, Bhattacharya BS, Graham LJ.**
"Minimal model of interictal and ictal discharges 'Epileptor-2'."
*PLOS Computational Biology*, 14(5):e1006186, 2018.
DOI: [10.1371/journal.pcbi.1006186](https://doi.org/10.1371/journal.pcbi.1006186)

**Key contributions:**
- 4-variable model with biophysical meaning: extracellular K⁺, intracellular Na⁺, membrane potential, synaptic resource
- K⁺ accumulation drives interictal-to-ictal transition
- Unlike Epileptor's phenomenological variables, assigns physical meaning to each state variable

---

### 13.2 Next-Generation Neural Mass with Patient-Specific Connectivity

**Gerster M, Taher H, Skoch A, Hlinka J, Guye M, Bartolomei F, Jirsa VK, Zakharova A, Olmi S.**
"Patient-Specific Network Connectivity Combined With a Next Generation Neural Mass Model to Test Clinical Hypothesis of Seizure Propagation."
*Frontiers in Systems Neuroscience*, 15:675272, 2021.
DOI: [10.3389/fnsys.2021.675272](https://doi.org/10.3389/fnsys.2021.675272)

**Key contributions:**
- Exact mean-field reduction of QIF neurons (Montbrio et al. 2015) with patient-specific connectomes
- Captures synchronization dynamics that traditional Epileptor cannot

---

### 13.3 NMM with Neuromodulation

**Depannemaecker D, et al.**
"A next generation neural mass model with neuromodulation."
*Journal of Computational Neuroscience*, 2026.
DOI: [10.1007/s10827-026-00920-1](https://doi.org/10.1007/s10827-026-00920-1)

**Key contributions:**
- Extends mean-field models with dopaminergic modulation (D1-type receptors)
- Modular framework for incorporating pharmacological effects at neural mass level

---

### 13.4 Computational Models of Epileptiform Activity — Review

**Wendling F, Benquet P, Bartolomei F, Jirsa VK.**
"Computational models of epileptiform activity."
*Journal of Neuroscience Methods*, 260:233-251, 2016.
DOI: [10.1016/j.jneumeth.2015.03.027](https://doi.org/10.1016/j.jneumeth.2015.03.027)

**Key contributions:**
- Classifies computational models into: neural mass, neural field, detailed network, formal mathematical
- Places the Epileptor in context among other computational approaches

---

## 14. Implementation Mapping

How each paper maps to this codebase:

| Module | Primary Papers | Key Implementation |
|--------|---------------|-------------------|
| `vep/epileptor.py` | Jirsa 2014, Proix 2014 | 6D Epileptor + permittivity coupling |
| `vep/simulator.py` | Jirsa 2017, Proix 2018 | Forward simulation with delays |
| `vep/anatomy.py` | Sanz Leon 2013, TVB | Multi-atlas data loading |
| `vep/forward.py` | Sarvas 1987, Makhalova 2022 | SEEG gain matrix (1/r²) |
| `vep/inference.py` | Hashemi 2020, 2023 | Bayesian + SBI parameter estimation |
| `vep/surgery.py` | Jirsa 2017, Goodfellow 2016, Sinha 2017 | Virtual resection |
| `vep/analysis.py` | Bartolomei 2008, Makhalova 2022 | Epileptogenicity Index |
| `pipeline.py` | Wang 2023, Jirsa 2017 | Full VEP workflow |
| `patient_pipeline.py` | Wang 2023, Makhalova 2022 | Patient-specific pipeline |

---

## Quick Reference: Citation Keys

For use in presentations and code documentation:

```
[Jirsa2017]     — VEP framework (NeuroImage)
[Jirsa2014]     — Epileptor model (Brain)
[Proix2014]     — Permittivity coupling (J. Neurosci.)
[Proix2017]     — Individual brain structure (Brain)
[Proix2018]     — Spatiotemporal diversity (Nat. Commun.)
[SanzLeon2013]  — The Virtual Brain (Front. Neuroinform.)
[Hashemi2020]   — BVEP Bayesian inference (NeuroImage)
[Hashemi2021]   — Prior information (PLOS Comp. Biol.)
[Hashemi2023]   — SBI-VEP deep learning (Neural Networks)
[Makhalova2022] — 53-patient validation (Epilepsia)
[Wang2023]      — Full VEP workflow (Sci. Transl. Med.)
[Jirsa2023]     — Lancet review (Lancet Neurol.)
[Wang2024]      — Virtual brain twins (Nat. Sci. Rev.)
[Wang2025]      — VBT stimulation (Nat. Comp. Sci.)
[Dollomaja2025] — Virtual patient cohort (PLOS Comp. Biol.)
[Ziaeemehr2025] — VBI toolkit (eLife)
[Bartolomei2008]— Epileptogenicity Index (Brain)
[Kini2019]      — Virtual resection AUC 0.89 (Brain)
[EPINOV]        — NCT03643016 (356-patient clinical trial)
```
