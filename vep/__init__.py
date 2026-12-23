# VEP - Virtual Epileptic Patient Pipeline
"""
Production-grade implementation of personalized brain network modeling
for epilepsy surgery planning.

Based on:
    Jirsa et al. (2017) - The Virtual Epileptic Patient, NeuroImage 145:377-388
    Jirsa et al. (2014) - Epileptor neural mass model, Brain 137(8):2210-2230
    Proix et al. (2014) - Permittivity coupling, J. Neurosci. 34(45):15009-15021
    Wang et al. (2023)  - Full VEP workflow, Sci. Transl. Med. 15(680):eabp8982
    Makhalova et al. (2022) - Clinical VEP validation (53 patients), Epilepsia 63(8):1942-1955
    Hashemi et al. (2020) - Bayesian VEP inference, NeuroImage 217:116839
    Hashemi et al. (2023) - SBI-VEP amortized inference, Neural Networks 163:178-194
    Jirsa et al. (2023) - Personalised virtual brain models, Lancet Neurol. 22(5):443-454
    Wang et al. (2025)  - Virtual brain twins for stimulation, Nat. Comp. Sci. 5:754-768

Clinical trial:
    EPINOV (NCT03643016) - 356-patient randomized trial, 13 French centers (2018-2026)

Modules:
    config     - Simulation parameters and physical constants
    anatomy    - Brain connectivity and mesh loading (multi-atlas + VEP 162)
    epileptor  - 6D Epileptor model with permittivity coupling
    simulator  - Forward simulation with delays and filtering
    forward    - SEEG forward model (gain matrix, Sarvas 1987)
    inference  - Bayesian inference for x0 estimation (MAP, MCMC, SBI)
    analysis   - Epileptogenicity Index and parameter exploration
    surgery    - Virtual resection and lesion modeling
    visualizer - Interactive HTML report generation
    native     - PyVista native 3D viewer
"""

from .config import (
    SimulationConfig, PhysicsConfig, FilterConfig,
    InferenceConfig, SEEGConfig, VisualizationConfig,
    sim_config, physics_config, filter_config,
    inference_config, seeg_config, viz_config,
)
from .anatomy import BrainAnatomy
from .epileptor import Epileptor
from .simulator import Simulator
from .forward import SEEGForwardModel
from .inference import BayesianInference, SimulationBasedInference
from .fractional import FractionalEpileptor
from .surgery import VirtualSurgery

__version__ = "2.0.0"
__all__ = [
    'SimulationConfig', 'PhysicsConfig', 'FilterConfig',
    'InferenceConfig', 'SEEGConfig', 'VisualizationConfig',
    'sim_config', 'physics_config', 'filter_config',
    'inference_config', 'seeg_config', 'viz_config',
    'BrainAnatomy', 'Epileptor', 'Simulator',
    'SEEGForwardModel', 'BayesianInference', 'SimulationBasedInference',
    'FractionalEpileptor', 'VirtualSurgery',
]
