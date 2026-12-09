"""
Bayesian Inference Module
=========================
Maps clinical hypotheses to Epileptor excitability parameters (x0).
"""

import numpy as np
from .._domain import match_target_regions


class VEPInference:
    def __init__(self, n_regions, region_labels, full_labels=None):
        self.n_regions = n_regions
        self.labels = region_labels
        self.full_labels = full_labels if full_labels else region_labels

    def generate_hypothesis(self, target_region_str="Temporal"):
        """Generate a synthetic posterior distribution (Epileptogenicity Values)."""
        ev_distribution = np.random.beta(0.5, 10.0, self.n_regions)
        target_indices = match_target_regions(self.full_labels, target_region_str)
        for idx in target_indices:
            ev_distribution[idx] = 0.95
        return ev_distribution

    def map_ev_to_x0(self, ev_values):
        """Map Epileptogenicity Values (0-1) to Model Parameter x0 (-2.2 to -1.6)."""
        x0 = -2.2 + (np.asarray(ev_values, dtype=np.float64) * 0.6)
        return np.clip(x0, -2.4, -1.2)
