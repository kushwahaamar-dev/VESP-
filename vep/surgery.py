"""
Virtual Resection & Lesion Modeling
====================================
In-silico surgical interventions on the brain network model.

Based on:
    Jirsa et al. (2017) — Virtual resection, hypothalamic hamartoma modeling
    Goodfellow et al. (2016) — Network ictogenicity predicts surgery, Sci. Rep. 6:29215
    Sinha et al. (2017) — Computational surgery outcome prediction, Brain 140(2):319-332
    Kini et al. (2019) — Virtual resection predicts outcome (AUC 0.89), Brain 142(12):3892-3905
    Makhalova et al. (2022) — Resection extent estimation, Epilepsia 63(8):1942-1955
    Sun et al. (2024) — sEEG propagation-based virtual resection, Sci. Rep. 14:25542
    Li et al. (2025) — AR connectivity + virtual resection (87.5%), IEEE JBHI 29(3):2199-2209

Key capabilities:
    1. Virtual resection: remove brain regions from the network
    2. Lesion modeling: scale local connectivity (G_hyp) for structural anomalies
    3. Multi-lesion surgery: test multiple disconnections simultaneously
    4. Outcome prediction: compare pre/post seizure recruitment
"""

import numpy as np
import copy
import logging


logger = logging.getLogger(__name__)


class VirtualSurgery:
    """
    Simulate surgical interventions on the brain network.

    Paper (Jirsa et al. 2017): "Surgical strategies can be systematically
    tested within the VEP model... VEP models allow not only to parametrically
    vary the size of the resection focus, but also to employ multiple lesions
    at different locations."
    """

    def __init__(self, anatomy):
        """
        Args:
            anatomy: BrainAnatomy object (original, unmodified)
        """
        self.original_anatomy = anatomy
        self.modified_anatomy = None
        self.resected_regions = []
        self.lesion_params = {}

    def virtual_resection(self, region_indices):
        """
        Simulate surgical resection by removing regions from the network.

        Resection sets all incoming and outgoing connections of the
        resected regions to zero, effectively disconnecting them.

        Args:
            region_indices: list of region indices to resect

        Returns:
            modified_anatomy: BrainAnatomy with resected regions
        """
        region_indices = list(region_indices)
        self.resected_regions = region_indices

        self.modified_anatomy = copy.deepcopy(self.original_anatomy)

        # Zero all connections to/from resected regions
        for idx in region_indices:
            self.modified_anatomy.weights[idx, :] = 0.0
            self.modified_anatomy.weights[:, idx] = 0.0
            self.modified_anatomy.distances[idx, :] = 0.0
            self.modified_anatomy.distances[:, idx] = 0.0

        logger.info(
            f"Virtual resection: removed {len(region_indices)} regions "
            f"({self._format_labels(region_indices)})"
        )

        return self.modified_anatomy

    def virtual_disconnection(self, region_pairs):
        """
        Simulate selective disconnection (fiber tract transection).

        Removes specific connections while preserving the regions themselves.
        Useful for modeling disconnection surgery or tract-specific lesions.

        Args:
            region_pairs: list of (i, j) tuples — connections to remove

        Returns:
            modified_anatomy: BrainAnatomy with disconnected pathways
        """
        self.modified_anatomy = copy.deepcopy(self.original_anatomy)

        for i, j in region_pairs:
            self.modified_anatomy.weights[i, j] = 0.0
            self.modified_anatomy.weights[j, i] = 0.0

        logger.info(f"Virtual disconnection: severed {len(region_pairs)} connections")
        return self.modified_anatomy

    def model_lesion(self, region_indices, connectivity_scale, label="lesion"):
        """
        Model a structural lesion by scaling local connectivity.

        Paper (Jirsa et al. 2017): "We delineated the hamartoma in the MRI
        scan... The local connectivity strength is scaled up parametrically
        by a scalar factor G_hyp to quantify the effect of the hamartoma."

        Args:
            region_indices:     indices of lesional regions
            connectivity_scale: scalar multiplier (G_hyp) for local connectivity
                                >1 = increased connectivity (e.g. hamartoma)
                                <1 = decreased connectivity (e.g. gliosis)
            label:              name for this lesion

        Returns:
            modified_anatomy: BrainAnatomy with modified local connectivity
        """
        if self.modified_anatomy is None:
            self.modified_anatomy = copy.deepcopy(self.original_anatomy)

        self.lesion_params[label] = {
            'regions': region_indices,
            'scale': connectivity_scale
        }

        for idx in region_indices:
            self.modified_anatomy.weights[idx, :] *= connectivity_scale
            self.modified_anatomy.weights[:, idx] *= connectivity_scale

        # Re-normalize
        max_w = np.max(self.modified_anatomy.weights)
        if max_w > 0:
            self.modified_anatomy.weights /= max_w

        logger.info(
            f"Lesion modeled ({label}): {len(region_indices)} regions, "
            f"G_hyp = {connectivity_scale}"
        )

        return self.modified_anatomy

    def evaluate_surgery(self, simulator_class, ez_indices, pz_indices=None,
                         duration=4000.0, n_trials=5):
        """
        Evaluate a surgical plan by comparing pre/post seizure dynamics.

        Runs multiple trials to assess:
            1. Number of recruited regions (pre vs post)
            2. Seizure frequency reduction
            3. Propagation changes

        Args:
            simulator_class: Simulator class (imported to avoid circular deps)
            ez_indices:      EZ region indices (using original numbering)
            pz_indices:      PZ region indices
            duration:        simulation duration per trial (ms)
            n_trials:        number of simulation trials

        Returns:
            report: dict with pre/post comparison metrics
        """
        report = {
            'resected_regions': self.resected_regions,
            'lesion_params': self.lesion_params,
            'pre_surgery': {'recruited': [], 'onset_counts': []},
            'post_surgery': {'recruited': [], 'onset_counts': []},
        }

        # Adjust EZ indices for resection (skip resected regions)
        post_ez = [i for i in ez_indices if i not in self.resected_regions]
        post_pz = None
        if pz_indices is not None:
            post_pz = [i for i in pz_indices if i not in self.resected_regions]

        for trial in range(n_trials):
            # Pre-surgery simulation
            pre_sim = simulator_class(self.original_anatomy)
            _, _, _, pre_onsets = pre_sim.run(
                ez_indices, pz_indices, duration=duration, apply_filter=False
            )
            pre_recruited = int(np.sum(pre_onsets > 0))
            report['pre_surgery']['recruited'].append(pre_recruited)
            report['pre_surgery']['onset_counts'].append(pre_onsets.copy())

            # Post-surgery simulation
            if self.modified_anatomy is not None:
                post_sim = simulator_class(self.modified_anatomy)
                _, _, _, post_onsets = post_sim.run(
                    post_ez, post_pz, duration=duration, apply_filter=False
                )
                post_recruited = int(np.sum(post_onsets > 0))
            else:
                post_recruited = pre_recruited
                post_onsets = pre_onsets

            report['post_surgery']['recruited'].append(post_recruited)
            report['post_surgery']['onset_counts'].append(post_onsets.copy())

        # Compute summary statistics
        pre_mean = np.mean(report['pre_surgery']['recruited'])
        post_mean = np.mean(report['post_surgery']['recruited'])
        reduction = (pre_mean - post_mean) / max(pre_mean, 1) * 100

        report['summary'] = {
            'pre_recruited_mean': pre_mean,
            'post_recruited_mean': post_mean,
            'recruitment_reduction_pct': reduction,
            'n_resected': len(self.resected_regions),
        }

        logger.info(
            f"Surgery evaluation ({n_trials} trials): "
            f"pre={pre_mean:.1f} → post={post_mean:.1f} recruited regions "
            f"({reduction:.1f}% reduction)"
        )

        return report

    def compute_resection_completeness(self, resected_indices, ez_indices, vep_ez_indices=None):
        """
        Compute completeness of EZ resection.

        Paper (Makhalova et al. 2022): "The percentage of resected
        epileptogenic regions was significantly higher in seizure-free
        compared to non-seizure-free patients."

        Args:
            resected_indices: actually resected region indices
            ez_indices:       clinical EZ region indices (EZ_C)
            vep_ez_indices:   VEP-predicted EZ region indices (EZ_VEP)

        Returns:
            metrics: dict with completeness percentages
        """
        resected_set = set(resected_indices)
        ez_set = set(ez_indices)

        # Clinical EZ completeness
        ez_resected = ez_set & resected_set
        ez_completeness = len(ez_resected) / max(len(ez_set), 1) * 100
        ez_nonresected = sorted(ez_set - resected_set)

        metrics = {
            'ez_c_completeness_pct': ez_completeness,
            'ez_c_resected': sorted(ez_resected),
            'ez_c_nonresected': ez_nonresected,
            'n_ez_c_nonresected': len(ez_nonresected),
        }

        # VEP EZ completeness (if available)
        if vep_ez_indices is not None:
            vep_set = set(vep_ez_indices)
            vep_resected = vep_set & resected_set
            vep_completeness = len(vep_resected) / max(len(vep_set), 1) * 100
            vep_nonresected = sorted(vep_set - resected_set)

            # Regions detected by VEP but not by clinicians
            vep_only = sorted(vep_set - ez_set)
            vep_only_nonresected = sorted(set(vep_only) - resected_set)

            metrics.update({
                'ez_vep_completeness_pct': vep_completeness,
                'ez_vep_resected': sorted(vep_resected),
                'ez_vep_nonresected': vep_nonresected,
                'n_ez_vep_nonresected': len(vep_nonresected),
                'vep_only_detections': vep_only,
                'vep_only_nonresected': vep_only_nonresected,
            })

        logger.info(
            f"Resection completeness: EZ_C={ez_completeness:.0f}%, "
            + (f"EZ_VEP={metrics.get('ez_vep_completeness_pct', 'N/A')}%" if vep_ez_indices else "")
        )

        return metrics

    def _format_labels(self, indices):
        """Format region indices as labels."""
        if self.original_anatomy.labels is not None:
            return [self.original_anatomy.labels[i] for i in indices[:5]]
        return [str(i) for i in indices[:5]]

    def reset(self):
        """Reset to original anatomy (undo all modifications)."""
        self.modified_anatomy = None
        self.resected_regions = []
        self.lesion_params = {}
        logger.info("Surgery reset: restored original anatomy")
