"""
Clinical Analytics Module
=========================
Post-simulation analysis of seizure dynamics.
Calculates key biomarkers for surgical planning.
"""

from ._domain import SeizureMetrics, analyze_propagation_values


class ClinicalAnalytics:
    """Static analysis engine for VEP results."""

    @staticmethod
    def analyze_propagation(onset_times, labels, distances=None):
        """Compute seizure propagation metrics from onset times (-1 if no seizure)."""
        return analyze_propagation_values(onset_times, labels)
