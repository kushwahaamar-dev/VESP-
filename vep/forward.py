"""
SEEG Forward Model
==================
Computes the electromagnetic forward solution mapping brain sources
to SEEG sensor measurements.

Based on:
    Sarvas (1987) — Point dipole in homogeneous medium, Phys. Med. Biol. 32(1):11-22
    Jirsa et al. (2017) — "Forward solutions" section, NeuroImage 145:377-388
    Makhalova et al. (2022) — Gain matrix and source-sensor mapping, Epilepsia 63(8)
    Lemarechal et al. (2024) — VEP spatial resolution effects, Imaging Neuroscience
    Bartolomei et al. (2017) — SEEG network analysis, Epilepsia 58(7):1131-1147

Key design decisions from the paper:
    - Point-source model in homogeneous conducting medium
    - Source orientation ignored (spatial smoothing effect)
    - Gain ∝ 1/r² (monopolar approximation)
    - Bipolar montage for clinical SEEG (difference of adjacent contacts)
    - Sparsity: most electrodes effectively measure a single region
    - Low-resolution models (76-162 regions) sufficient for clinical EZ identification
      (Lemarechal et al. 2024)
"""

import numpy as np
import logging
from .config import seeg_config

logger = logging.getLogger(__name__)


class SEEGForwardModel:
    """
    SEEG forward model: maps brain region sources to electrode measurements.

    Implements the gain matrix G such that:
        V_sensor(t) = G @ LFP_source(t)

    where G_ij = gain from source region j to sensor i.
    """

    def __init__(self, config=None):
        self.config = config or seeg_config
        self.gain_matrix = None
        self.bipolar_gain = None
        self.sensor_positions = None
        self.sensor_labels = None
        self.source_positions = None
        self.n_sensors = 0
        self.n_sources = 0

    def compute_gain_matrix(self, source_positions, sensor_positions, sensor_labels=None):
        """
        Compute the gain (lead field) matrix.

        Paper (Jirsa et al. 2017): "We compute the potential for a point
        dipole in a homogeneous medium following Sarvas (1987), ignoring
        the effect of source orientation."

        The monopolar gain for a point source is:
            G(r_s, r_e) = 1 / (4π σ |r_s - r_e|²)

        where σ is tissue conductivity.

        Args:
            source_positions:  (N_sources, 3) region centroids in MNI space (mm)
            sensor_positions:  (N_sensors, 3) electrode contact positions (mm)
            sensor_labels:     (N_sensors,) electrode contact labels (optional)

        Returns:
            gain_matrix: (N_sensors, N_sources) gain matrix
        """
        self.source_positions = np.asarray(source_positions)
        self.sensor_positions = np.asarray(sensor_positions)
        self.sensor_labels = sensor_labels
        self.n_sources = len(source_positions)
        self.n_sensors = len(sensor_positions)

        logger.info(
            f"Computing gain matrix: {self.n_sources} sources → {self.n_sensors} sensors"
        )

        sigma = self.config.conductivity
        min_dist = self.config.min_distance

        # Compute pairwise distances
        # (N_sensors, N_sources)
        diff = self.sensor_positions[:, np.newaxis, :] - self.source_positions[np.newaxis, :, :]
        distances = np.sqrt(np.sum(diff ** 2, axis=2))

        # Clamp minimum distance to avoid singularity
        distances = np.maximum(distances, min_dist)

        # Monopolar gain: G = 1 / (4π σ r²)
        self.gain_matrix = 1.0 / (4.0 * np.pi * sigma * distances ** 2)

        # Normalize rows so each sensor sums to 1 (relative contribution)
        row_sums = self.gain_matrix.sum(axis=1, keepdims=True)
        row_sums = np.maximum(row_sums, 1e-10)
        self.gain_matrix /= row_sums

        logger.info(f"Gain matrix shape: {self.gain_matrix.shape}")
        logger.info(f"Gain sparsity: {np.mean(self.gain_matrix < 0.01):.1%} near-zero entries")

        return self.gain_matrix

    def compute_bipolar_gain(self):
        """
        Compute bipolar montage gain matrix.

        Paper (Makhalova et al. 2022): "All signal analyses were performed
        in a bipolar montage."

        Bipolar montage = difference between adjacent contacts on same electrode.
        This approximates the local gradient and reduces volume conduction.

        Returns:
            bipolar_gain: (N_bipolar, N_sources) bipolar gain matrix
        """
        if self.gain_matrix is None:
            raise ValueError("Must compute monopolar gain first")

        if not self.config.bipolar:
            self.bipolar_gain = self.gain_matrix
            return self.bipolar_gain

        # Group contacts by electrode (same letter prefix)
        if self.sensor_labels is not None:
            electrodes = {}
            for i, label in enumerate(self.sensor_labels):
                # Extract electrode name (letters) from contact label
                prefix = ''.join(c for c in str(label) if not c.isdigit()).strip("'").strip("-")
                if not prefix:
                    prefix = f"E{i}"
                if prefix not in electrodes:
                    electrodes[prefix] = []
                electrodes[prefix].append(i)

            # Create bipolar pairs
            bipolar_pairs = []
            for name, contacts in sorted(electrodes.items()):
                contacts = sorted(contacts)
                for k in range(len(contacts) - 1):
                    bipolar_pairs.append((contacts[k], contacts[k + 1]))
        else:
            # Default: sequential pairs
            bipolar_pairs = [(i, i + 1) for i in range(self.n_sensors - 1)]

        n_bipolar = len(bipolar_pairs)
        self.bipolar_gain = np.zeros((n_bipolar, self.n_sources))

        for b, (c1, c2) in enumerate(bipolar_pairs):
            self.bipolar_gain[b] = self.gain_matrix[c1] - self.gain_matrix[c2]

        logger.info(f"Bipolar gain matrix: {self.bipolar_gain.shape}")
        return self.bipolar_gain

    def project(self, source_signals, bipolar=None):
        """
        Project source-level signals to sensor-level measurements.

        V_sensor(t) = G @ LFP_source(t)

        Args:
            source_signals: (T, N_sources) source LFP time series
            bipolar: use bipolar montage (default: config)

        Returns:
            sensor_signals: (T, N_sensors or N_bipolar) projected signals
        """
        use_bipolar = bipolar if bipolar is not None else self.config.bipolar

        if use_bipolar and self.bipolar_gain is not None:
            G = self.bipolar_gain
        elif self.gain_matrix is not None:
            G = self.gain_matrix
        else:
            raise ValueError("Gain matrix not computed. Call compute_gain_matrix first.")

        # V = source @ G.T  → (T, N_sensors)
        sensor_signals = source_signals @ G.T

        return sensor_signals

    def find_nearest_regions(self, sensor_idx, n_nearest=None):
        """
        Find the nearest source regions to a sensor contact.

        Paper: "three nodes per contact are used in the network model."

        Args:
            sensor_idx: index of sensor contact
            n_nearest: number of nearest regions (default: config.nodes_per_contact)

        Returns:
            indices: region indices sorted by proximity
            distances: corresponding distances
        """
        n_nearest = n_nearest or self.config.nodes_per_contact

        diff = self.source_positions - self.sensor_positions[sensor_idx]
        dists = np.sqrt(np.sum(diff ** 2, axis=1))
        sorted_idx = np.argsort(dists)

        return sorted_idx[:n_nearest], dists[sorted_idx[:n_nearest]]

    def assign_contacts_to_regions(self):
        """
        Assign each SEEG contact to its nearest brain region.

        Returns:
            assignments: dict mapping region_index → list of sensor indices
            unsampled:   list of region indices with no nearby sensors
        """
        assignments = {}
        sensor_to_region = np.zeros(self.n_sensors, dtype=int)

        for s in range(self.n_sensors):
            nearest, _ = self.find_nearest_regions(s, n_nearest=1)
            region = nearest[0]
            sensor_to_region[s] = region
            if region not in assignments:
                assignments[region] = []
            assignments[region].append(s)

        sampled = set(assignments.keys())
        all_regions = set(range(self.n_sources))
        unsampled = sorted(all_regions - sampled)

        logger.info(
            f"Sensor assignments: {len(sampled)} sampled, "
            f"{len(unsampled)} unsampled regions"
        )

        return assignments, unsampled


def load_seeg_sensors(sensor_path):
    """
    Load SEEG sensor positions from a TVB-format text file.

    Format: each line = "label x y z"

    Args:
        sensor_path: path to sensor file (e.g. seeg_588.txt)

    Returns:
        labels: list of sensor labels
        positions: (N, 3) array of positions in mm
    """
    labels = []
    positions = []

    with open(sensor_path, 'r') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 4:
                labels.append(parts[0])
                positions.append([float(parts[1]), float(parts[2]), float(parts[3])])

    positions = np.array(positions)
    logger.info(f"Loaded {len(labels)} SEEG sensors from {sensor_path}")

    return labels, positions
