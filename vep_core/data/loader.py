"""
Data Ingestion Module
=====================
Handles loading of Structural Connectivity, Cortical Mesh, and Region Mappings.
"""

import logging
import os
import zipfile
import numpy as np

from .._domain import expand_region_code

logger = logging.getLogger(__name__)


class VEPLoader:
    def __init__(self, data_root=None):
        """Initialize loader with path to tvb-data (auto-discovers if None)."""
        self.data_root = data_root or self._find_data_root()
        logger.info(f"Using data root: {self.data_root}")

    def _find_data_root(self):
        import tvb_data
        return os.path.dirname(tvb_data.__file__)

    def load_connectivity(self, n_regions=76):
        """Load weights, tract lengths, short labels, and full anatomical labels."""
        file_path = os.path.join(self.data_root, "connectivity", f"connectivity_{n_regions}.zip")

        with zipfile.ZipFile(file_path, "r") as zf:
            with zf.open("weights.txt") as f:
                weights = np.loadtxt(f)

            with zf.open("centres.txt") as f:
                content = f.read().decode("utf-8").strip().split("\n")
                labels = [line.split()[0] for line in content]
                centers = np.array([[float(x) for x in line.split()[1:4]] for line in content])

            try:
                with zf.open("tract_lengths.txt") as f:
                    lengths = np.loadtxt(f)
            except KeyError:
                logger.warning("tract_lengths.txt not found. Computing Euclidean distances.")
                diff = centers[:, np.newaxis, :] - centers[np.newaxis, :, :]
                lengths = np.sqrt(np.sum(diff ** 2, axis=2))

        max_w = float(np.max(weights)) if weights.size > 0 else 0.0
        if max_w > 0.0:
            weights = weights / max_w

        full_labels = [self._expand_label(label) for label in labels]
        return weights, lengths, labels, full_labels

    def _expand_label(self, code):
        """Convert abbreviated region code (e.g. rAMYG) to full name (Right Amygdala)."""
        return expand_region_code(code, species="human", style="core")

    def load_cortex(self):
        """Load cortical mesh: vertices (Vx3), triangles (Tx3), mapping (V -> RegionIdx)."""
        mesh_zip = os.path.join(self.data_root, "surfaceData", "cortex_16384.zip")
        mapping_file = os.path.join(self.data_root, "regionMapping", "regionMapping_16k_76.txt")

        with zipfile.ZipFile(mesh_zip, "r") as zf:
            with zf.open("vertices.txt") as f:
                vertices = np.loadtxt(f)
            with zf.open("triangles.txt") as f:
                triangles = np.loadtxt(f, dtype=int)

        mapping = np.loadtxt(mapping_file, dtype=int)
        return vertices, triangles, mapping


if __name__ == "__main__":
    loader = VEPLoader()
    w, lengths, labels, full_labels = loader.load_connectivity()
    print(f"Loaded Connectivity: shape {w.shape}")
