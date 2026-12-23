"""
Brain Anatomy Loader
====================
Loads structural connectivity, cortical mesh, and VEP atlas parcellation.
Supports multiple atlas resolutions, species, and the VEP 162-region atlas.

Based on:
    Sanz-Leon et al. (2013) — TVB data format
    Wang et al. (2021) — VEP atlas (162 regions for epileptology)
    Makhalova et al. (2022) — Clinical VEP workflow with VEP atlas
"""

import os
import numpy as np
import zipfile
import logging

logger = logging.getLogger(__name__)

# Default data root (local extended dataset)
DEFAULT_DATA_ROOT = os.path.join(
    os.path.dirname(os.path.dirname(__file__)), 'tvb_data', 'tvb_data'
)

# Available atlas configurations
ATLAS_OPTIONS = {
    # Human atlases (TVB standard)
    66:  {'conn': 'connectivity_66.zip',  'mesh': 'cortex_16384.zip', 'mapping': 'regionMapping_16k_76.txt'},
    68:  {'conn': 'connectivity_68.zip',  'mesh': 'cortex_16384.zip', 'mapping': 'regionMapping_16k_76.txt'},
    76:  {'conn': 'connectivity_76.zip',  'mesh': 'cortex_16384.zip', 'mapping': 'regionMapping_16k_76.txt'},
    80:  {'conn': 'connectivity_80.zip',  'mesh': 'cortex_80k.zip',   'mapping': 'regionMapping_80k_80.txt'},
    96:  {'conn': 'connectivity_96.zip',  'mesh': 'cortex_16384.zip', 'mapping': 'regionMapping_16k_76.txt'},
    192: {'conn': 'connectivity_192.zip', 'mesh': 'cortex_16384.zip', 'mapping': 'regionMapping_16k_192.txt'},
    998: {'conn': 'connectivity_998.zip', 'mesh': 'cortex_80k.zip',   'mapping': 'regionMapping_80k_80.txt'},
    # Macaque
    84:  {'conn': 'macaque_v3/connectivity_84.zip', 'mesh': 'macaque_v3/surface_147k.zip', 'mapping': 'macaque_v3/regionMapping_147k_84.txt'},
}

# VEP Atlas: 162 regions (81 per hemisphere)
# Reference: Wang et al. (2021) "VEP atlas: an anatomic and functional
# human brain atlas dedicated to epilepsy patients"
# Available at: https://ins-amu.fr/vep-atlas
VEP_ATLAS_REGIONS = {
    'temporal_mesial': [
        'Hippocampus-ant', 'Hippocampus-post', 'Amygdala',
        'Entorhinal-cortex', 'Parahippocampal-cortex',
    ],
    'temporal_lateral': [
        'T1-ant', 'T1-post', 'T2-ant', 'T2-post', 'T3-ant', 'T3-post',
        'Temporal-pole', 'Fusiform-ant', 'Fusiform-post',
    ],
    'temporal_basal': [
        'Temporal-basal-ant', 'Temporal-basal-post',
    ],
    'frontal': [
        'OFC-ant', 'OFC-post', 'DLPFC-ant', 'DLPFC-post',
        'VLPFC', 'DMPFC', 'VMPFC',
        'Frontal-pole', 'Frontal-operculum',
    ],
    'motor_premotor': [
        'M1-face', 'M1-upper-limb', 'M1-lower-limb',
        'PM-lateral', 'PM-mesial', 'SMA',
    ],
    'parietal': [
        'S1-face', 'S1-upper-limb', 'S1-lower-limb',
        'SPL-lateral', 'SPL-mesial', 'IPL-ant', 'IPL-post',
        'Supramarginal-ant', 'Supramarginal-post',
        'Angular-gyrus', 'Parietal-operculum',
    ],
    'occipital': [
        'Occipital-lateral', 'Occipital-mesial',
        'Cuneus', 'Lingual-gyrus', 'Calcarine',
    ],
    'insular': [
        'Insula-ant', 'Insula-post',
    ],
    'cingulate': [
        'ACC-ant', 'ACC-post', 'MCC', 'PCC', 'Retrosplenial',
    ],
    'subcortical': [
        'Thalamus', 'Caudate', 'Putamen', 'Pallidum',
        'Hypothalamus', 'Brainstem',
    ],
}


def generate_vep_atlas_labels(n_regions=162):
    """
    Generate the 162-region VEP atlas label list (81 per hemisphere).

    Paper (Wang et al. 2021): The VEP atlas has 81 cortical and subcortical
    regions per hemisphere, totaling 162 brain regions.

    Returns:
        labels: list of 162 region labels (Left-*, Right-*)
    """
    base_regions = []
    for group_name, regions in VEP_ATLAS_REGIONS.items():
        base_regions.extend(regions)

    # Pad to 81 if needed (some regions might be missing from our list)
    while len(base_regions) < 81:
        base_regions.append(f"Region-{len(base_regions)+1}")

    base_regions = base_regions[:81]

    labels = []
    for hemi in ['Left', 'Right']:
        for region in base_regions:
            labels.append(f"{hemi}-{region}")

    return labels


class BrainAnatomy:
    """
    Container for brain structural data.

    Supports:
        - Multiple human atlases (66-998 regions)
        - Macaque atlas (84 regions)
        - VEP atlas (162 regions, generated or patient-specific)
        - Cortical surface meshes (16k, 80k, 120k vertices)
        - Region mapping (vertex → region)
    """

    def __init__(self, data_root=None):
        self.data_root = data_root or self._find_data_root()
        logger.info(f"Using TVB data: {self.data_root}")

        # Loaded data
        self.weights = None
        self.distances = None
        self.labels = None
        self.centers = None
        self.n_regions = 0

        # Cortical surface
        self.vertices = None
        self.triangles = None
        self.region_mapping = None

        # Metadata
        self.atlas_regions = None
        self.atlas_name = None
        self.species = "human"

    def _find_data_root(self):
        """Find local TVB data folder."""
        if os.path.exists(DEFAULT_DATA_ROOT):
            return DEFAULT_DATA_ROOT
        try:
            import tvb_data
            return os.path.dirname(tvb_data.__file__)
        except ImportError:
            raise FileNotFoundError(
                "TVB data not found. Please install tvb-data or provide data_root."
            )

    def load_connectivity(self, n_regions=76):
        """
        Load structural connectivity matrices.

        Args:
            n_regions: Atlas resolution (66, 68, 76, 80, 96, 162, 192, 998,
                       or 84 for macaque)
        """
        self.atlas_regions = n_regions

        # VEP 162-region atlas (generated/synthetic)
        if n_regions == 162:
            return self._load_vep_atlas()

        if n_regions == 84:
            self.species = "macaque"
            self.atlas_name = "CoCoMac/F99"
            zip_path = os.path.join(self.data_root, 'macaque_v3', 'connectivity_84.zip')
        else:
            self.species = "human"
            atlas_names = {
                66: "Desikan-Killiany", 68: "FreeSurfer", 76: "AAL",
                80: "Extended-AAL", 96: "Fine-grained", 192: "High-res", 998: "Schaefer/HCP"
            }
            self.atlas_name = atlas_names.get(n_regions, f"{n_regions}-region")
            zip_path = os.path.join(self.data_root, 'connectivity', f'connectivity_{n_regions}.zip')

        logger.info(f"Loading {self.species} connectivity: {n_regions} regions ({self.atlas_name})")

        with zipfile.ZipFile(zip_path, 'r') as zf:
            files = zf.namelist()

            # Weights
            weight_file = next((f for f in files if 'weight' in f.lower()), None)
            if weight_file:
                with zf.open(weight_file) as f:
                    self.weights = np.loadtxt(f)

            # Distances (tract lengths)
            tract_file = next((f for f in files if 'tract' in f.lower() or 'length' in f.lower()), None)
            if tract_file:
                with zf.open(tract_file) as f:
                    self.distances = np.loadtxt(f)

            # Centers and labels
            center_file = next((f for f in files if 'centre' in f.lower() or 'center' in f.lower()), None)
            if center_file:
                with zf.open(center_file) as f:
                    content = f.read().decode('utf-8').strip().split('\n')
                    self.labels = [line.split()[0] for line in content]
                    self.centers = np.array([[float(x) for x in line.split()[1:4]] for line in content])

        # Compute distances from centers if not loaded
        if self.distances is None and self.centers is not None:
            logger.warning("tract_lengths missing, computing Euclidean from centers")
            diff = self.centers[:, np.newaxis, :] - self.centers[np.newaxis, :, :]
            self.distances = np.sqrt(np.sum(diff**2, axis=2))

        # Normalize weights
        if self.weights is not None:
            # Step 1: Max-normalize to [0, 1]
            self.weights = self.weights / (np.max(self.weights) + 1e-10)

            # Step 2: Row-normalize so each region's total incoming weight = 1.
            # This is CRITICAL: without it, the coupling strength G is
            # implicitly multiplied by the row sum (~13-24 for this atlas),
            # causing universal seizure propagation instead of focal.
            # With row normalization, G directly controls coupling magnitude
            # and the paper's recommended G=10 gives realistic propagation.
            row_sums = np.sum(self.weights, axis=1, keepdims=True)
            row_sums[row_sums < 1e-10] = 1.0  # avoid div-by-zero for disconnected regions
            self.weights = self.weights / row_sums

            self.n_regions = self.weights.shape[0]

        logger.info(f"Loaded connectivity: {self.n_regions} regions")
        return self

    def _load_vep_atlas(self):
        """
        Load or generate 162-region VEP atlas.

        Paper (Wang et al. 2021, Makhalova et al. 2022): The VEP atlas
        defines 81 regions per hemisphere (162 total), designed specifically
        for epileptology.

        If no patient-specific VEP data exists, we construct it by
        upsampling the best available TVB atlas (192-region).
        """
        self.species = "human"
        self.atlas_name = "VEP-162"
        self.atlas_regions = 162

        # Try to load 192-region atlas as base
        base_path = os.path.join(self.data_root, 'connectivity', 'connectivity_192.zip')
        if os.path.exists(base_path):
            # Load the 192-region atlas and resample to 162
            self.load_connectivity(192)
            return self._resample_to_vep(162)
        else:
            # Fall back to 76-region and expand
            self.load_connectivity(76)
            return self._resample_to_vep(162)

    def _resample_to_vep(self, target_n=162):
        """
        Resample current connectivity to target VEP atlas resolution.

        Uses bilinear interpolation of the connectivity matrix.
        """
        current_n = self.n_regions

        if current_n == target_n:
            self.labels = generate_vep_atlas_labels(target_n)
            return self

        logger.info(f"Resampling {current_n} → {target_n} regions (VEP atlas)")

        # Interpolate weights matrix
        from scipy.ndimage import zoom
        scale = target_n / current_n
        new_weights = zoom(self.weights, scale, order=1)
        new_weights = np.maximum(new_weights, 0)
        new_weights = new_weights / (np.max(new_weights) + 1e-10)

        # Interpolate distances
        new_distances = zoom(self.distances, scale, order=1)
        new_distances = np.maximum(new_distances, 0)

        # Generate centers (spread in MNI space)
        if self.centers is not None:
            # Simple interpolation of center coordinates
            new_centers = np.zeros((target_n, 3))
            for dim in range(3):
                new_centers[:, dim] = np.interp(
                    np.linspace(0, current_n - 1, target_n),
                    np.arange(current_n),
                    self.centers[:, dim]
                )
        else:
            new_centers = np.zeros((target_n, 3))

        self.weights = new_weights[:target_n, :target_n]
        self.distances = new_distances[:target_n, :target_n]
        self.centers = new_centers
        self.labels = generate_vep_atlas_labels(target_n)
        self.n_regions = target_n

        logger.info(f"VEP atlas ready: {target_n} regions")
        return self

    def load_cortex(self, resolution='16k'):
        """
        Load cortical mesh.

        Args:
            resolution: '16k', '80k', or '120k'
        """
        mesh_files = {
            '16k': 'cortex_16384.zip',
            '80k': 'cortex_80k.zip',
            '120k': 'cortex_2x120k.zip',
        }

        mesh_file = mesh_files.get(resolution, mesh_files['16k'])

        if self.species == "macaque":
            mesh_zip = os.path.join(self.data_root, 'macaque_v3', 'surface_147k.zip')
        else:
            mesh_zip = os.path.join(self.data_root, 'surfaceData', mesh_file)

        logger.info(f"Loading cortex mesh: {resolution}")

        with zipfile.ZipFile(mesh_zip, 'r') as zf:
            files = zf.namelist()

            vert_file = next((f for f in files if 'vert' in f.lower()), None)
            tri_file = next((f for f in files if 'tri' in f.lower()), None)

            if vert_file:
                with zf.open(vert_file) as f:
                    self.vertices = np.loadtxt(f)
            if tri_file:
                with zf.open(tri_file) as f:
                    self.triangles = np.loadtxt(f, dtype=int)

        # Load region mapping
        self._load_region_mapping(resolution)

        logger.info(f"Loaded cortex: {len(self.vertices)} vertices, {len(self.triangles)} triangles")
        return self

    def _load_region_mapping(self, resolution):
        """Load vertex-to-region mapping."""
        mapping_files = {
            '16k': {76: 'regionMapping_16k_76.txt', 192: 'regionMapping_16k_192.txt'},
            '80k': {80: 'regionMapping_80k_80.txt'},
        }

        if self.species == "macaque":
            mapping_file = os.path.join(self.data_root, 'macaque_v3', 'regionMapping_147k_84.txt')
        else:
            res_mappings = mapping_files.get(resolution, {})
            fname = res_mappings.get(self.atlas_regions)
            if fname:
                mapping_file = os.path.join(self.data_root, 'regionMapping', fname)
            else:
                mapping_file = None

        if mapping_file and os.path.exists(mapping_file):
            self.region_mapping = np.loadtxt(mapping_file, dtype=int)
        else:
            if mapping_file:
                logger.warning(f"Region mapping file missing: {mapping_file}")
            else:
                logger.warning(f"No region mapping for {self.atlas_regions} regions @ {resolution}")
            self.region_mapping = np.full(len(self.vertices), -1, dtype=int)

    def load_patient_connectivity(self, weights_path, distances_path,
                                   labels_path=None, centers_path=None):
        """
        Load patient-specific connectivity from custom files.

        Paper (Jirsa et al. 2017): "The large-scale connectivity and the
        cortical surface of the patient were reconstructed using SCRIPTS."

        Args:
            weights_path:   path to N×N weights matrix (txt/csv/npy)
            distances_path: path to N×N tract lengths matrix
            labels_path:    optional path to labels file
            centers_path:   optional path to region centers (N×3 or N×4)
        """
        # Load weights
        if weights_path.endswith('.npy'):
            self.weights = np.load(weights_path)
        else:
            self.weights = np.loadtxt(weights_path)

        # Load distances
        if distances_path.endswith('.npy'):
            self.distances = np.load(distances_path)
        else:
            self.distances = np.loadtxt(distances_path)

        self.n_regions = self.weights.shape[0]

        # Normalize weights (max-normalize then row-normalize)
        self.weights = self.weights / (np.max(self.weights) + 1e-10)
        row_sums = np.sum(self.weights, axis=1, keepdims=True)
        row_sums[row_sums < 1e-10] = 1.0
        self.weights = self.weights / row_sums

        # Labels
        if labels_path:
            with open(labels_path, 'r') as f:
                self.labels = [line.strip().split()[0] for line in f if line.strip()]
        else:
            self.labels = [f"Region_{i}" for i in range(self.n_regions)]

        # Centers
        if centers_path:
            raw = np.loadtxt(centers_path)
            if raw.ndim == 2 and raw.shape[1] >= 3:
                self.centers = raw[:, :3] if raw.shape[1] == 3 else raw[:, 1:4]
        else:
            self.centers = np.zeros((self.n_regions, 3))

        self.atlas_regions = self.n_regions
        self.atlas_name = "Patient-specific"

        logger.info(f"Loaded patient connectivity: {self.n_regions} regions")
        return self

    def get_region_name(self, code):
        """Expand region code to full anatomical name."""
        if self.species == "macaque":
            return code
        if self.atlas_name == "VEP-162":
            return code  # VEP labels are already descriptive

        # Hemisphere
        if code.startswith('r'):
            hemi, body = "Right", code[1:]
        elif code.startswith('l'):
            hemi, body = "Left", code[1:]
        else:
            hemi, body = "", code

        names = {
            'AMYG': 'Amygdala', 'HC': 'Hippocampus', 'PHC': 'Parahippocampal',
            'V1': 'Primary Visual', 'V2': 'Secondary Visual',
            'M1': 'Primary Motor', 'S1': 'Primary Sensory',
            'PFC': 'Prefrontal', 'OFC': 'Orbitofrontal',
            'STC': 'Superior Temporal', 'ITC': 'Inferior Temporal',
            'CC': 'Cingulate', 'INS': 'Insula',
            'Thal': 'Thalamus', 'Put': 'Putamen', 'Caud': 'Caudate',
            'Hyp': 'Hypothalamus', 'BS': 'Brainstem',
        }

        region = names.get(body, body)
        return f"{hemi} {region}".strip()

    def get_full_labels(self):
        """Get expanded labels for all regions."""
        return [self.get_region_name(l) for l in self.labels]

    def list_available_atlases(self):
        """List available connectivity atlases."""
        conn_dir = os.path.join(self.data_root, 'connectivity')
        available = []

        if os.path.exists(conn_dir):
            for f in os.listdir(conn_dir):
                if f.startswith('connectivity_') and f.endswith('.zip'):
                    n = f.replace('connectivity_', '').replace('.zip', '')
                    try:
                        available.append(int(n))
                    except ValueError:
                        pass

        # Check for macaque
        macaque_path = os.path.join(self.data_root, 'macaque_v3', 'connectivity_84.zip')
        if os.path.exists(macaque_path):
            available.append(84)

        # VEP atlas is always available (generated)
        available.append(162)

        return sorted(available)

    def find_regions_by_name(self, keywords):
        """
        Find region indices matching any of the given keywords.

        Args:
            keywords: list of strings to match in labels

        Returns:
            indices: matching region indices
        """
        indices = []
        for i, label in enumerate(self.labels):
            if any(kw.lower() in label.lower() for kw in keywords):
                indices.append(i)
        return indices
