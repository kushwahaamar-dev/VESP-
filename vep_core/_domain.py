"""Pure-Python domain primitives for VEP / Epileptor simulations.

Zero third-party dependencies so both runtime modules and formal/property tests
can import and verify the exact same mathematical and clinical rules.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence


REGION_MAPPINGS: Dict[str, Dict[int, str]] = {
    "16k": {
        76: "regionMapping_16k_76.txt",
        192: "regionMapping_16k_192.txt",
    },
    "80k": {
        80: "regionMapping_80k_80.txt",
    },
}

_VEP_REGION_NAMES: Dict[str, str] = {
    "AMYG": "Amygdala",
    "HC": "Hippocampus",
    "PHC": "Parahippocampal",
    "V1": "Primary Visual",
    "V2": "Secondary Visual",
    "M1": "Primary Motor",
    "S1": "Primary Sensory",
    "PFC": "Prefrontal",
    "OFC": "Orbitofrontal",
    "STC": "Superior Temporal",
    "ITC": "Inferior Temporal",
    "CC": "Cingulate",
    "INS": "Insula",
    "Thal": "Thalamus",
    "Put": "Putamen",
    "Caud": "Caudate",
}

_CORE_REGION_NAMES: Dict[str, str] = {
    "AMYG": "Amygdala",
    "HC": "Hippocampus",
    "PHC": "Parahippocampal Cortex",
    "T": "Temporal Cortex",
    "F": "Frontal Cortex",
    "P": "Parietal Cortex",
    "O": "Occipital Cortex",
    "V1": "Primary Visual Cortex",
    "V2": "Secondary Visual Cortex",
    "CC": "Cingulate Cortex",
    "PFC": "Prefrontal Cortex",
    "M1": "Primary Motor Cortex",
    "S1": "Primary Somatosensory Cortex",
    "Thal": "Thalamus",
    "Put": "Putamen",
    "Caud": "Caudate",
    "GPe": "Globus Pallidus Ext",
    "GPi": "Globus Pallidus Int",
    "STC": "Superior Temporal Cortex",
    "ITC": "Inferior Temporal Cortex",
    "OFC": "Orbital Frontal Cortex",
}


def resolve_region_mapping_filename(
    species: str, resolution: str, atlas_regions: Optional[int]
) -> Optional[str]:
    """Return relative region-mapping path for (species, resolution, atlas_regions), or None."""
    if species == "macaque":
        return "macaque_v3/regionMapping_147k_84.txt"
    fname = REGION_MAPPINGS.get(resolution, {}).get(atlas_regions)
    if fname:
        return f"regionMapping/{fname}"
    return None


def expand_region_code(code: str, species: str = "human", style: str = "vep") -> str:
    """Expand an abbreviated TVB/CoCoMac region code to a full anatomical name."""
    if species == "macaque":
        return code

    if code.startswith("r"):
        hemi, body = "Right", code[1:]
    elif code.startswith("l"):
        hemi, body = "Left", code[1:]
    else:
        hemi, body = "", code

    if style == "vep":
        region = _VEP_REGION_NAMES.get(body, body)
        return f"{hemi} {region}".strip()

    name = _CORE_REGION_NAMES.get(body)
    if not name:
        if "C" in body and "Cortex" not in body:
            body = body.replace("C", " Cortex")
        name = body
    return f"{hemi} {name}".strip()


def match_target_regions(
    full_labels: Sequence[str], target_region_str: str = "Temporal"
) -> List[int]:
    """Match clinical target region string against full anatomical labels (fix f7108db)."""
    target_lower = target_region_str.lower()
    indices = [
        i
        for i, label in enumerate(full_labels)
        if target_lower in label.lower()
        or "Hippocampus" in label
        or "Amygdala" in label
    ]
    if not indices:
        n = len(full_labels)
        indices = [i for i in (35, 36, 40) if i < n]
        if not indices:
            indices = list(range(min(3, n)))
    return indices


@dataclass
class SeizureMetrics:
    """Clinical biomarkers derived from simulation."""

    n_recruited: int
    recruitment_ratio: float
    mean_latency: float
    primary_ez_region: str


def analyze_propagation_values(
    onset_times: Sequence[float], labels: Sequence[str]
) -> SeizureMetrics:
    """Compute seizure propagation metrics from onset times (-1 if no seizure)."""
    total_regions = len(onset_times)
    if total_regions == 0:
        return SeizureMetrics(0, 0.0, 0.0, "None")

    recruited = [i for i, t in enumerate(onset_times) if t >= 0.0]
    n_recruited = len(recruited)
    if n_recruited == 0:
        return SeizureMetrics(0, 0.0, 0.0, "None")

    ez_idx = min(recruited, key=lambda i: onset_times[i])
    primary_ez = labels[ez_idx]
    t_start = onset_times[ez_idx]

    positive_latencies = [onset_times[i] - t_start for i in recruited if onset_times[i] > t_start]
    mean_latency = (
        sum(positive_latencies) / len(positive_latencies) if positive_latencies else 0.0
    )

    return SeizureMetrics(
        n_recruited=n_recruited,
        recruitment_ratio=n_recruited / total_regions,
        mean_latency=mean_latency,
        primary_ez_region=primary_ez,
    )
