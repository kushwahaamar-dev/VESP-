#!/usr/bin/env python3
"""
Patient Data Pipeline
=====================
Loads real patient SEEG data from HUP iEEG dataset (OpenNeuro ds004100),
maps electrodes to brain atlas regions, runs VEP simulation with
patient-specific EZ configuration, and compares simulated vs real seizure.

Usage:
    # Run with default patient (HUP116)
    python patient_pipeline.py

    # Specify patient
    python patient_pipeline.py --patient HUP185

    # List available patients
    python patient_pipeline.py --list
"""

import argparse
import logging
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from vep.config import physics_config
from vep.anatomy import BrainAnatomy
from vep.simulator import Simulator

DATASET_DIR = os.path.join(os.path.dirname(__file__), 'datasets', 'ds004100')


def setup_logging():
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s | %(levelname)-8s | %(message)s',
        datefmt='%H:%M:%S'
    )


def list_patients():
    """List available patients in the dataset."""
    import csv
    tsv_path = os.path.join(DATASET_DIR, 'participants.tsv')
    if not os.path.exists(tsv_path):
        print("No dataset found. Download first with openneuro-py.")
        return

    with open(tsv_path) as f:
        reader = csv.DictReader(f, delimiter='\t')
        rows = list(reader)

    # Check which ones are actually downloaded
    print(f"\n{'ID':<14} {'Implant':<7} {'Target':<10} {'Engel':<7} {'Outcome':<9} {'Downloaded'}")
    print("-" * 65)
    for r in rows:
        pid = r['participant_id'].replace('sub-', '')
        subdir = os.path.join(DATASET_DIR, r['participant_id'].strip())
        downloaded = "YES" if os.path.isdir(subdir) else "no"
        print(f"{pid:<14} {r['implant']:<7} {r['target']:<10} {r['engel']:<7} {r['outcome']:<9} {downloaded}")
    print()


def load_patient_seeg(patient_id):
    """
    Load patient SEEG data from BIDS dataset.

    Returns:
        data: dict with keys:
            - seeg_data: (T, N_channels) raw SEEG array
            - fs: sampling frequency
            - channel_names: list of channel names
            - channel_positions: (N_channels, 3) MNI positions (mm)
            - soz_channels: list of seizure onset zone channel names
            - resect_channels: list of resected channel names
            - seizure_onset: onset time in seconds
            - seizure_offset: offset time in seconds
    """
    sub = f"sub-{patient_id}"
    ieeg_dir = os.path.join(DATASET_DIR, sub, 'ses-presurgery', 'ieeg')

    if not os.path.isdir(ieeg_dir):
        raise FileNotFoundError(f"Patient {patient_id} not downloaded. Run download first.")

    logger = logging.getLogger("VEP")

    # 1. Load electrode positions
    elec_file = os.path.join(ieeg_dir, f'{sub}_ses-presurgery_acq-seeg_space-fsaverage_electrodes.tsv')
    coord_file = os.path.join(ieeg_dir, f'{sub}_ses-presurgery_acq-seeg_space-fsaverage_coordsystem.json')

    # The BIDS coordsystem file declares units of "m" but the values are in mm
    # (fsaverage surface RAS), so its declared unit is deliberately ignored.
    # TODO(phase2): validate this against a known anatomical landmark instead of
    # asserting it in a comment.
    del coord_file
    scale = 1.0

    import csv
    electrode_positions = {}
    n_listed = 0
    with open(elec_file, encoding='utf-8-sig') as f:
        reader = csv.DictReader(f, delimiter='\t')
        for row in reader:
            n_listed += 1
            name = row['name']
            x, y, z = row['x'], row['y'], row['z']
            if x != 'n/a' and y != 'n/a' and z != 'n/a':
                electrode_positions[name] = np.array([
                    float(x) * scale, float(y) * scale, float(z) * scale
                ])

    n_missing = n_listed - len(electrode_positions)
    logger.info(
        f"Electrode coordinates: {len(electrode_positions)}/{n_listed} available"
        + (f", {n_missing} missing" if n_missing else "")
    )
    if n_listed and n_missing / n_listed > 0.25:
        logger.warning(
            f"{n_missing}/{n_listed} ({100 * n_missing / n_listed:.0f}%) of {patient_id}'s "
            "electrodes have no coordinates; spatial mapping for this subject is unreliable"
        )

    # 2. Load channel info from first ictal run
    import glob
    channel_files = sorted(glob.glob(os.path.join(ieeg_dir, '*task-ictal*run-01*channels.tsv')))
    if not channel_files:
        raise FileNotFoundError(f"No ictal channel files found for {patient_id}")

    soz_channels = []
    resect_channels = []
    good_channels = []

    with open(channel_files[0]) as f:
        reader = csv.DictReader(f, delimiter='\t')
        for row in reader:
            name = row['name']
            status = row.get('status', 'good')
            desc = row.get('status_description', 'n/a')

            if status == 'good':
                good_channels.append(name)
                if 'soz' in desc:
                    soz_channels.append(name)
                if 'resect' in desc:
                    resect_channels.append(name)

    logger.info(f"Channels: {len(good_channels)} good, {len(soz_channels)} SOZ, {len(resect_channels)} resected")

    # 3. Load seizure events
    event_files = sorted(glob.glob(os.path.join(ieeg_dir, '*task-ictal*run-01*events.tsv')))
    seizure_onset = 0.0
    seizure_offset = 0.0

    if event_files:
        with open(event_files[0], encoding='utf-8-sig') as f:
            reader = csv.DictReader(f, delimiter='\t')
            for row in reader:
                if 'onset' in row.get('trial_type', '').lower():
                    seizure_onset = float(row['onset'])
                elif 'offset' in row.get('trial_type', '').lower():
                    seizure_offset = float(row['onset'])

    logger.info(f"Seizure: onset={seizure_onset:.1f}s, offset={seizure_offset:.1f}s "
                f"(duration={seizure_offset - seizure_onset:.1f}s)")

    # 4. Load EDF data with MNE
    edf_files = sorted(glob.glob(os.path.join(ieeg_dir, '*task-ictal*run-01*ieeg.edf')))
    if not edf_files:
        raise FileNotFoundError(f"No ictal EDF files found for {patient_id}")

    import mne
    raw = mne.io.read_raw_edf(edf_files[0], preload=True, verbose=False)
    fs = raw.info['sfreq']

    # Pick only good SEEG channels that have positions
    pick_channels = [ch for ch in good_channels if ch in electrode_positions]
    if not pick_channels:
        # Fall back to any good channel
        pick_channels = good_channels

    raw.pick(pick_channels)
    seeg_data = raw.get_data().T  # (T, N_channels)

    # Build position array for picked channels
    positions = []
    for ch in pick_channels:
        if ch in electrode_positions:
            positions.append(electrode_positions[ch])
        else:
            positions.append(np.array([0.0, 0.0, 0.0]))
    positions = np.array(positions)

    logger.info(f"Loaded SEEG: {seeg_data.shape[0]} samples x {seeg_data.shape[1]} channels @ {fs} Hz")

    return {
        'seeg_data': seeg_data,
        'fs': fs,
        'channel_names': pick_channels,
        'channel_positions': positions,
        'soz_channels': soz_channels,
        'resect_channels': resect_channels,
        'seizure_onset': seizure_onset,
        'seizure_offset': seizure_offset,
    }


def map_electrodes_to_regions(channel_names, channel_positions, anatomy):
    """
    Map each SEEG electrode to its nearest brain atlas region.

    The TVB atlas centres.txt uses a rotated coordinate system relative to
    fsaverage/MNI: TVB(x,y,z) where y separates hemispheres. We apply
    the transform: mapped_x = -TVB_y, mapped_y = TVB_x, mapped_z = TVB_z
    to align with fsaverage surface RAS before computing distances.

    Returns:
        channel_to_region: dict mapping channel_name -> region_index
        region_to_channels: dict mapping region_index -> [channel_names]
    """
    channel_to_region = {}
    region_to_channels = {}

    # Transform TVB atlas centers to fsaverage-aligned space
    atlas_coords = np.column_stack([
        -anatomy.centers[:, 1],  # new_x = -TVB_y
        anatomy.centers[:, 0],   # new_y = TVB_x
        anatomy.centers[:, 2],   # new_z = TVB_z
    ])

    for i, (name, pos) in enumerate(zip(channel_names, channel_positions)):
        if np.all(pos == 0):
            continue

        dists = np.sqrt(np.sum((atlas_coords - pos) ** 2, axis=1))
        nearest = int(np.argmin(dists))
        channel_to_region[name] = nearest

        if nearest not in region_to_channels:
            region_to_channels[nearest] = []
        region_to_channels[nearest].append(name)

    return channel_to_region, region_to_channels


def identify_ez_from_soz(soz_channels, channel_to_region, anatomy):
    """
    Identify epileptogenic zone regions from clinically-determined SOZ channels.

    Returns:
        ez_indices: list of unique region indices that contain SOZ channels
        ez_labels: corresponding region labels
    """
    ez_set = set()
    for ch in soz_channels:
        if ch in channel_to_region:
            ez_set.add(channel_to_region[ch])

    ez_indices = sorted(ez_set)
    ez_labels = [anatomy.labels[i] for i in ez_indices]
    return ez_indices, ez_labels


def generate_patient_report(patient_id, patient_data, anatomy, sim_results,
                            channel_to_region, region_to_channels,
                            ez_indices, output_path):
    """Generate comparison report: real SEEG vs VEP simulation."""
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    logger = logging.getLogger("VEP")
    time_sim, lfp_data, x1_data, onset_times = sim_results
    x0_values = np.ones(anatomy.n_regions) * physics_config.x0_healthy
    for i in ez_indices:
        x0_values[i] = physics_config.x0_ez

    is_ez = x0_values > physics_config.x0_healthy
    is_pz = (onset_times > 0) & (~is_ez)

    # Extract real seizure snippet
    real_data = patient_data['seeg_data']
    fs = patient_data['fs']
    sz_onset = patient_data['seizure_onset']
    sz_offset = patient_data['seizure_offset']

    # Window: 5s before onset to 5s after offset (or end of recording)
    pre = 5.0
    post = 5.0
    start_sample = max(0, int((sz_onset - pre) * fs))
    end_sample = min(real_data.shape[0], int((sz_offset + post) * fs))
    real_snippet = real_data[start_sample:end_sample]
    real_time = np.arange(real_snippet.shape[0]) / fs - pre  # seconds, 0 = onset

    # Build figure: 4 rows
    fig = make_subplots(
        rows=4, cols=1,
        row_heights=[0.35, 0.25, 0.20, 0.20],
        specs=[[{'type': 'scene'}], [{'type': 'xy'}], [{'type': 'xy'}], [{'type': 'xy'}]],
        vertical_spacing=0.06,
        subplot_titles=[
            f"Patient {patient_id} — 3D Brain with SEEG Electrodes",
            "Real SEEG (Ictal Recording)",
            "Simulated LFP (VEP Model)",
            "Electrode-to-Region Mapping & SOZ"
        ]
    )

    # ===== Row 1: 3D Brain =====
    from vep.config import viz_config

    # Brain mesh
    fig.add_trace(go.Mesh3d(
        x=anatomy.vertices[:, 0], y=anatomy.vertices[:, 1], z=anatomy.vertices[:, 2],
        i=anatomy.triangles[:, 0], j=anatomy.triangles[:, 1], k=anatomy.triangles[:, 2],
        color=viz_config.mesh_color, opacity=viz_config.mesh_opacity,
        name="Brain", hoverinfo='skip',
        lighting=dict(ambient=0.8, diffuse=0.5),
    ), row=1, col=1)

    # Region nodes
    from vep.visualizer import BrainVisualizer
    bv = BrainVisualizer(anatomy)
    centroids = bv.region_centers
    n = anatomy.n_regions

    node_colors = [viz_config.healthy_color] * n
    for i in range(n):
        if is_ez[i]:
            node_colors[i] = viz_config.ez_color
        elif is_pz[i]:
            node_colors[i] = viz_config.pz_color

    fig.add_trace(go.Scatter3d(
        x=centroids[:, 0], y=centroids[:, 1], z=centroids[:, 2],
        mode='markers',
        marker=dict(size=6, color=node_colors, opacity=0.8, line=dict(width=0.5, color='white')),
        text=[f"{anatomy.labels[i]} ({'EZ' if is_ez[i] else 'PZ' if is_pz[i] else 'H'})"
              for i in range(n)],
        hoverinfo='text', name="Regions"
    ), row=1, col=1)

    # SEEG electrodes
    pos = patient_data['channel_positions']
    valid = ~np.all(pos == 0, axis=1)
    soz_set = set(patient_data['soz_channels'])
    elec_colors = ['red' if patient_data['channel_names'][i] in soz_set else 'lime'
                   for i in range(len(patient_data['channel_names']))]

    fig.add_trace(go.Scatter3d(
        x=pos[valid, 0], y=pos[valid, 1], z=pos[valid, 2],
        mode='markers',
        marker=dict(size=4, color=[c for c, v in zip(elec_colors, valid) if v],
                    symbol='diamond', opacity=1.0),
        text=[patient_data['channel_names'][i] for i in range(len(valid)) if valid[i]],
        hoverinfo='text', name="SEEG Electrodes"
    ), row=1, col=1)

    # ===== Row 2: Real SEEG =====
    soz_in_data = [ch for ch in patient_data['soz_channels']
                   if ch in patient_data['channel_names']]
    non_soz = [ch for ch in patient_data['channel_names'][:3]
               if ch not in soz_set and ch in patient_data['channel_names']]
    plot_channels = soz_in_data[:4] + non_soz[:2]

    real_colors = ['#ff3333', '#ff6666', '#ff9999', '#ffaaaa', '#4488ff', '#88ccff']
    for i, ch in enumerate(plot_channels):
        ch_idx = patient_data['channel_names'].index(ch)
        signal = real_snippet[:, ch_idx]
        # Downsample for plotting
        step = max(1, len(signal) // 2000)
        label = f"{ch} ({'SOZ' if ch in soz_set else 'non-SOZ'})"
        fig.add_trace(go.Scatter(
            x=real_time[::step], y=signal[::step],
            mode='lines', name=label,
            line=dict(width=1.5, color=real_colors[i % len(real_colors)]),
        ), row=2, col=1)

    # ===== Row 3: Simulated LFP =====
    sim_plot = list(ez_indices[:3])
    pz_idx = np.where(is_pz)[0]
    if len(pz_idx) > 0:
        sorted_pz = pz_idx[np.argsort(onset_times[pz_idx])]
        sim_plot.extend(sorted_pz[:2].tolist())
    sim_plot = sim_plot[:5]

    sim_colors = ['#ff3333', '#ff6666', '#ffaa00', '#44aaff', '#88ccff']
    for i, idx in enumerate(sim_plot):
        status = "EZ" if is_ez[idx] else "PZ"
        fig.add_trace(go.Scatter(
            x=time_sim, y=lfp_data[:, idx],
            mode='lines', name=f"{anatomy.labels[idx]} ({status})",
            line=dict(width=1.5, color=sim_colors[i % len(sim_colors)]),
        ), row=3, col=1)

    # ===== Row 4: Bar chart — SOZ region mapping =====
    mapped_regions = {}
    for ch in patient_data['soz_channels']:
        if ch in channel_to_region:
            r = channel_to_region[ch]
            label = anatomy.labels[r]
            if label not in mapped_regions:
                mapped_regions[label] = {'soz': 0, 'resect': 0, 'onset': onset_times[r]}
            mapped_regions[label]['soz'] += 1
            if ch in patient_data['resect_channels']:
                mapped_regions[label]['resect'] += 1

    if mapped_regions:
        region_names = list(mapped_regions.keys())
        soz_counts = [mapped_regions[r]['soz'] for r in region_names]
        resect_counts = [mapped_regions[r]['resect'] for r in region_names]

        fig.add_trace(go.Bar(
            x=region_names, y=soz_counts, name='SOZ channels',
            marker_color='#ff3333', opacity=0.8
        ), row=4, col=1)
        fig.add_trace(go.Bar(
            x=region_names, y=resect_counts, name='Resected channels',
            marker_color='#ffaa00', opacity=0.8
        ), row=4, col=1)

    # ===== Layout =====
    fig.update_layout(
        height=1400,
        paper_bgcolor='#0a0a0a',
        plot_bgcolor='#0a0a0a',
        font=dict(color='white', size=11),
        margin=dict(l=60, r=20, t=60, b=20),
        scene=dict(
            aspectmode='data',
            camera=dict(eye=dict(x=1.8, y=0.5, z=0.5)),
            xaxis=dict(visible=False, showbackground=False),
            yaxis=dict(visible=False, showbackground=False),
            zaxis=dict(visible=False, showbackground=False),
            bgcolor='#0a0a0a'
        ),
        legend=dict(
            orientation='h', yanchor='top', y=-0.02, xanchor='center', x=0.5,
            bgcolor='rgba(10,10,10,0.8)', font=dict(size=10)
        ),
        barmode='group',
    )

    # Axis labels
    fig.update_xaxes(title_text="Time from seizure onset (s)", row=2, col=1, color='white', gridcolor='#222')
    fig.update_yaxes(title_text="SEEG (uV)", row=2, col=1, color='white', gridcolor='#222')
    fig.update_xaxes(title_text="Time (ms)", row=3, col=1, color='white', gridcolor='#222')
    fig.update_yaxes(title_text="LFP (-x1+x2)", row=3, col=1, color='white', gridcolor='#222')
    fig.update_xaxes(title_text="Brain Region", row=4, col=1, color='white', gridcolor='#222')
    fig.update_yaxes(title_text="# Channels", row=4, col=1, color='white', gridcolor='#222')

    # Save
    config = {'scrollZoom': True, 'displayModeBar': True, 'responsive': True}
    html = fig.to_html(config=config, include_plotlyjs='cdn', full_html=True)
    css = "<style>body { background: #0a0a0a; margin: 0; }</style>"
    html = html.replace('</head>', f'{css}</head>')

    with open(output_path, 'w') as f:
        f.write(html)

    logger.info(f"Patient report saved: {output_path}")
    return output_path


def parse_args():
    parser = argparse.ArgumentParser(
        description="Patient-Specific VEP Pipeline (HUP iEEG Dataset)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument('--patient', type=str, default='HUP116',
                        help='Patient ID (e.g. HUP116, HUP185)')
    parser.add_argument('--atlas', type=int, default=76,
                        help='Brain atlas regions')
    parser.add_argument('--duration', type=float, default=4000.0,
                        help='Simulation duration (ms)')
    parser.add_argument('--output', type=str, default=None,
                        help='Output HTML report path')
    parser.add_argument('--list', action='store_true',
                        help='List available patients')
    return parser.parse_args()


def main():
    setup_logging()
    args = parse_args()
    logger = logging.getLogger("VEP")

    if args.list:
        list_patients()
        return 0

    patient_id = args.patient
    output = args.output or f"patient_{patient_id}_report.html"

    logger.info("=" * 60)
    logger.info("  Patient-Specific VEP Pipeline")
    logger.info(f"  Patient: {patient_id} | Atlas: {args.atlas} regions")
    logger.info("=" * 60)

    # 1. Load patient SEEG data
    logger.info("[1/5] Loading patient SEEG data...")
    patient_data = load_patient_seeg(patient_id)

    # 2. Load brain anatomy
    logger.info("[2/5] Loading brain anatomy...")
    anatomy = BrainAnatomy()
    anatomy.load_connectivity(n_regions=args.atlas)
    anatomy.load_cortex(resolution='16k')

    # 3. Map electrodes to regions & identify EZ
    logger.info("[3/5] Mapping electrodes to brain regions...")
    channel_to_region, region_to_channels = map_electrodes_to_regions(
        patient_data['channel_names'], patient_data['channel_positions'], anatomy
    )

    ez_indices, ez_labels = identify_ez_from_soz(
        patient_data['soz_channels'], channel_to_region, anatomy
    )
    logger.info(f"  SOZ channels: {patient_data['soz_channels']}")
    logger.info(f"  Mapped to EZ regions: {ez_labels} (indices: {ez_indices})")

    # Also map resection channels
    resect_indices, resect_labels = identify_ez_from_soz(
        patient_data['resect_channels'], channel_to_region, anatomy
    )
    logger.info(f"  Resected regions: {resect_labels}")

    # Sampled regions summary
    sampled = set(channel_to_region.values())
    logger.info(f"  {len(sampled)}/{anatomy.n_regions} regions sampled by electrodes")

    # 4. Run VEP simulation with patient-specific EZ
    logger.info("[4/5] Running VEP simulation with patient EZ...")

    # Use tuned parameters for patient-specific runs:
    # - x0_healthy=-2.32 prevents universal propagation
    # - G=8.0 gives realistic partial recruitment (~5-15 regions)
    from vep.config import PhysicsConfig
    patient_phys = PhysicsConfig(coupling=4.0, x0_healthy=-2.45, x0_ez=-1.6)

    # Identify propagation zone: neighbors of EZ in connectivity
    pz_indices = []
    for ei in ez_indices:
        neighbors = np.argsort(anatomy.weights[ei])[::-1][:5]
        for n in neighbors:
            if n not in ez_indices and n not in pz_indices and anatomy.weights[ei, n] > 0.01:
                pz_indices.append(int(n))
    pz_indices = pz_indices[:8]
    if pz_indices:
        pz_labels = [anatomy.labels[i] for i in pz_indices]
        logger.info(f"  PZ regions (strongest EZ neighbors): {pz_labels}")

    simulator = Simulator(anatomy, phys_cfg=patient_phys)
    time_sim, lfp_data, x1_data, onset_times = simulator.run(
        ez_indices, pz_indices=pz_indices if pz_indices else None,
        duration=args.duration
    )

    n_recruited = int(np.sum(onset_times > 0))
    logger.info(f"  Simulated: {n_recruited}/{anatomy.n_regions} regions recruited")

    # 5. Generate comparison report
    logger.info("[5/5] Generating patient report...")
    sim_results = (time_sim, lfp_data, x1_data, onset_times)
    generate_patient_report(
        patient_id, patient_data, anatomy, sim_results,
        channel_to_region, region_to_channels,
        ez_indices, output
    )

    logger.info("=" * 60)
    logger.info(f"  Complete! Report: {output}")
    logger.info("=" * 60)
    return 0


if __name__ == "__main__":
    sys.exit(main())
