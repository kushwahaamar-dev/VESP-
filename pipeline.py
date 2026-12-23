#!/usr/bin/env python3
"""
VEP Production Pipeline
=======================
Virtual Epileptic Patient simulation, inference, and visualization.

Usage:
    # Forward simulation
    python pipeline.py --duration 4000 --atlas 76 --output report.html

    # With stimulation
    python pipeline.py --stimulate --stim-region lHC --stim-start 500

    # Virtual resection
    python pipeline.py --resect lHC,rHC --output post_surgery.html

    # VEP atlas (162 regions)
    python pipeline.py --atlas 162 --duration 4000

    # Macaque brain
    python pipeline.py --atlas 84 --duration 4000
"""

import argparse
import logging
import numpy as np
import sys

from vep.config import sim_config, physics_config
from vep.anatomy import BrainAnatomy
from vep.simulator import Simulator
from vep.visualizer import BrainVisualizer


def setup_logging():
    """Configure logging."""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s | %(levelname)-8s | %(message)s',
        datefmt='%H:%M:%S'
    )


def parse_args():
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description="Virtual Epileptic Patient Pipeline",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )

    # Core simulation
    parser.add_argument('--duration', type=float, default=sim_config.duration,
                        help='Simulation duration (ms)')
    parser.add_argument('--output', type=str, default='vep_report.html',
                        help='Output HTML report path')
    parser.add_argument('--atlas', type=int, default=76,
                        choices=[66, 68, 76, 80, 96, 162, 192, 998, 84],
                        help='Brain atlas (162=VEP atlas, 84=macaque)')
    parser.add_argument('--cortex', type=str, default='16k',
                        choices=['16k', '80k', '120k'],
                        help='Cortical mesh resolution')
    parser.add_argument('--native', action='store_true',
                        help='Use native PyVista viewer instead of HTML')

    # Checkpoint
    parser.add_argument('--checkpoint', type=str, default=None,
                        help='Load from checkpoint')
    parser.add_argument('--save-checkpoint', type=str, default='checkpoint.npz',
                        help='Save simulation checkpoint')

    # EZ/PZ configuration
    parser.add_argument('--ez-regions', type=str, default=None,
                        help='Comma-separated EZ region labels (e.g. lHC,rHC,lAMYG)')
    parser.add_argument('--pz-regions', type=str, default=None,
                        help='Comma-separated PZ region labels')
    parser.add_argument('--x0-ez', type=float, default=physics_config.x0_ez,
                        help='Excitability for EZ regions')
    parser.add_argument('--x0-pz', type=float, default=physics_config.x0_pz,
                        help='Excitability for PZ regions')

    # Stimulation
    parser.add_argument('--stimulate', action='store_true',
                        help='Enable electrical stimulation')
    parser.add_argument('--stim-region', type=str, default=None,
                        help='Stimulation target region label')
    parser.add_argument('--stim-start', type=float, default=500.0,
                        help='Stimulation start time (ms)')
    parser.add_argument('--stim-duration', type=float, default=2000.0,
                        help='Stimulation duration (ms)')

    # Virtual surgery
    parser.add_argument('--resect', type=str, default=None,
                        help='Comma-separated regions to resect')
    parser.add_argument('--lesion-region', type=str, default=None,
                        help='Region for lesion modeling')
    parser.add_argument('--lesion-scale', type=float, default=10.0,
                        help='Lesion connectivity scale factor (G_hyp)')

    # Integrator
    parser.add_argument('--integrator', type=str, default='heun',
                        choices=['euler', 'heun', 'fractional'],
                        help='Integration method (fractional uses Grunwald-Letnikov)')
    parser.add_argument('--alpha-slow', type=float, default=0.9,
                        help='Fractional order for slow permittivity variable z')
    parser.add_argument('--alpha-fast', type=float, default=1.0,
                        help='Fractional order for fast population x1, y1')
    parser.add_argument('--alpha-spike', type=float, default=0.95,
                        help='Fractional order for spike-wave population x2, y2')

    # Filter
    parser.add_argument('--no-filter', action='store_true',
                        help='Disable bandpass filter on output')

    # Info
    parser.add_argument('--list-atlases', action='store_true',
                        help='List available atlas options and exit')

    return parser.parse_args()


def find_region_indices(anatomy, region_str):
    """Parse comma-separated region labels into indices."""
    if not region_str:
        return []

    labels = [s.strip() for s in region_str.split(',')]
    indices = []

    for label in labels:
        found = False
        for i, atlas_label in enumerate(anatomy.labels):
            if label.lower() == atlas_label.lower() or label.lower() in atlas_label.lower():
                indices.append(i)
                found = True
                break
        if not found:
            logging.getLogger("VEP").warning(f"Region '{label}' not found in atlas")

    return indices


def main():
    setup_logging()
    args = parse_args()
    logger = logging.getLogger("VEP")

    # ==================== LIST ATLASES ====================
    if args.list_atlases:
        anatomy = BrainAnatomy()
        available = anatomy.list_available_atlases()
        print("\nAvailable Brain Atlases:")
        print("-" * 50)
        for n in available:
            if n == 84:
                tag = "Macaque (CoCoMac/F99)"
            elif n == 162:
                tag = "VEP Atlas (clinical epileptology)"
            else:
                names = {66: "Desikan-Killiany", 68: "FreeSurfer", 76: "AAL",
                         80: "Extended-AAL", 96: "Fine-grained", 192: "High-res", 998: "Schaefer/HCP"}
                tag = names.get(n, "Human")
            print(f"  {n:4d} regions  {tag}")
        print("-" * 50)
        return 0

    # Apply integrator and fractional settings to config
    sim_config.integrator = args.integrator
    if args.integrator == 'fractional':
        physics_config.alpha_fast = args.alpha_fast
        physics_config.alpha_slow = args.alpha_slow
        physics_config.alpha_spike = args.alpha_spike

    logger.info("=" * 60)
    logger.info("  Virtual Epileptic Patient (VEP) Pipeline v2.0")
    logger.info(f"  Atlas: {args.atlas} regions | Cortex: {args.cortex}")
    if args.integrator == 'fractional':
        logger.info(f"  Fractional: alpha_slow={args.alpha_slow}, alpha_fast={args.alpha_fast}, alpha_spike={args.alpha_spike}")
    logger.info("=" * 60)

    # ==================== 1. LOAD ANATOMY ====================
    logger.info("[1/5] Loading brain anatomy...")
    anatomy = BrainAnatomy()
    anatomy.load_connectivity(n_regions=args.atlas)
    anatomy.load_cortex(resolution=args.cortex)

    # ==================== 2. VIRTUAL SURGERY (if requested) ====================
    if args.resect or args.lesion_region:
        logger.info("[2/5] Applying virtual surgery...")
        from vep.surgery import VirtualSurgery
        surgery = VirtualSurgery(anatomy)

        if args.resect:
            resect_indices = find_region_indices(anatomy, args.resect)
            if resect_indices:
                anatomy = surgery.virtual_resection(resect_indices)
            else:
                logger.warning("No valid resection regions found")

        if args.lesion_region:
            lesion_indices = find_region_indices(anatomy, args.lesion_region)
            if lesion_indices:
                anatomy = surgery.model_lesion(lesion_indices, args.lesion_scale, label="hamartoma")
    else:
        logger.info("[2/5] No surgery requested (skipped)")

    # ==================== 3. CONFIGURE EZ/PZ ====================
    logger.info("[3/5] Configuring epileptogenic zones...")

    if args.ez_regions:
        ez_indices = find_region_indices(anatomy, args.ez_regions)
    else:
        # Auto-detect limbic/temporal regions
        ez_indices = []
        if anatomy.species == "macaque":
            ez_indices = [10, 11, 12]
        else:
            target_keywords = ['AMYG', 'HC', 'PHC', 'Hippo', 'Amygdala']
            for i, label in enumerate(anatomy.labels):
                body = label[1:] if len(label) > 1 and label[0] in ['l', 'r'] else label
                if any(kw.lower() in body.lower() for kw in target_keywords):
                    ez_indices.append(i)
        ez_indices = ez_indices[:5]

    if not ez_indices:
        logger.warning("No matching EZ regions found, using indices 0-2")
        ez_indices = [0, 1, 2]

    pz_indices = find_region_indices(anatomy, args.pz_regions) if args.pz_regions else None

    ez_labels = [anatomy.labels[i] for i in ez_indices]
    logger.info(f"  EZ regions: {ez_labels}")
    if pz_indices:
        pz_labels = [anatomy.labels[i] for i in pz_indices]
        logger.info(f"  PZ regions: {pz_labels}")

    # ==================== 4. RUN SIMULATION ====================
    logger.info("[4/5] Running forward simulation...")

    simulator = Simulator(anatomy)

    # Override x0 values if specified
    if args.x0_ez != physics_config.x0_ez:
        simulator.model.config.x0_ez = args.x0_ez

    if args.checkpoint:
        logger.info(f"  Loading from checkpoint: {args.checkpoint}")
        time, lfp_data, x1_data, onset_times = simulator.load_checkpoint(args.checkpoint)
        simulator.model.set_epileptogenic_zones(ez_indices)
        x0_values = simulator.model.x0.copy()
    else:
        # Stimulation setup
        stim_indices = None
        stim_start = None
        stim_end = None
        if args.stimulate and args.stim_region:
            stim_indices = find_region_indices(anatomy, args.stim_region)
            stim_start = args.stim_start
            stim_end = args.stim_start + args.stim_duration
            if stim_indices:
                stim_labels = [anatomy.labels[i] for i in stim_indices]
                logger.info(f"  Stimulating: {stim_labels} at {stim_start}-{stim_end} ms")

        time, lfp_data, x1_data, onset_times = simulator.run(
            ez_indices, pz_indices, duration=args.duration,
            stim_indices=stim_indices, stim_start=stim_start, stim_end=stim_end,
            apply_filter=not args.no_filter
        )
        x0_values = simulator.model.x0.copy()

        if args.save_checkpoint:
            simulator.save_checkpoint(args.save_checkpoint, time, lfp_data, x1_data, onset_times)

    # Stats
    n_recruited = int(np.sum(onset_times > 0))
    logger.info(f"  Recruited: {n_recruited}/{anatomy.n_regions} regions")
    logger.info(f"  LFP range: [{lfp_data.min():.2f}, {lfp_data.max():.2f}]")

    # ==================== 5. GENERATE REPORT ====================
    logger.info("[5/5] Generating visualization...")

    if args.native:
        from vep.native import NativeVisualizer
        visualizer = NativeVisualizer(anatomy)
        visualizer.show(time, lfp_data, onset_times, x0_values, x1_data=x1_data)
    else:
        visualizer = BrainVisualizer(anatomy)
        visualizer.create_report(
            time, lfp_data, onset_times, x0_values, args.output,
            x1_data=x1_data
        )

    logger.info("=" * 60)
    logger.info(f"  Complete! Output: {args.output}")
    logger.info("=" * 60)

    return 0


if __name__ == "__main__":
    sys.exit(main())
