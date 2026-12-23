"""
Native High-Performance Visualizer
==================================
GPU-accelerated 3D brain viewer using PyVista (VTK).
Includes time series chart showing LFP signals.
"""

import numpy as np
import pyvista as pv
import logging
from .config import viz_config, physics_config

logger = logging.getLogger(__name__)


class NativeVisualizer:
    """PyVista-based native desktop viewer with time series chart."""

    def __init__(self, anatomy, config=None):
        self.anatomy = anatomy
        self.config = config or viz_config
        self.pl = None

        # State
        self.brain_mesh = None
        self.region_cloud = None
        self.current_frame = 0
        self.playing = False
        self.slider_widget = None

    def _create_brain_mesh(self):
        """Create VTK mesh from anatomy data."""
        n_faces = self.anatomy.triangles.shape[0]
        padding = np.full((n_faces, 1), 3, dtype=int)
        faces = np.hstack((padding, self.anatomy.triangles)).flatten()
        return pv.PolyData(self.anatomy.vertices, faces)

    def show(self, time, lfp_data, onset_times, x0_values, x1_data=None):
        """
        Launch interactive 3D viewer with time series.

        Args:
            time:         (T,) time vector
            lfp_data:     (T, N) LFP signal (-x1 + x2) per region
            onset_times:  (N,) onset times per region
            x0_values:    (N,) excitability map
            x1_data:      (T, N) raw x1 data (optional, used for activity coloring)
        """
        logger.info("Launching native high-performance viewer...")

        # Decide what to PLOT on the chart (LFP preferred, fallback to x1)
        plot_data = lfp_data
        signal_label = "LFP (-x1 + x2)"
        if x1_data is not None and np.std(lfp_data) < 1e-6:
            plot_data = x1_data
            signal_label = "x1 Activity"

        # For NODE COLORING, always use x1_data if available.
        # x1 has a clear seizure threshold (~-1.0), while LFP does not.
        activity_data = x1_data if x1_data is not None else plot_data

        # ---- Classify regions: EZ / PZ / Healthy ----
        # EZ:      x0 >= x0_ez  (explicitly set as epileptogenic)
        # PZ:      x0 > x0_critical AND x0 < x0_ez  (elevated but sub-threshold)
        # Healthy: x0 <= x0_critical
        x0_ez_thresh = physics_config.x0_ez
        x0_crit = physics_config.x0_critical
        is_ez = x0_values >= x0_ez_thresh
        is_pz = (x0_values > x0_crit) & (x0_values < x0_ez_thresh)
        is_healthy = x0_values <= x0_crit

        ez_indices = np.where(is_ez)[0]
        pz_indices = np.where(is_pz)[0]
        # Also include recruited healthy regions in the PZ display
        recruited_indices = np.where((onset_times > 0) & is_healthy)[0]
        healthy_indices = np.where((onset_times <= 0) & is_healthy)[0]

        n_plot = min(3, len(ez_indices))
        ez_plot = ez_indices[:n_plot] if len(ez_indices) > 0 else [0]
        pz_plot_chart = list(pz_indices[:min(2, len(pz_indices))]) + list(recruited_indices[:min(1, len(recruited_indices))])
        healthy_plot = healthy_indices[:1] if len(healthy_indices) > 0 else []

        # Setup Plotter
        self.pl = pv.Plotter(
            title="VEP Native Viewer",
            window_size=[1400, 900],
            shape=(1, 2),
            border=True
        )

        # ========== LEFT: 3D Brain View ==========
        self.pl.subplot(0, 0)
        self.pl.set_background("#0a0a0a")

        self.brain_mesh = self._create_brain_mesh()
        self.pl.add_mesh(
            self.brain_mesh,
            color=self.config.mesh_color,
            opacity=self.config.mesh_opacity,
            smooth_shading=True,
            specular=0.5,
            name="brain"
        )

        # Region centroids
        centroids = np.zeros((self.anatomy.n_regions, 3))
        for r in range(self.anatomy.n_regions):
            if self.anatomy.region_mapping is not None:
                mask = self.anatomy.region_mapping == r
                if np.sum(mask) > 0:
                    centroids[r] = np.mean(self.anatomy.vertices[mask], axis=0)
                    continue
            if self.anatomy.centers is not None and r < len(self.anatomy.centers):
                centroids[r] = self.anatomy.centers[r]

        self.region_cloud = pv.PolyData(centroids)
        sphere = pv.Sphere(theta_resolution=16, phi_resolution=16)

        # Base colors: Red=EZ, Orange=PZ, Blue=Healthy
        base_colors = np.zeros((self.anatomy.n_regions, 3))
        for i in range(self.anatomy.n_regions):
            if is_ez[i]:
                base_colors[i] = [1.0, 0.2, 0.2]    # red
            elif is_pz[i]:
                base_colors[i] = [1.0, 0.7, 0.0]    # orange
            else:
                base_colors[i] = [0.2, 0.5, 1.0]    # blue

        self.region_cloud["colors"] = base_colors
        self.region_cloud["radius"] = np.ones(self.anatomy.n_regions) * self.config.node_size_min
        self.region_cloud.set_active_scalars("colors")

        glyphs = self.region_cloud.glyph(scale="radius", geom=sphere, orient=False)
        self.pl.add_mesh(glyphs, scalars="colors", rgb=True, show_scalar_bar=False, name="nodes")

        n_ez = int(np.sum(is_ez))
        n_pz = int(np.sum(is_pz))
        n_h = int(np.sum(is_healthy))
        self.pl.add_text(
            f"Red=EZ({n_ez}) | Orange=PZ({n_pz}) | Blue=Healthy({n_h})",
            position='upper_left', font_size=11, color='white', name='legend'
        )

        # ========== RIGHT: Time Series Chart ==========
        self.pl.subplot(0, 1)
        self.pl.set_background("#0a0a0a")

        chart = pv.Chart2D()
        chart.background_color = (0.05, 0.05, 0.05, 1.0)
        chart.x_axis.label = "Time (ms)"
        chart.y_axis.label = signal_label
        chart.x_axis.range = [time[0], time[-1]]

        # Auto-scale y axis from data
        y_min = float(np.nanmin(plot_data)) if np.any(np.isfinite(plot_data)) else -3.0
        y_max = float(np.nanmax(plot_data)) if np.any(np.isfinite(plot_data)) else 3.0
        y_pad = max(0.5, (y_max - y_min) * 0.1)
        chart.y_axis.range = [y_min - y_pad, y_max + y_pad]

        step = max(1, len(time) // 500)
        t_plot = time[::step]

        for idx in ez_plot:
            y = plot_data[::step, idx]
            chart.line(t_plot, y, color='red', width=2.0, label=f"EZ: {self.anatomy.labels[idx]}")
        for idx in pz_plot_chart:
            y = plot_data[::step, idx]
            chart.line(t_plot, y, color='orange', width=2.0, label=f"PZ: {self.anatomy.labels[idx]}")
        for idx in healthy_plot:
            y = plot_data[::step, idx]
            chart.line(t_plot, y, color='dodgerblue', width=2.0, label=f"Healthy: {self.anatomy.labels[idx]}")

        self.time_line = chart.line([0, 0], [y_min - y_pad, y_max + y_pad], color='white', width=1.5)
        self.pl.add_chart(chart)

        # ========== Controls ==========
        self.pl.subplot(0, 0)

        # Seizure threshold for x1: above -1.0 means active seizure discharge
        seizure_threshold = -1.0

        def update_time(value):
            idx = int(value)
            self.current_frame = idx

            # Use x1 data for coloring (clear seizure threshold at ~-1.0)
            x1_vals = activity_data[idx]
            new_colors = base_colors.copy()

            for i in range(self.anatomy.n_regions):
                seizing = x1_vals[i] > seizure_threshold
                if seizing:
                    if is_ez[i]:
                        # EZ actively seizing → bright red / white-hot
                        intensity = np.clip((x1_vals[i] - seizure_threshold) / 2.0, 0, 1)
                        new_colors[i] = [1.0, 0.2 + 0.6 * intensity, 0.2 + 0.4 * intensity]
                    elif is_pz[i]:
                        # PZ recruited → bright orange / yellow
                        intensity = np.clip((x1_vals[i] - seizure_threshold) / 2.0, 0, 1)
                        new_colors[i] = [1.0, 0.7 + 0.3 * intensity, 0.0 + 0.5 * intensity]
                    else:
                        # Healthy recruited → turns orange (propagation)
                        intensity = np.clip((x1_vals[i] - seizure_threshold) / 2.0, 0, 1)
                        new_colors[i] = [1.0, 0.5 + 0.3 * intensity, 0.0 + 0.3 * intensity]

            # Node size based on x1 activity
            norm = np.clip((x1_vals + 2.0) / 4.0, 0, 1)
            sizes = self.config.node_size_min + norm * (self.config.node_size_max - self.config.node_size_min)

            self.region_cloud["radius"] = sizes
            self.region_cloud["colors"] = new_colors
            self.region_cloud.set_active_scalars("colors")

            new_glyphs = self.region_cloud.glyph(scale="radius", geom=sphere, orient=False)
            self.pl.add_mesh(new_glyphs, scalars="colors", rgb=True, show_scalar_bar=False, name="nodes")
            self.pl.add_text(f"Time: {time[idx]:.1f} ms", position='upper_right', name='time_label', font_size=14, color='white')

            current_t = time[idx]
            self.time_line.update([current_t, current_t], [y_min - y_pad, y_max + y_pad])

        self.slider_widget = self.pl.add_slider_widget(
            update_time, [0, len(time)-1], value=0, title="Time Step",
            pointa=(0.1, 0.08), pointb=(0.9, 0.08), style='modern'
        )

        def toggle_play(state):
            self.playing = state

        self.pl.add_checkbox_button_widget(
            toggle_play, position=(10, 100), size=35, border_size=2,
            color_on='lime', color_off='gray', background_color='white'
        )
        self.pl.add_text("Play", position=(55, 112), font_size=11, color='white')

        def animation_callback(obj, event):
            if self.playing:
                next_idx = (self.current_frame + 4) % len(time)
                rep = self.slider_widget.GetRepresentation()
                rep.SetValue(next_idx)
                update_time(next_idx)

        iren = self.pl.iren.interactor
        iren.AddObserver('TimerEvent', animation_callback)
        iren.CreateRepeatingTimer(50)

        self.pl.add_text(
            "Controls: Green box=Play/Pause | Rotate: LMB | Zoom: RMB | Pan: Shift+LMB | Quit: q",
            position=(10, 10), font_size=9, color='gray'
        )

        logger.info("Viewer ready. Opening window...")
        self.pl.show()
