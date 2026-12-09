"""Hypothesis property-based tests for VESP- bug-fix history and core invariants.

Covers:
- Git bug-fix commits:
  * de1bf8a: fix(anatomy): region mapping lookup (no silent wrong-atlas fallback)
  * f7108db: fix(inference): region label matching heuristics & safe fallback bounds
  * 0351045 / 1831806: report HTML deterministic DOM ID & point-cloud trace structure
  * Overhaul fixes: analytics onset >= 0 & simultaneous-onset NaN guard; negative delay clamp
- Core mathematical & simulation invariants:
  * Epileptor 6D drift finiteness, coupling linearity, and x0 permittivity monotonicity
  * Connectivity CSR extraction equivalence, zero-coupling at synchronization, normalization
  * Fused Numba CSR loop vs dense step-by-step reference equivalence
  * Grünwald-Letnikov weight sign/decay, exact 1st-order derivative, and fractional bounds
  * Seizure-onset threshold monotonicity
"""

import os
import numpy as np
import pytest

hypothesis = pytest.importorskip("hypothesis")
from hypothesis import given, settings, strategies as st  # noqa: E402

from fractional_dynamics import (  # noqa: E402
    fractional_derivative,
    grunwald_letnikov_weights,
    simulate_fractional_seizure,
)
from vep.config import PhysicsConfig, SimulationConfig  # noqa: E402
from vep.epileptor import Epileptor as VepEpileptor, epileptor_dfun  # noqa: E402
from vep.simulator import Simulator, compute_coupling  # noqa: E402
from vep_core._domain import (  # noqa: E402
    REGION_MAPPINGS,
    analyze_propagation_values,
    expand_region_code,
    match_target_regions,
    resolve_region_mapping_filename,
)
from vep_core.inference.inversion import VEPInference  # noqa: E402
from vep_core.models.epileptor import dfun, extract_sparse_edges  # noqa: E402
from vep_core.simulation.forward import ForwardSimulator  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Bug-history: de1bf8a (anatomy region mapping lookup)
# ---------------------------------------------------------------------------
@given(
    resolution=st.text(min_size=0, max_size=8),
    atlas_regions=st.integers(min_value=-10, max_value=1000),
)
def test_de1bf8a_region_mapping_no_silent_wrong_fallback(resolution, atlas_regions):
    """Commit de1bf8a: unknown (resolution, atlas) must return None, never wrong 16k_76."""
    res = resolve_region_mapping_filename("human", resolution, atlas_regions)
    expected = REGION_MAPPINGS.get(resolution, {}).get(atlas_regions)
    if expected is None:
        assert res is None
    else:
        assert res == f"regionMapping/{expected}"


@given(
    resolution=st.text(min_size=0, max_size=8),
    atlas_regions=st.integers(min_value=1, max_value=500),
)
def test_de1bf8a_macaque_always_uses_macaque_mapping(resolution, atlas_regions):
    """Commit de1bf8a: macaque species always maps to macaque_v3 region mapping."""
    res = resolve_region_mapping_filename("macaque", resolution, atlas_regions)
    assert res == "macaque_v3/regionMapping_147k_84.txt"


@given(
    hemi=st.sampled_from(["l", "r", ""]),
    body=st.sampled_from(["AMYG", "HC", "PHC", "V1", "M1", "PFC", "STC", "T", "XYZ"]),
    style=st.sampled_from(["vep", "core"]),
)
def test_expand_region_code_hemisphere_prefix(hemi, body, style):
    """Region code expansion preserves hemisphere prefix and produces non-empty strings."""
    code = f"{hemi}{body}"
    expanded = expand_region_code(code, species="human", style=style)
    assert len(expanded) > 0
    if hemi == "r":
        assert expanded.startswith("Right ")
    elif hemi == "l":
        assert expanded.startswith("Left ")


# ---------------------------------------------------------------------------
# 2. Bug-history: f7108db (inference label matching & EV -> x0 mapping)
# ---------------------------------------------------------------------------
@given(
    labels=st.lists(
        st.sampled_from(
            [
                "Right Temporal Cortex",
                "Left Hippocampus",
                "Right Amygdala",
                "Left Frontal Cortex",
                "Right Occipital Cortex",
                "Left Parietal Cortex",
                "Thalamus",
            ]
        ),
        min_size=1,
        max_size=60,
    ),
    target=st.sampled_from(["Temporal", "temporal", "Frontal", "NonExistentRegion"]),
)
def test_f7108db_match_target_regions_bounds_and_heuristics(labels, target):
    """Commit f7108db: matching works case-insensitively on full_labels and stays in bounds."""
    indices = match_target_regions(labels, target)
    assert len(indices) >= 1
    assert all(0 <= i < len(labels) for i in indices)

    # Every label matching target or Hippocampus/Amygdala must be included
    expected_direct = [
        i
        for i, lbl in enumerate(labels)
        if target.lower() in lbl.lower() or "Hippocampus" in lbl or "Amygdala" in lbl
    ]
    if expected_direct:
        assert indices == expected_direct


@given(
    ev1=st.floats(min_value=-5.0, max_value=5.0, allow_nan=False, allow_infinity=False),
    ev2=st.floats(min_value=-5.0, max_value=5.0, allow_nan=False, allow_infinity=False),
)
def test_f7108db_map_ev_to_x0_bounds_and_monotonicity(ev1, ev2):
    """VEPInference.map_ev_to_x0 is clamped to [-2.4, -1.2] and monotonic."""
    inf = VEPInference(2, ["rHC", "lHC"], ["Right Hippocampus", "Left Hippocampus"])
    x0 = inf.map_ev_to_x0(np.array([ev1, ev2]))
    assert np.all(x0 >= -2.4) and np.all(x0 <= -1.2)
    if ev1 <= ev2:
        assert x0[0] <= x0[1]
    else:
        assert x0[0] >= x0[1]


# ---------------------------------------------------------------------------
# 3. Bug-history: 0351045 & 1831806 (report deterministic DOM ID & point cloud)
# ---------------------------------------------------------------------------
def test_0351045_1831806_report_deterministic_dom_and_point_cloud():
    """Commits 0351045 & 1831806: report.py keeps deterministic plot DOM ID and scatter3d cortex."""
    report_path = os.path.join(os.path.dirname(__file__), "..", "vep_core", "viz", "report.py")
    src = open(report_path).read()
    assert "vep-plot" in src or "div_id" in src
    assert "Scatter3d" in src


# ---------------------------------------------------------------------------
# 4. Bug-history: analytics onset >= 0 & simultaneous-onset NaN fix
# ---------------------------------------------------------------------------
@given(
    onsets=st.lists(
        st.one_of(
            st.just(-1.0),
            st.just(0.0),
            st.floats(min_value=0.0, max_value=5000.0, allow_nan=False, allow_infinity=False),
        ),
        min_size=1,
        max_size=30,
    )
)
def test_analytics_recruitment_includes_t0_and_never_nan(onsets):
    """Analytics counts onset == 0.0 as recruited and never produces NaN mean_latency."""
    labels = [f"R{i}" for i in range(len(onsets))]
    m = analyze_propagation_values(onsets, labels)

    expected_rec = [t for t in onsets if t >= 0.0]
    assert m.n_recruited == len(expected_rec)
    assert 0.0 <= m.recruitment_ratio <= 1.0
    assert np.isfinite(m.mean_latency)
    assert m.mean_latency >= 0.0
    if 0.0 in onsets:
        assert m.n_recruited >= 1
        assert m.primary_ez_region == labels[onsets.index(0.0)]


# ---------------------------------------------------------------------------
# 5. Core Epileptor 6D drift invariants
# ---------------------------------------------------------------------------
@given(
    x1=st.floats(min_value=-4.0, max_value=4.0, allow_nan=False, allow_infinity=False),
    y1=st.floats(min_value=-20.0, max_value=5.0, allow_nan=False, allow_infinity=False),
    z=st.floats(min_value=0.0, max_value=6.0, allow_nan=False, allow_infinity=False),
    x2=st.floats(min_value=-3.0, max_value=3.0, allow_nan=False, allow_infinity=False),
    y2=st.floats(min_value=-5.0, max_value=5.0, allow_nan=False, allow_infinity=False),
    g=st.floats(min_value=-2.0, max_value=2.0, allow_nan=False, allow_infinity=False),
    c1=st.floats(min_value=-5.0, max_value=5.0, allow_nan=False, allow_infinity=False),
    c2=st.floats(min_value=-5.0, max_value=5.0, allow_nan=False, allow_infinity=False),
    x0_a=st.floats(min_value=-2.4, max_value=-1.3, allow_nan=False, allow_infinity=False),
    delta_x0=st.floats(min_value=1e-4, max_value=0.5, allow_nan=False, allow_infinity=False),
)
def test_epileptor_dfun_finiteness_coupling_linearity_and_x0_monotonicity(
    x1, y1, z, x2, y2, g, c1, c2, x0_a, delta_x0
):
    """Epileptor drift is finite, dx1 shifts linearly by coupling, and dz decreases in x0."""
    state = np.array([[x1, y1, z, x2, y2, g]], dtype=np.float64)
    x0_arr_a = np.array([x0_a], dtype=np.float64)
    x0_arr_b = np.array([x0_a + delta_x0], dtype=np.float64)

    d1 = dfun(state, np.array([c1]), x0_arr_a, 3.1, 0.45, 0.00035, 10.0)
    d2 = dfun(state, np.array([c2]), x0_arr_a, 3.1, 0.45, 0.00035, 10.0)
    db = dfun(state, np.array([c1]), x0_arr_b, 3.1, 0.45, 0.00035, 10.0)

    assert d1.shape == (1, 6)
    assert np.all(np.isfinite(d1))
    # Coupling linearity on dx1
    assert np.isclose(d2[0, 0] - d1[0, 0], c2 - c1, atol=1e-9, rtol=1e-6)
    # Other 5 state derivatives independent of coupling
    assert np.allclose(d1[0, 1:], d2[0, 1:], atol=1e-12)
    # Permittivity dz strictly decreases as x0 increases
    assert db[0, 2] < d1[0, 2]
    # vep.epileptor.epileptor_dfun matches vep_core.models.epileptor.dfun
    d_vep = epileptor_dfun(state, np.array([c1]), x0_arr_a, 3.1, 0.45, 10.0, 0.00035)
    assert np.allclose(d_vep, d1, atol=1e-12)


# ---------------------------------------------------------------------------
# 6. Connectivity normalization, zero-sync coupling, & CSR vs dense equivalence
# ---------------------------------------------------------------------------
@given(
    n=st.integers(min_value=2, max_value=10),
    sync_val=st.floats(min_value=-3.0, max_value=3.0, allow_nan=False, allow_infinity=False),
    seed=st.integers(min_value=0, max_value=10000),
)
def test_connectivity_zero_coupling_at_synchronization(n, sync_val, seed):
    """Delayed network coupling vanishes identically when all regions share state sync_val."""
    rng = np.random.default_rng(seed)
    weights = rng.random((n, n))
    weights = 0.5 * (weights + weights.T)
    np.fill_diagonal(weights, 0.0)
    weights /= np.max(weights) + 1e-10
    delays = rng.integers(0, 5, size=(n, n), dtype=np.int32)
    buf_size = int(np.max(delays)) + 10
    history = np.full((buf_size, n), sync_val, dtype=np.float64)

    coupling = compute_coupling(history, weights, delays, 7, buf_size, 0.15)
    assert np.allclose(coupling, 0.0, atol=1e-12)


@settings(max_examples=20, deadline=None)
@given(
    n=st.integers(min_value=3, max_value=8),
    seed=st.integers(min_value=0, max_value=5000),
    include_neg_dist=st.booleans(),
)
def test_simulator_fused_csr_matches_dense_and_clamps_negative_delays(
    n, seed, include_neg_dist
):
    """Fused CSR Simulator matches dense reference (noise=0) and handles negative distances."""
    rng = np.random.default_rng(seed)
    w = rng.random((n, n)) * (rng.random((n, n)) < 0.5)
    w = 0.5 * (w + w.T)
    np.fill_diagonal(w, 0.0)
    if np.max(w) > 0:
        w /= np.max(w)
    d = rng.uniform(0.0, 30.0, size=(n, n))
    d = 0.5 * (d + d.T)
    np.fill_diagonal(d, 0.0)
    if include_neg_dist:
        d[0, 1] = -10.0

    class _Anat:
        weights = w
        distances = d
        n_regions = n
        labels = [f"R{i}" for i in range(n)]

    phys = PhysicsConfig(noise=0.0)
    sim_cfg = SimulationConfig(dt=0.05, duration=5.0)
    sim = Simulator(_Anat(), sim_cfg=sim_cfg, phys_cfg=phys)
    assert np.all(sim.delays >= 0)

    np.random.seed(seed)
    t_arr, data, onsets = sim.run([0], duration=5.0)
    assert np.all(np.isfinite(data))
    assert np.all((onsets == -1.0) | (onsets >= 0.0))

    # ForwardSimulator also clamps negative distances safely
    fsim = ForwardSimulator(w, d, n)
    assert np.all(fsim.delays >= 0)

    # Compare deterministic output against dense step-by-step reference
    np.random.seed(seed)
    model = VepEpileptor(n, phys)
    model.set_epileptogenic_zones([0])
    state = model.initial_state()
    buf_sz = sim.buffer_size
    hist = np.empty((buf_sz, n), dtype=np.float64)
    hist[:] = state[:, 0]
    n_steps = int(5.0 / 0.05)
    ds = max(1, int(1.0 / 0.05))
    n_saved = n_steps // ds
    ref_data = np.zeros((n_saved, n), dtype=np.float32)
    for step in range(n_steps):
        c = compute_coupling(hist, w, sim.delays, step, buf_sz, phys.coupling)
        state = model.step(state, c, 0.05)
        hist[(step + 1) % buf_sz, :] = state[:, 0]
        if step % ds == 0 and (step // ds) < n_saved:
            ref_data[step // ds] = state[:, 0].astype(np.float32)

    assert np.allclose(data, ref_data, atol=1e-4)


@given(
    n=st.integers(min_value=2, max_value=12),
    seed=st.integers(min_value=0, max_value=5000),
)
def test_extract_sparse_edges_preserves_positive_weights(n, seed):
    """extract_sparse_edges retains exact positive edges and row weight sums."""
    rng = np.random.default_rng(seed)
    w = rng.uniform(-0.2, 1.0, size=(n, n))
    d = rng.integers(0, 10, size=(n, n), dtype=np.int32)
    indptr, cols, ew, ed = extract_sparse_edges(w, d)

    assert len(indptr) == n + 1
    assert indptr[0] == 0
    assert indptr[-1] == len(cols) == len(ew) == len(ed)
    assert np.all(ew > 0.0)
    for i in range(n):
        row_pos = w[i, w[i] > 0]
        assert np.isclose(np.sum(ew[indptr[i] : indptr[i + 1]]), np.sum(row_pos), atol=1e-12)


# ---------------------------------------------------------------------------
# 7. Fractional dynamics & Grünwald-Letnikov invariants
# ---------------------------------------------------------------------------
@given(
    beta=st.floats(min_value=0.05, max_value=0.95, allow_nan=False, allow_infinity=False),
    n_steps=st.integers(min_value=3, max_value=40),
)
def test_gl_weights_sign_and_strict_decay(beta, n_steps):
    """For 0 < beta < 1, w[0]=1, w[1:] < 0, and |w[j+1]| < |w[j]|."""
    w = grunwald_letnikov_weights(beta, n_steps)
    assert w.shape == (n_steps,)
    assert w[0] == pytest.approx(1.0)
    assert np.all(w[1:] < 0.0)
    assert np.all(np.abs(w[2:]) < np.abs(w[1:-1]))


@given(
    intercept=st.floats(min_value=-50.0, max_value=50.0, allow_nan=False, allow_infinity=False),
    slope=st.floats(min_value=-20.0, max_value=20.0, allow_nan=False, allow_infinity=False),
    dt=st.floats(min_value=0.05, max_value=5.0, allow_nan=False, allow_infinity=False),
    n_hist=st.integers(min_value=2, max_value=20),
)
def test_fractional_derivative_order_one_exact_on_linear_signals(intercept, slope, dt, n_hist):
    """At beta=1.0, fractional_derivative recovers exact slope of any linear signal."""
    hist = np.array([intercept - slope * k * dt for k in range(n_hist)], dtype=np.float64)
    deriv = fractional_derivative(hist, beta=1.0, dt=dt)
    assert np.isclose(deriv, slope, atol=1e-9, rtol=1e-9)


@settings(max_examples=25, deadline=None)
@given(
    n_elec=st.integers(min_value=2, max_value=8),
    beta=st.floats(min_value=0.2, max_value=1.0, allow_nan=False, allow_infinity=False),
    duration=st.integers(min_value=5, max_value=40),
    dt=st.sampled_from([0.5, 1.0, 2.0]),
    seed=st.integers(min_value=0, max_value=5000),
)
def test_simulate_fractional_seizure_invariants(n_elec, beta, duration, dt, seed):
    """Fractional seizure trajectory has valid shape, monotonic times, and [-3, 2] bounds."""
    rng = np.random.default_rng(seed)
    conn = rng.random((n_elec, n_elec)) * 0.1
    conn = 0.5 * (conn + conn.T)
    np.fill_diagonal(conn, 0.0)
    ez = [0]

    traj, times = simulate_fractional_seizure(n_elec, ez, conn, beta=beta, duration=duration, dt=dt)
    n_steps = int(duration / dt)
    assert traj.shape == (n_steps, n_elec)
    assert times.shape == (n_steps,)
    assert np.all(np.diff(times) > 0)
    assert np.all(np.isfinite(traj))
    assert np.all((traj >= -3.0) & (traj <= 2.0))
    assert traj[0, 0] == pytest.approx(-1.6)
    assert np.allclose(traj[0, 1:], -2.0)


# ---------------------------------------------------------------------------
# 8. Seizure-onset threshold monotonicity
# ---------------------------------------------------------------------------
@given(
    signal=st.lists(
        st.floats(min_value=-3.0, max_value=2.0, allow_nan=False, allow_infinity=False),
        min_size=1,
        max_size=50,
    ),
    theta1=st.floats(min_value=-3.0, max_value=2.0, allow_nan=False, allow_infinity=False),
    theta2=st.floats(min_value=-3.0, max_value=2.0, allow_nan=False, allow_infinity=False),
)
def test_onset_threshold_monotonicity(signal, theta1, theta2):
    """Lower threshold always triggers onset at or before higher threshold."""
    lo, hi = (theta1, theta2) if theta1 <= theta2 else (theta2, theta1)
    arr = np.asarray(signal, dtype=np.float64)
    idx_lo = np.where(arr > lo)[0]
    idx_hi = np.where(arr > hi)[0]
    t_lo = int(idx_lo[0]) if len(idx_lo) > 0 else -1
    t_hi = int(idx_hi[0]) if len(idx_hi) > 0 else -1
    if t_hi >= 0:
        assert 0 <= t_lo <= t_hi
