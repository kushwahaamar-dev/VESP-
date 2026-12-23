"""
Equivalence of our Epileptor against tvb-library.

``tvb.simulator.models.Epileptor`` is the reference implementation maintained by
the group that published the model, so we treat it as an oracle: for the same
state, parameters and coupling, our derivatives must equal theirs. This is the
test that makes every downstream result about seizure dynamics credible.

Skipped (not silently passed) if tvb-library is unavailable.
"""

import numpy as np
import pytest

from vep.config import PhysicsConfig
from vep.epileptor import Epileptor, epileptor_dfun, epileptor_dfun_with_stimulation

tvb_models = pytest.importorskip(
    "tvb.simulator.models.epileptor",
    reason="tvb-library not installed; cannot verify against the reference model",
)

# fastmath=True permits reassociation, so agreement is to a few ULP rather than
# bit-exact. Anything above this tolerance is a real discrepancy in the equations.
RTOL = 1e-11
ATOL = 1e-13


def _tvb_reference(state, coupling_pop1, cfg, x0, Ks):
    """Derivatives from tvb-library for the same system, in our (n, 6) layout."""
    model = tvb_models.Epileptor(
        a=np.array([cfg.a]), b=np.array([cfg.b]),
        c=np.array([cfg.c]), d=np.array([cfg.d]),
        aa=np.array([cfg.aa]), bb=np.array([cfg.bb]),
        r=np.array([cfg.r]), tau=np.array([cfg.tau2]),
        Iext=np.array([cfg.Iext1]), Iext2=np.array([cfg.Iext2]),
        slope=np.array([cfg.slope]), tt=np.array([cfg.tt]),
        x0=np.asarray(x0, dtype=float),
        # Our dfun has no fast (Kvf) or population-2 (Kf) coupling terms, so
        # those channels must be zero for a like-for-like comparison.
        Kvf=np.array([0.0]), Kf=np.array([0.0]), Ks=np.array([Ks]),
        modification=np.array([False]),
    )
    model.configure()

    n = state.shape[0]
    # TVB layout: (state_variable, node, mode)
    tvb_state = state.T.reshape(6, n, 1).copy()
    tvb_coupling = np.zeros((2, n, 1))
    tvb_coupling[0, :, 0] = coupling_pop1

    return model.dfun(tvb_state, tvb_coupling, local_coupling=0.0)[:, :, 0].T


def _our_derivatives(state, coupling_pop1, cfg, x0, Ks):
    """Our derivatives for the same system.

    TVB writes the permittivity coupling as ``+Ks * c_pop1`` while we write
    ``-coupling``, so the two agree when ``coupling == -Ks * c_pop1``.
    """
    coupling = -Ks * np.asarray(coupling_pop1, dtype=float)
    params = (cfg.Iext1, cfg.Iext2, cfg.r, cfg.tau2,
              cfg.a, cfg.b, cfg.c, cfg.d, cfg.aa, cfg.bb, cfg.slope, cfg.tt)
    return epileptor_dfun(state, coupling, np.asarray(x0, dtype=float), *params)


def _random_states(rng, n):
    """States spanning both branches of f1, both branches of f2, and z < 0."""
    state = np.empty((n, 6))
    state[:, 0] = rng.uniform(-2.5, 2.0, n)    # x1 straddles 0
    state[:, 1] = rng.uniform(-15.0, 5.0, n)   # y1
    state[:, 2] = rng.uniform(-1.5, 6.0, n)    # z straddles 0
    state[:, 3] = rng.uniform(-1.5, 1.5, n)    # x2 straddles -0.25
    state[:, 4] = rng.uniform(-1.0, 1.0, n)    # y2
    state[:, 5] = rng.uniform(-1.0, 1.0, n)    # g
    return state


def test_default_parameters_match_tvb():
    """Our config defaults must be the reference model's defaults."""
    reference = tvb_models.Epileptor()
    reference.configure()
    cfg = PhysicsConfig()

    for ours, theirs in [("a", "a"), ("b", "b"), ("c", "c"), ("d", "d"),
                         ("aa", "aa"), ("bb", "bb"), ("r", "r"),
                         ("tau2", "tau"), ("Iext1", "Iext"), ("Iext2", "Iext2"),
                         ("slope", "slope"), ("tt", "tt")]:
        expected = np.asarray(getattr(reference, theirs)).ravel()[0]
        assert getattr(cfg, ours) == pytest.approx(expected), (
            f"PhysicsConfig.{ours} disagrees with TVB Epileptor.{theirs}"
        )


@pytest.mark.parametrize("trial", range(20))
def test_dfun_matches_tvb_on_random_states(trial):
    """Randomised states, uncoupled, across every piecewise branch."""
    rng = np.random.default_rng(1000 + trial)
    n = 12
    cfg = PhysicsConfig()
    state = _random_states(rng, n)
    x0 = rng.uniform(-3.0, -1.0, n)
    zero_coupling = np.zeros(n)

    ours = _our_derivatives(state, zero_coupling, cfg, x0, Ks=0.0)
    theirs = _tvb_reference(state, zero_coupling, cfg, x0, Ks=0.0)

    np.testing.assert_allclose(ours, theirs, rtol=RTOL, atol=ATOL)


@pytest.mark.parametrize("Ks", [-2.0, -0.5, 0.5, 3.0])
def test_dfun_matches_tvb_with_coupling(Ks):
    """The permittivity coupling term must enter z with the same sign as TVB."""
    rng = np.random.default_rng(7)
    n = 16
    cfg = PhysicsConfig()
    state = _random_states(rng, n)
    x0 = rng.uniform(-3.0, -1.0, n)
    coupling_pop1 = rng.normal(0.0, 2.0, n)

    ours = _our_derivatives(state, coupling_pop1, cfg, x0, Ks=Ks)
    theirs = _tvb_reference(state, coupling_pop1, cfg, x0, Ks=Ks)

    np.testing.assert_allclose(ours, theirs, rtol=RTOL, atol=ATOL)


@pytest.mark.parametrize("field,value", [
    ("slope", 0.5), ("tt", 1.7), ("tau2", 25.0), ("aa", 4.0),
    ("bb", 1.0), ("Iext1", 3.5), ("Iext2", 0.8), ("r", 0.002),
    ("a", 1.3), ("b", 2.5), ("c", 0.8), ("d", 4.0),
])
def test_dfun_matches_tvb_off_default_parameters(field, value):
    """Every parameter we expose must have the same meaning as TVB's."""
    rng = np.random.default_rng(99)
    n = 10
    cfg = PhysicsConfig(**{field: value})
    state = _random_states(rng, n)
    x0 = rng.uniform(-3.0, -1.0, n)
    coupling_pop1 = rng.normal(0.0, 1.0, n)

    ours = _our_derivatives(state, coupling_pop1, cfg, x0, Ks=-1.0)
    theirs = _tvb_reference(state, coupling_pop1, cfg, x0, Ks=-1.0)

    np.testing.assert_allclose(ours, theirs, rtol=RTOL, atol=ATOL)


def test_f2_branch_boundary():
    """f2 is 0 below x2 = -0.25 and aa*(x2+0.25) above — the branch we had inverted."""
    cfg = PhysicsConfig()
    x2_values = np.array([-1.0, -0.3, -0.2500001, -0.25, -0.2499999, 0.0, 1.0])
    n = len(x2_values)
    state = np.zeros((n, 6))
    state[:, 0] = -1.6
    state[:, 2] = 3.0
    state[:, 3] = x2_values
    x0 = np.full(n, -1.6)

    ours = _our_derivatives(state, np.zeros(n), cfg, x0, Ks=0.0)
    theirs = _tvb_reference(state, np.zeros(n), cfg, x0, Ks=0.0)
    np.testing.assert_allclose(ours[:, 4], theirs[:, 4], rtol=RTOL, atol=ATOL)

    # Below the switch dy2 must vanish when y2 = 0; above it must be positive.
    assert ours[0, 4] == pytest.approx(0.0)
    assert ours[1, 4] == pytest.approx(0.0)
    assert ours[-1, 4] > 0.0


def test_z_stays_bounded_below():
    """The -0.1*z^7 branch must push strongly negative z back up."""
    cfg = PhysicsConfig()
    state = np.zeros((1, 6))
    state[0] = [-1.6, -10.0, -2.0, -1.0, 0.0, 0.0]
    x0 = np.array([-1.6])

    ours = _our_derivatives(state, np.zeros(1), cfg, x0, Ks=0.0)
    theirs = _tvb_reference(state, np.zeros(1), cfg, x0, Ks=0.0)
    np.testing.assert_allclose(ours, theirs, rtol=RTOL, atol=ATOL)
    assert ours[0, 2] > 0.0, "dz/dt should be positive for z well below zero"


def test_deterministic_trajectory_matches_tvb():
    """
    Agreement on derivatives is necessary but not sufficient — integrate both
    models with the same deterministic Heun scheme and compare trajectories over
    a full seizure, which is what any downstream result actually depends on.
    """
    cfg = PhysicsConfig()
    x0 = np.array([-1.6])
    ic = np.array([Epileptor.INTERICTAL_STATE], dtype=float)
    dt, n_steps = 0.05, 40_000     # 2 s, long enough to contain seizure onset

    def heun(dfun, state):
        trace = np.empty((n_steps, 6))
        for step in range(n_steps):
            k1 = dfun(state)
            k2 = dfun(state + dt * k1)
            state = state + 0.5 * dt * (k1 + k2)
            trace[step] = state[0]
        return trace

    params = (cfg.Iext1, cfg.Iext2, cfg.r, cfg.tau2,
              cfg.a, cfg.b, cfg.c, cfg.d, cfg.aa, cfg.bb, cfg.slope, cfg.tt)
    ours = heun(lambda s: epileptor_dfun(s, np.zeros(1), x0, *params), ic.copy())
    theirs = heun(lambda s: _tvb_reference(s, np.zeros(1), cfg, x0, Ks=0.0), ic.copy())

    assert np.all(np.isfinite(ours)), "our trajectory diverged"
    # Chaotic dynamics amplify round-off, so require agreement early and a
    # matching attractor throughout rather than pointwise equality at 2 s.
    np.testing.assert_allclose(ours[:2000], theirs[:2000], rtol=1e-8, atol=1e-9)
    for var in range(6):
        assert ours[:, var].min() == pytest.approx(theirs[:, var].min(), abs=1e-3)
        assert ours[:, var].max() == pytest.approx(theirs[:, var].max(), abs=1e-3)


def test_bifurcation_separates_healthy_from_epileptogenic():
    """
    The defining property of the model: x0 below the critical value leaves a node
    at rest, above it the node seizes autonomously. If this ever breaks, every
    epileptogenic-zone result downstream is meaningless.
    """
    cfg = PhysicsConfig()
    dt, n_steps = 0.05, 120_000    # 6 s

    def fraction_ictal(x0_value):
        model = Epileptor(1, cfg, seed=7)
        model.x0[:] = x0_value
        state, coupling = model.initial_state(), np.zeros(1)
        x1 = np.empty(n_steps)
        for step in range(n_steps):
            state = model.step_heun(state, coupling, dt)
            x1[step] = state[0, 0]
        assert np.all(np.isfinite(x1)), f"diverged at x0={x0_value}"
        return float((x1 > 0.0).mean())

    healthy = fraction_ictal(cfg.x0_healthy)          # -2.4, below x0_c = -2.05
    epileptogenic = fraction_ictal(cfg.x0_ez)         # -1.6, above x0_c

    assert healthy == 0.0, "a healthy node entered the ictal branch"
    assert epileptogenic > 0.1, "an epileptogenic node failed to seize"


def test_stimulation_only_perturbs_z():
    """Stimulation enters dz/dt as -tt*r*I and touches nothing else."""
    rng = np.random.default_rng(3)
    n = 8
    cfg = PhysicsConfig()
    state = _random_states(rng, n)
    x0 = rng.uniform(-3.0, -1.0, n)
    coupling = np.zeros(n)
    stim = rng.uniform(0.0, 1.0, n)
    params = (cfg.Iext1, cfg.Iext2, cfg.r, cfg.tau2,
              cfg.a, cfg.b, cfg.c, cfg.d, cfg.aa, cfg.bb, cfg.slope, cfg.tt)

    base = epileptor_dfun(state, coupling, x0, *params)
    stimulated = epileptor_dfun_with_stimulation(state, coupling, x0, *params, stim)

    expected_dz = base[:, 2] - cfg.tt * cfg.r * stim
    np.testing.assert_allclose(stimulated[:, 2], expected_dz, rtol=RTOL, atol=ATOL)
    for col in (0, 1, 3, 4, 5):
        np.testing.assert_allclose(stimulated[:, col], base[:, col],
                                   rtol=RTOL, atol=ATOL)
