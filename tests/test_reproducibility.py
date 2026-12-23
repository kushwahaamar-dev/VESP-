"""
Reproducibility of stochastic simulation.

Nothing in this project was seeded before, which meant no figure or number could
be regenerated — including by us. These tests pin that down: equal seeds must
give identical trajectories, and different seeds must give different ones.
"""

import numpy as np

from vep.config import PhysicsConfig
from vep.epileptor import Epileptor
from vep.fractional import FractionalEpileptor


def _run(model, n_steps=200, dt=0.05):
    state = model.initial_state()
    coupling = np.zeros(model.n_regions)
    trace = np.empty((n_steps, model.n_regions))
    for step in range(n_steps):
        state = model.step_heun(state, coupling, dt)
        trace[step] = Epileptor.compute_lfp(state)
    return trace


def test_same_seed_gives_identical_trajectory():
    a = _run(Epileptor(6, seed=42))
    b = _run(Epileptor(6, seed=42))
    np.testing.assert_array_equal(a, b)


def test_different_seed_gives_different_trajectory():
    a = _run(Epileptor(6, seed=42))
    b = _run(Epileptor(6, seed=43))
    assert not np.allclose(a, b), "different seeds produced the same trajectory"


def test_initial_state_is_seeded():
    a = Epileptor(10, seed=7).initial_state()
    b = Epileptor(10, seed=7).initial_state()
    np.testing.assert_array_equal(a, b)


def test_unseeded_models_differ():
    """seed=None must still draw fresh entropy rather than a fixed default."""
    a = Epileptor(10).initial_state()
    b = Epileptor(10).initial_state()
    assert not np.allclose(a, b)


def test_fractional_model_is_seeded():
    a = FractionalEpileptor(5, alpha_slow=0.9, memory_length=32, seed=11)
    b = FractionalEpileptor(5, alpha_slow=0.9, memory_length=32, seed=11)

    coupling = np.zeros(5)
    state_a, state_b = a.initial_state(), b.initial_state()
    for _ in range(50):
        state_a = a.step_fractional(state_a, coupling, 0.05)
        state_b = b.step_fractional(state_b, coupling, 0.05)

    np.testing.assert_array_equal(state_a, state_b)


def test_fractional_alpha_one_reduces_to_euler():
    """With every alpha at 1 the GL scheme must reproduce plain Euler exactly."""
    cfg = PhysicsConfig()
    frac = FractionalEpileptor(4, cfg, alpha_fast=1.0, alpha_slow=1.0,
                               alpha_spike=1.0, memory_length=64, seed=5)
    integer = Epileptor(4, cfg, seed=5)

    coupling = np.zeros(4)
    state_f = frac.initial_state()
    state_i = integer.initial_state()
    np.testing.assert_array_equal(state_f, state_i)

    for _ in range(100):
        state_f = frac.step_fractional(state_f, coupling, 0.05)
        state_i = integer.step(state_i, coupling, 0.05)

    np.testing.assert_allclose(state_f, state_i, rtol=1e-12, atol=1e-14)


def test_no_clamping_by_default():
    """Clamping was a workaround for a wrong dy2; it must stay off unless asked."""
    assert PhysicsConfig().clamp_state is False

    model = Epileptor(1, seed=1)
    state = np.array([[9.0, 0.0, 20.0, 9.0, 9.0, 9.0]])
    unclamped = model._clamp_state(state.copy())
    np.testing.assert_array_equal(unclamped, state)

    model.config = PhysicsConfig(clamp_state=True)
    clamped = model._clamp_state(state.copy())
    assert clamped[0, 0] == 4.0 and clamped[0, 2] == 12.0


def test_simulation_stays_finite_without_clamping():
    """A seizing network must not diverge now that clamping is disabled."""
    model = Epileptor(8, seed=123)
    model.set_epileptogenic_zones([0, 1])
    trace = _run(model, n_steps=4000)
    assert np.all(np.isfinite(trace)), "trajectory went non-finite"
    assert np.max(np.abs(trace)) < 1e3, "trajectory grew implausibly large"
