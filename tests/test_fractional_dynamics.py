import numpy as np
import pytest

from fractional_dynamics import (
    fractional_derivative,
    grunwald_letnikov_weights,
    simulate_fractional_seizure,
)


def test_grunwald_letnikov_first_order_recovers_finite_difference():
    weights = grunwald_letnikov_weights(beta=1.0, n_steps=5)
    assert np.allclose(weights, [1.0, -1.0, 0.0, 0.0, 0.0])


def test_grunwald_letnikov_fractional_weights_decay():
    weights = grunwald_letnikov_weights(beta=0.5, n_steps=8)
    assert weights[0] == pytest.approx(1.0)
    assert weights[1] == pytest.approx(-0.5)
    assert np.all(weights[1:] < 0)
    assert np.all(np.abs(np.diff(weights[1:])) >= 0)


def test_fractional_derivative_constant_signal_at_order_one_is_zero():
    history = np.full(6, 3.5)
    assert fractional_derivative(history, beta=1.0, dt=0.5) == pytest.approx(0.0)


def test_fractional_derivative_linear_signal_at_order_one_matches_slope():
    dt = 0.25
    slope = 4.0
    # History is ordered newest-first: [x(t), x(t-dt), x(t-2dt), ...]
    history = np.array([10.0 - slope * k * dt for k in range(5)])
    assert fractional_derivative(history, beta=1.0, dt=dt) == pytest.approx(slope)


def test_simulate_fractional_seizure_shapes_bounds_and_ez_init():
    n_electrodes = 4
    connectivity = np.array(
        [
            [0.0, 0.2, 0.1, 0.0],
            [0.2, 0.0, 0.2, 0.1],
            [0.1, 0.2, 0.0, 0.2],
            [0.0, 0.1, 0.2, 0.0],
        ]
    )
    trajectory, times = simulate_fractional_seizure(
        n_electrodes=n_electrodes,
        ez_indices=[1],
        connectivity=connectivity,
        beta=0.8,
        duration=20,
        dt=1,
    )
    assert trajectory.shape == (20, n_electrodes)
    assert times.shape == (20,)
    assert trajectory[0, 1] == pytest.approx(-1.6)
    assert trajectory[0, 0] == pytest.approx(-2.0)
    assert np.all(np.isfinite(trajectory))
    assert np.all((trajectory >= -3.0) & (trajectory <= 2.0))
