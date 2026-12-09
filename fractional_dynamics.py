"""
Fractional-Order Seizure Dynamics
Implements Grünwald-Letnikov fractional derivative for memory effects
"""
import numpy as np


def grunwald_letnikov_weights(beta, n_steps):
    """
    Compute Grünwald-Letnikov weights for fractional derivative of order beta

    Args:
        beta: Fractional order (0 < beta <= 1)
        n_steps: Number of time steps (memory length)

    Returns:
        weights: Array of size n_steps with GL weights
    """
    if n_steps <= 0:
        return np.empty(0, dtype=np.float64)
    weights = np.empty(n_steps, dtype=np.float64)
    weights[0] = 1.0
    if n_steps > 1:
        j = np.arange(1, n_steps, dtype=np.float64)
        weights[1:] = np.cumprod(1.0 - (1.0 + beta) / j)
    return weights


def fractional_derivative(x_history, beta, dt):
    """
    Compute fractional derivative D^beta x / dt^beta using Grünwald-Letnikov

    Args:
        x_history: Array of past states [x(t), x(t-dt), x(t-2dt), ...]
        beta: Fractional order (0 < beta <= 1)
        dt: Time step

    Returns:
        D^beta x: Fractional derivative at current time
    """
    x_arr = np.asarray(x_history, dtype=np.float64)
    weights = grunwald_letnikov_weights(beta, len(x_arr))
    return float(np.dot(weights, x_arr) / (dt ** beta))


def simulate_fractional_seizure(
    n_electrodes, ez_indices, connectivity, beta=0.8, duration=2000, dt=1
):
    """
    Simulate seizure with fractional-order dynamics

    Args:
        n_electrodes: Number of electrodes
        ez_indices: Indices of epileptogenic zone
        connectivity: Electrode connectivity matrix
        beta: Fractional time order (0 < beta <= 1)
        duration: Simulation duration (ms)
        dt: Time step (ms)

    Returns:
        x: State trajectory [n_steps, n_electrodes]
        times: Time vector
    """
    n_steps = int(duration / dt)
    max_memory = 100
    dt_beta = dt ** beta
    weights = grunwald_letnikov_weights(beta, min(max(n_steps, 1), max_memory))

    x_trajectory = np.zeros((n_steps, n_electrodes), dtype=np.float64)
    if n_steps == 0:
        return x_trajectory, np.arange(0, dtype=np.float64)

    x_trajectory[0, :] = -2.0
    x_trajectory[0, ez_indices] = -1.6

    for t in range(1, n_steps):
        x_curr = x_trajectory[t - 1]
        coupling = connectivity @ (x_curr - x_curr.mean())
        f_x = 0.01 * (x_curr + 2.0) * (1.0 - x_curr) + 0.05 * coupling
        f_x[x_curr > -1.0] += 0.1

        if t > 1:
            mem_len = t if t < max_memory else max_memory
            hist_window = x_trajectory[t - mem_len : t][::-1]
            weighted_hist = weights[:mem_len] @ hist_window
            x_new = x_curr + dt_beta * f_x - weighted_hist
        else:
            x_new = x_curr + f_x * dt

        np.clip(x_new, -3.0, 2.0, out=x_trajectory[t])

    times = np.arange(n_steps) * dt
    return x_trajectory, times
