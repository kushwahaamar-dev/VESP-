"""Repeatable performance benchmark for VESP- simulation hot paths.

Measures:
  1. vep.simulator.Simulator.run (76-region Epileptor with transmission delays)
  2. vep_core.simulation.forward.ForwardSimulator.run (76-region Epileptor)
  3. fractional_dynamics.simulate_fractional_seizure (88 electrodes, 2000 steps)
"""

import statistics
import time
import numpy as np


def _synthetic_network(n_regions: int = 76, density: float = 0.25, seed: int = 42):
    rng = np.random.default_rng(seed)
    mask = rng.random((n_regions, n_regions)) < density
    weights = rng.random((n_regions, n_regions)) * mask
    weights = 0.5 * (weights + weights.T)
    np.fill_diagonal(weights, 0.0)
    weights /= np.max(weights) + 1e-10
    lengths = rng.uniform(10.0, 120.0, size=(n_regions, n_regions))
    lengths = 0.5 * (lengths + lengths.T)
    np.fill_diagonal(lengths, 0.0)
    return weights, lengths


class _MockAnatomy:
    def __init__(self, weights, distances):
        self.weights = weights
        self.distances = distances
        self.n_regions = weights.shape[0]
        self.labels = [f"R{i}" for i in range(self.n_regions)]


def bench_vep_simulator(runs: int = 5, duration: float = 500.0):
    from vep.simulator import Simulator

    weights, lengths = _synthetic_network(76, density=0.25)
    anatomy = _MockAnatomy(weights, lengths)
    sim = Simulator(anatomy)

    # Warmup (JIT compilation)
    np.random.seed(0)
    sim.run([0, 1, 2], duration=50.0)

    times = []
    for r in range(runs):
        np.random.seed(100 + r)
        t0 = time.perf_counter()
        sim.run([0, 1, 2], duration=duration)
        times.append(time.perf_counter() - t0)
    return times


def bench_vep_core_simulator(runs: int = 5, duration: float = 500.0):
    from vep_core.simulation.forward import ForwardSimulator

    weights, lengths = _synthetic_network(76, density=0.25)
    sim = ForwardSimulator(weights, lengths, 76)
    x0 = np.full(76, -2.2)
    x0[:3] = -1.6

    # Warmup (JIT compilation)
    np.random.seed(0)
    sim.run(x0, duration=50.0)

    times = []
    for r in range(runs):
        np.random.seed(200 + r)
        t0 = time.perf_counter()
        sim.run(x0, duration=duration)
        times.append(time.perf_counter() - t0)
    return times


def bench_fractional_seizure(runs: int = 5, n_electrodes: int = 88, duration: int = 2000):
    from fractional_dynamics import simulate_fractional_seizure

    rng = np.random.default_rng(7)
    conn = rng.random((n_electrodes, n_electrodes)) * 0.1
    conn = 0.5 * (conn + conn.T)
    np.fill_diagonal(conn, 0.0)

    # Warmup
    simulate_fractional_seizure(n_electrodes, [0, 1, 2], conn, beta=0.8, duration=50, dt=1)

    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        simulate_fractional_seizure(n_electrodes, [0, 1, 2], conn, beta=0.8, duration=duration, dt=1)
        times.append(time.perf_counter() - t0)
    return times


def _report(name: str, times):
    med = statistics.median(times)
    mn, mx = min(times), max(times)
    print(f"{name:40s} | runs={len(times)} | median={med*1000:8.2f} ms | min={mn*1000:8.2f} ms | max={mx*1000:8.2f} ms")


def main():
    _report("vep.Simulator (76 reg, 500ms/10k steps)", bench_vep_simulator())
    _report("vep_core.ForwardSim (76 reg, 500ms)", bench_vep_core_simulator())
    _report("fractional_dynamics (88 elec, 2000 st)", bench_fractional_seizure())


if __name__ == "__main__":
    main()
