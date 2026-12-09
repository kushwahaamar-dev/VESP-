"""Formal verification of VESP- mathematical & simulation invariants using Z3.

Run with:
    /Users/amar/Codes/ak/_overhaul/.venv/bin/python verify/invariants.py

Exits with code 0 iff every proved invariant is UNSAT (no counterexample)
and every documented legacy-bug check exhibits its expected counterexample.
"""

import sys
from z3 import (
    And,
    If,
    Int,
    Not,
    Or,
    Real,
    RealVal,
    Solver,
    sat,
    unsat,
)


def _prove(name: str, solver: Solver) -> None:
    """Assert that the negated invariant has no counterexample (UNSAT)."""
    res = solver.check()
    if res != unsat:
        model = solver.model() if res == sat else None
        raise AssertionError(f"INVARIANT FAILED [{name}]: status={res}, counterexample={model}")
    print(f"[PROVED]         {name}")


def _expect_counterexample(name: str, solver: Solver) -> None:
    """Assert that a legacy buggy predicate HAS a concrete counterexample (SAT)."""
    res = solver.check()
    if res != sat:
        raise AssertionError(f"EXPECTED COUNTEREXAMPLE [{name}]: got {res}")
    print(f"[COUNTEREXAMPLE] {name} -> {solver.model()}")


# ---------------------------------------------------------------------------
# 1. Time-grid monotonicity & downsampled buffer bounds
# ---------------------------------------------------------------------------
def verify_time_grid_and_downsampling() -> None:
    # 1a. Uniform grid t_k = k * dt is strictly monotonic and bounded
    dt = Real("dt")
    k1, k2, n_steps = Int("k1"), Int("k2"), Int("n_steps")
    s = Solver()
    s.add(dt > 0, n_steps >= 2, 0 <= k1, k1 < k2, k2 < n_steps)
    t1 = k1 * dt
    t2 = k2 * dt
    # Negate: t1 >= t2 or t1 < 0 or t2 > (n_steps - 1) * dt
    s.add(Or(t1 >= t2, t1 < 0, t2 > (n_steps - 1) * dt))
    _prove("time_grid_strict_monotonicity_and_bounds", s)

    # 1b. Legacy guard-less downsampling bug: t % ds == 0 can yield t // ds == n_saved
    t, ds, n_steps = Int("t"), Int("ds"), Int("n_steps")
    n_saved = n_steps / ds
    save_idx = t / ds
    s_bug = Solver()
    s_bug.add(ds >= 2, n_steps >= ds, t >= 0, t < n_steps, t % ds == 0)
    s_bug.add(save_idx >= n_saved)
    _expect_counterexample("downsampling_without_guard_overflows_n_saved", s_bug)

    # 1c. With guard (save_idx < n_saved), save_idx is always in [0, n_saved - 1]
    s_ok = Solver()
    s_ok.add(ds >= 1, n_steps >= ds, t >= 0, t < n_steps, t % ds == 0, save_idx < n_saved)
    s_ok.add(Or(save_idx < 0, save_idx >= n_saved))
    _prove("downsampling_guarded_index_in_bounds", s_ok)


# ---------------------------------------------------------------------------
# 2. Ring-buffer delayed coupling bounds & read-after-write safety
# ---------------------------------------------------------------------------
def verify_ring_buffer_safety() -> None:
    t = Int("t")
    delay = Int("delay")
    max_delay = Int("max_delay")
    buf = max_delay + 10

    curr_idx = t % buf
    next_idx = (t + 1) % buf
    raw_hist = curr_idx - delay
    hist_idx = If(raw_hist < 0, raw_hist + buf, raw_hist)

    # 2a. With non-negative clamped delay (0 <= delay <= max_delay) and buf = max_delay + 10:
    #     (i) 0 <= hist_idx < buf
    #     (ii) hist_idx == (t - delay) % buf
    #     (iii) hist_idx != next_idx (no read-after-write hazard in fused loop)
    s = Solver()
    s.add(t >= 0, max_delay >= 0, delay >= 0, delay <= max_delay)
    s.add(
        Or(
            hist_idx < 0,
            hist_idx >= buf,
            hist_idx != (t - delay) % buf,
            hist_idx == next_idx,
        )
    )
    _prove("ring_buffer_bounds_equivalence_and_no_RAW_hazard", s)

    # 2b. Counterexample: negative delay (unclamped negative distance) causes OOB hist_idx >= buf
    s_neg = Solver()
    s_neg.add(t >= 0, max_delay >= 0, delay < 0, delay >= -5)
    s_neg.add(hist_idx >= buf)
    _expect_counterexample("unclamped_negative_delay_causes_oob_ring_buffer_read", s_neg)

    # 2c. Counterexample: if buffer_size == max_delay + 1, fused loop has a RAW hazard (hist_idx == next_idx)
    buf_tight = max_delay + 1
    curr_t = t % buf_tight
    next_t = (t + 1) % buf_tight
    raw_t = curr_t - delay
    hist_t = If(raw_t < 0, raw_t + buf_tight, raw_t)
    s_raw = Solver()
    s_raw.add(t >= 0, max_delay >= 1, delay >= 0, delay <= max_delay)
    s_raw.add(hist_t == next_t)
    _expect_counterexample("tight_buffer_max_delay_plus_1_has_RAW_hazard", s_raw)


# ---------------------------------------------------------------------------
# 3. Connectivity matrix non-negativity, zero-diagonal, symmetry & sync coupling
# ---------------------------------------------------------------------------
def verify_connectivity_invariants() -> None:
    n = 3
    w = [[Real(f"w_{i}_{j}") for j in range(n)] for i in range(n)]
    max_w = Real("max_w")

    # Cleaned matrix: zero diagonal, non-negative off-diagonal
    cleaned = [
        [RealVal(0) if i == j else If(w[i][j] > 0, w[i][j], RealVal(0)) for j in range(n)]
        for i in range(n)
    ]

    # Define max_w as the maximum entry of cleaned (when > 0)
    s = Solver()
    s.add(max_w > 0)
    for i in range(n):
        for j in range(n):
            s.add(cleaned[i][j] <= max_w)
    s.add(Or(*[cleaned[i][j] == max_w for i in range(n) for j in range(n)]))

    # Normalized matrix
    wn = [[cleaned[i][j] / max_w for j in range(n)] for i in range(n)]

    # 3a. Non-negativity, <= 1, zero diagonal
    bad_bounds = []
    for i in range(n):
        bad_bounds.append(wn[i][i] != 0)
        for j in range(n):
            bad_bounds.append(wn[i][j] < 0)
            bad_bounds.append(wn[i][j] > 1)
    s.push()
    s.add(Or(*bad_bounds))
    _prove("connectivity_nonnegative_unit_bounded_zero_diagonal", s)
    s.pop()

    # 3b. Symmetry preservation
    s.push()
    for i in range(n):
        for j in range(i + 1, n):
            s.add(w[i][j] == w[j][i])
    s.add(Or(*[wn[i][j] != wn[j][i] for i in range(n) for j in range(i + 1, n)]))
    _prove("connectivity_normalization_preserves_symmetry", s)
    s.pop()

    # 3c. Zero coupling at global synchronization (all x1_j == c)
    g_coup, c_sync = Real("g_coup"), Real("c_sync")
    s.push()
    coup_violations = []
    for i in range(n):
        c_sum = sum(wn[i][j] * c_sync for j in range(n))
        w_sum = sum(wn[i][j] for j in range(n))
        coupling_i = g_coup * (c_sum - w_sum * c_sync)
        coup_violations.append(coupling_i != 0)
    s.add(Or(*coup_violations))
    _prove("delayed_coupling_vanishes_at_synchronization", s)
    s.pop()


# ---------------------------------------------------------------------------
# 4. Clamping / stability bounds & EV -> x0 monotonicity
# ---------------------------------------------------------------------------
def verify_clamping_and_ev_mapping() -> None:
    def map_x0(ev):
        raw = RealVal("-2.2") + RealVal("0.6") * ev
        return If(raw < RealVal("-2.4"), RealVal("-2.4"), If(raw > RealVal("-1.2"), RealVal("-1.2"), raw))

    ev1, ev2 = Real("ev1"), Real("ev2")
    x0_1, x0_2 = map_x0(ev1), map_x0(ev2)

    # 4a. Global clamping bounds [-2.4, -1.2] for arbitrary real EV
    s = Solver()
    s.add(Or(x0_1 < RealVal("-2.4"), x0_1 > RealVal("-1.2")))
    _prove("map_ev_to_x0_clamped_within_stability_bounds", s)

    # 4b. Monotonicity across all reals & strict monotonicity on [0, 1]
    s_mono = Solver()
    s_mono.add(ev1 <= ev2, x0_1 > x0_2)
    _prove("map_ev_to_x0_monotonic_all_reals", s_mono)

    s_strict = Solver()
    s_strict.add(ev1 >= 0, ev1 < ev2, ev2 <= 1)
    s_strict.add(Or(x0_1 >= x0_2, x0_1 < RealVal("-2.2"), x0_2 > RealVal("-1.6")))
    _prove("map_ev_to_x0_strictly_monotonic_on_unit_interval", s_strict)

    # 4c. Fractional trajectory clamping keeps state in [-3.0, 2.0]
    x_raw = Real("x_raw")
    x_clamped = If(x_raw < RealVal("-3.0"), RealVal("-3.0"), If(x_raw > RealVal("2.0"), RealVal("2.0"), x_raw))
    s_clamp = Solver()
    s_clamp.add(Or(x_clamped < RealVal("-3.0"), x_clamped > RealVal("2.0")))
    _prove("fractional_state_clamping_bounds", s_clamp)


# ---------------------------------------------------------------------------
# 5. Epileptor permittivity drift & seizure-onset threshold monotonicity
# ---------------------------------------------------------------------------
def verify_epileptor_and_onset_monotonicity() -> None:
    # 5a. Epileptor slow variable drift: dz = r * (4*(x1 - x0) - z)
    #     For r > 0 and fixed (x1, z), higher x0 (more epileptogenic) strictly reduces dz.
    x1, z, r, x0_a, x0_b = Real("x1"), Real("z"), Real("r"), Real("x0_a"), Real("x0_b")
    dz_a = r * (4 * (x1 - x0_a) - z)
    dz_b = r * (4 * (x1 - x0_b) - z)
    s = Solver()
    s.add(r > 0, x0_a < x0_b, dz_a <= dz_b)
    _prove("epileptor_dz_strictly_decreasing_in_x0", s)

    # 5b. Seizure-onset threshold monotonicity over a finite horizon T=6:
    #     If theta1 <= theta2 and trajectory crosses theta2 at step t2,
    #     then it must also cross theta1 at some step t1 <= t2.
    T = 6
    xs = [Real(f"x_{t}") for t in range(T)]
    theta1, theta2 = Real("theta1"), Real("theta2")

    def first_crossing(theta):
        # Returns first t in [0..T-1] where xs[t] > theta, else -1
        expr = Int("never_val")
        expr = -1
        for t in range(T - 1, -1, -1):
            expr = If(xs[t] > theta, t, expr)
        return expr

    t1 = first_crossing(theta1)
    t2 = first_crossing(theta2)
    s_onset = Solver()
    s_onset.add(theta1 <= theta2, t2 >= 0)
    s_onset.add(Or(t1 < 0, t1 > t2))
    _prove("seizure_onset_time_monotonic_in_threshold", s_onset)

    # 5c. Legacy analytics bug: `onset > 0` drops valid onset at t == 0.0
    onset = Real("onset")
    s_legacy = Solver()
    s_legacy.add(onset >= 0)  # valid onset (sentinel is -1.0)
    s_legacy.add(Not(onset > 0))  # legacy check rejects it
    _expect_counterexample("legacy_analytics_onset_gt_0_drops_t0", s_legacy)

    # 5d. Fixed analytics recruitment ratio & non-negative latency (N=3 symbolic regions)
    o0, o1, o2 = Real("o0"), Real("o1"), Real("o2")
    onsets = [o0, o1, o2]
    rec = [If(o >= 0, 1, 0) for o in onsets]
    n_rec = rec[0] + rec[1] + rec[2]
    s_ratio = Solver()
    s_ratio.add(Or(o0 == -1, o0 >= 0), Or(o1 == -1, o1 >= 0), Or(o2 == -1, o2 >= 0))
    s_ratio.add(Or(n_rec < 0, n_rec > 3))
    _prove("analytics_recruitment_count_bounded_in_0_to_N", s_ratio)


# ---------------------------------------------------------------------------
# 6. Grünwald-Letnikov fractional weights sign & decay invariants
# ---------------------------------------------------------------------------
def verify_grunwald_letnikov_weights() -> None:
    beta = Real("beta")
    n_steps = 8
    w = [RealVal(1)]
    for j in range(1, n_steps):
        w.append(w[-1] * (RealVal(1) - (RealVal(1) + beta) / RealVal(j)))

    # 6a. For 0 < beta < 1: w[j] < 0 and |w[j+1]| < |w[j]| for all j >= 1
    s = Solver()
    s.add(beta > 0, beta < 1)
    violations = []
    for j in range(1, n_steps):
        violations.append(w[j] >= 0)
    for j in range(1, n_steps - 1):
        # Since w[j] < 0, |w[j+1]| < |w[j]| <=> w[j+1] > w[j]
        violations.append(w[j + 1] <= w[j])
    s.add(Or(*violations))
    _prove("gl_weights_negative_and_strictly_decaying_for_0_lt_beta_lt_1", s)

    # 6b. For beta == 1: exact first-order backward difference [1, -1, 0, 0, ...]
    s1 = Solver()
    s1.add(beta == 1)
    s1.add(Or(w[0] != 1, w[1] != -1, *[w[j] != 0 for j in range(2, n_steps)]))
    _prove("gl_weights_exact_first_order_difference_at_beta_1", s1)


def main() -> int:
    verify_time_grid_and_downsampling()
    verify_ring_buffer_safety()
    verify_connectivity_invariants()
    verify_clamping_and_ev_mapping()
    verify_epileptor_and_onset_monotonicity()
    verify_grunwald_letnikov_weights()
    print("\nALL FORMAL INVARIANTS VERIFIED SUCCESSFULLY.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
