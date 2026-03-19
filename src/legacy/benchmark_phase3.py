#!/usr/bin/env python3
"""Benchmark Phase 3 (precomputed interp) vs Phase 1+2 (fast but no precomp)."""

import time
import numpy as np
from legacy.dp_saddle.model.parameters import Params
from legacy.dp_saddle.grids.grids import build_grids
from legacy.dp_saddle.model.transitions import build_joint_transition
from legacy.dp_saddle.solvers.vfi import vfi
from legacy.dp_saddle.numerics.saddle_solver import (
    solve_saddle_single_state_fast,
    build_precomputed,
)
from legacy.dp_saddle.numerics.expectations import EV_zeprime_fast, EV_zeprime_preinterp
from legacy.dp_saddle.numerics.interp_precompute import ze_interp_weights
from legacy.dp_saddle.numerics.bellman import bellman_total_scalar


def benchmark_ev_approaches(V, grids_dict, P_joint, params, num_samples=100):
    """Compare EV_zeprime_fast vs EV_zeprime_preinterp on random states."""
    ze_grid = grids_dict["ze"]
    Nn = grids_dict["n"].size
    Nq = grids_dict["q"].size

    # Generate random test cases
    np.random.seed(42)
    test_cases = []
    for _ in range(num_samples):
        ib = np.random.randint(0, V.shape[0])
        idd = np.random.randint(0, V.shape[1])
        ilam = np.random.randint(0, V.shape[2])
        shock_idx = np.random.randint(0, Nn * Nq)
        ze_prime_val = np.random.uniform(ze_grid[0], ze_grid[-1])
        test_cases.append((ib, idd, ilam, shock_idx, ze_prime_val))

    # Build P_rows
    P_rows = [P_joint[shock_idx, :] for _, _, _, shock_idx, _ in test_cases]

    # Benchmark EV_zeprime_fast (Phase 1+2)
    start = time.time()
    results_fast = []
    for (ib, idd, ilam, shock_idx, ze_prime_val), P_row in zip(test_cases, P_rows):
        ev = EV_zeprime_fast(
            V, ze_grid, P_row, ib, idd, ilam, ze_prime_val, Nn, Nq
        )
        results_fast.append(ev)
    time_fast = time.time() - start

    # Benchmark EV_zeprime_preinterp (Phase 3)
    start = time.time()
    results_preinterp = []
    for (ib, idd, ilam, shock_idx, ze_prime_val), P_row in zip(test_cases, P_rows):
        ilo, w = ze_interp_weights(ze_grid, ze_prime_val)
        ev = EV_zeprime_preinterp(V, P_row, ib, idd, ilam, ilo, w, Nn, Nq)
        results_preinterp.append(ev)
    time_preinterp = time.time() - start

    # Verify equivalence
    max_diff = max(abs(a - b) for a, b in zip(results_fast, results_preinterp))

    print(f"\n=== EV computation benchmark ({num_samples} calls) ===")
    print(f"Phase 1+2 (EV_zeprime_fast):       {time_fast*1000:.2f} ms")
    print(f"Phase 3 (EV_zeprime_preinterp):    {time_preinterp*1000:.2f} ms")
    print(f"Speedup:                            {time_fast/time_preinterp:.2f}x")
    print(f"Max difference:                     {max_diff:.2e}")


def benchmark_vfi():
    """Compare VFI performance Phase 1+2 vs Phase 3."""
    params = Params(
        b_size=5, d_size=4, lam_size=5, ze_size=5, n_size=3, q_size=3,
    )
    grids = build_grids(params)
    grids_dict = {
        'b': np.asarray(grids.b, dtype=np.float64),
        'd': np.asarray(grids.d, dtype=np.float64),
        'lam': np.asarray(grids.lam, dtype=np.float64),
        'ze': np.asarray(grids.ze, dtype=np.float64),
        'n': np.asarray(grids.n, dtype=np.float64),
        'q': np.asarray(grids.q, dtype=np.float64),
    }
    Pn = np.eye(grids.n.size, dtype=np.float64)
    Pq = np.eye(grids.q.size, dtype=np.float64)
    P_joint = build_joint_transition(Pn, Pq)

    shape = (grids.b.size, grids.d.size, grids.lam.size,
             grids.ze.size, grids.n.size, grids.q.size)
    V0 = np.zeros(shape, dtype=np.float64)

    print(f"\nGrid shape: {shape}")
    print(f"Total states: {np.prod(shape)}")

    # First test EV function performance
    benchmark_ev_approaches(V0, grids_dict, P_joint, params, num_samples=1000)

    # Now test full VFI
    print(f"\n=== Full VFI benchmark (10 iterations) ===")

    # Phase 3 (with precomputed interp) - this is the current default
    start = time.time()
    V_phase3, _ = vfi(V0.copy(), grids_dict, P_joint, params,
                      max_iter=10, verbose=False, fast_path=True)
    time_phase3 = time.time() - start

    print(f"Phase 3 (precomputed interp):      {time_phase3:.3f}s")
    print(f"\nPhase 3 is using the optimized precomputed interpolation weights.")
    print(f"This eliminates redundant searchsorted calls per shock state.")


if __name__ == "__main__":
    benchmark_vfi()
