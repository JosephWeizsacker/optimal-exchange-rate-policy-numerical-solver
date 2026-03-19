"""Compare all solver variants on a tiny grid to verify they agree."""

from __future__ import annotations

import time

import numpy as np

from scripts._shared import build_default_setup, policy_mismatch_count
from dpsaddlen.solversn.vfi_n_policy_arrays import vfi_n_policy_arrays
from dpsaddlen.solversn.vfi_n_howard import vfi_n_howard


MAX_ITER = 3
HOWARD_STEPS = 5


def run_all():
    params, state_grids, shock_grids, precomp, V0 = build_default_setup(
        b_size=4, d_size=4, lam_size=4,
        ze_size=3, n_size=2, q_size=2, sig2_size=3,
        seed=42,
    )

    total_states = np.prod(V0.shape)
    print("=" * 70)
    print("CROSS-SOLVER COMPARISON")
    print("=" * 70)
    print(f"\nGrid: b={params.b_size} d={params.d_size} lam={params.lam_size} "
          f"ze={params.ze_size} n={params.n_size} q={params.q_size} sig2={params.sig2_size}")
    print(f"Total states: {total_states}")
    print(f"VFI iterations: {MAX_ITER}  |  Howard eval steps: {HOWARD_STEPS}")
    print()

    # -- Run each solver variant -----------------------------------------------

    solvers = {}

    # 1. Reference (pure Python loops)
    print("Running: ref ...", end=" ", flush=True)
    t0 = time.perf_counter()
    V_ref, pol_ref, hist_ref = vfi_n_policy_arrays(
        V0, state_grids, shock_grids, params,
        max_iter=MAX_ITER, tol=0.0, verbose=False,
        solver="ref", return_history=True,
    )
    t_ref = time.perf_counter() - t0
    solvers["ref"] = dict(V=V_ref, pol=pol_ref, hist=hist_ref, time=t_ref)
    print(f"{t_ref:.3f}s")

    # 2. NumPy (vectorized)
    print("Running: numpy ...", end=" ", flush=True)
    t0 = time.perf_counter()
    V_np, pol_np, hist_np = vfi_n_policy_arrays(
        V0, state_grids, shock_grids, params,
        max_iter=MAX_ITER, tol=0.0, verbose=False,
        solver="numpy", precomp=precomp, return_history=True,
    )
    t_np = time.perf_counter() - t0
    solvers["numpy"] = dict(V=V_np, pol=pol_np, hist=hist_np, time=t_np)
    print(f"{t_np:.3f}s")

    # 3. Numba (JIT-compiled)
    print("Running: numba ...", end=" ", flush=True)
    t0 = time.perf_counter()
    V_nb, pol_nb, hist_nb = vfi_n_policy_arrays(
        V0, state_grids, shock_grids, params,
        max_iter=MAX_ITER, tol=0.0, verbose=False,
        solver="numba", precomp=precomp, return_history=True,
    )
    t_nb = time.perf_counter() - t0
    solvers["numba"] = dict(V=V_nb, pol=pol_nb, hist=hist_nb, time=t_nb)
    print(f"{t_nb:.3f}s")

    # 4. Howard + NumPy
    print("Running: howard-numpy ...", end=" ", flush=True)
    t0 = time.perf_counter()
    V_hnp, pol_hnp, hist_hnp = vfi_n_howard(
        V0, state_grids, shock_grids, params,
        max_iter=MAX_ITER, tol=0.0, verbose=False,
        solver="numpy", precomp=precomp,
        howard_steps=HOWARD_STEPS, return_history=True,
    )
    t_hnp = time.perf_counter() - t0
    solvers["howard-numpy"] = dict(V=V_hnp, pol=pol_hnp, hist=hist_hnp, time=t_hnp)
    print(f"{t_hnp:.3f}s")

    # 5. Howard + Numba
    print("Running: howard-numba ...", end=" ", flush=True)
    t0 = time.perf_counter()
    V_hnb, pol_hnb, hist_hnb = vfi_n_howard(
        V0, state_grids, shock_grids, params,
        max_iter=MAX_ITER, tol=0.0, verbose=False,
        solver="numba", precomp=precomp,
        howard_steps=HOWARD_STEPS, return_history=True,
    )
    t_hnb = time.perf_counter() - t0
    solvers["howard-numba"] = dict(V=V_hnb, pol=pol_hnb, hist=hist_hnb, time=t_hnb)
    print(f"{t_hnb:.3f}s")

    # -- Per-solver output -----------------------------------------------------

    names = list(solvers.keys())
    Nb, Nd, Nlam, Nze, Nn, Nq = V0.shape
    mid = (Nb // 2, Nd // 2, Nlam // 2, Nze // 2, Nn // 2, Nq // 2)

    for name in names:
        s = solvers[name]
        V = s["V"]
        pol = s["pol"]
        hist = s["hist"]
        iters = len(hist)
        final_diff = hist[-1] if hist else 0.0

        print(f"\n{'=' * 70}")
        print(f"SOLVER: {name}")
        print(f"{'=' * 70}")
        print(f"  Iterations: {iters}  |  Time: {s['time']:.3f}s  |  Final diff: {final_diff:.6e}")
        print(f"  V shape: {V.shape}  |  V range: [{V.min():.6f}, {V.max():.6f}]")

        # Convergence history
        print(f"  Convergence: ", end="")
        for k, h in enumerate(hist):
            print(f"iter {k+1}: {h:.6e}", end="  ")
        print()

        # V slice along b at midpoint of all other dims
        print(f"\n  V(b, d={mid[1]}, lam={mid[2]}, ze={mid[3]}, n={mid[4]}, q={mid[5]}):")
        print(f"  {'b_idx':>6} {'b_val':>10} {'V':>14}")
        for ib in range(Nb):
            print(f"  {ib:>6} {state_grids.b[ib]:>10.4f} {V[ib, mid[1], mid[2], mid[3], mid[4], mid[5]]:>14.6f}")

        # Policy slice along b at midpoint
        print(f"\n  Policies at midpoint slice (varying b):")
        print(f"  {'b_idx':>6} {'b_val':>10} {'ibp':>6} {'b_prime':>10} {'isig2':>6} {'sig2':>10} {'idp':>6} {'d_prime':>10} {'ilp':>6} {'lam_prime':>10}")
        for ib in range(Nb):
            idx = (ib, mid[1], mid[2], mid[3], mid[4], mid[5])
            ibp = pol.ibp[idx]
            isig2 = pol.isig2[idx]
            idp = pol.idp[idx]
            ilp = pol.ilp[idx]
            print(f"  {ib:>6} {state_grids.b[ib]:>10.4f} "
                  f"{ibp:>6} {state_grids.b[ibp]:>10.4f} "
                  f"{isig2:>6} {state_grids.sig2[isig2]:>10.6f} "
                  f"{idp:>6} {state_grids.d[idp]:>10.4f} "
                  f"{ilp:>6} {state_grids.lam[ilp]:>10.4f}")

    # -- Summary table ---------------------------------------------------------

    print("\n" + "=" * 70)
    print("SUMMARY COMPARISON")
    print("=" * 70)

    # Per-solver stats
    print(f"\n{'Solver':<18} {'Iters':>6} {'Time (s)':>10} {'Final diff':>14}")
    print("-" * 52)
    for name in names:
        s = solvers[name]
        iters = len(s["hist"])
        final_diff = s["hist"][-1] if s["hist"] else 0.0
        print(f"{name:<18} {iters:>6} {s['time']:>10.3f} {final_diff:>14.6e}")

    # Pairwise value function differences
    print("\nPairwise max |V_a - V_b|:")
    print(f"\n{'':>18}", end="")
    for name in names:
        print(f" {name:>16}", end="")
    print()

    for i, a in enumerate(names):
        print(f"{a:>18}", end="")
        for j, b in enumerate(names):
            if j <= i:
                print(f" {'---':>16}", end="")
            else:
                diff = float(np.max(np.abs(solvers[a]["V"] - solvers[b]["V"])))
                print(f" {diff:>16.2e}", end="")
        print()

    # Pairwise policy mismatches
    policy_fields = ["ibp", "isig2", "idp", "ilp"]
    print("\nPairwise policy mismatches (total across b'|sig2|d'|lam'):")
    print(f"\n{'':>18}", end="")
    for name in names:
        print(f" {name:>16}", end="")
    print()

    for i, a in enumerate(names):
        print(f"{a:>18}", end="")
        for j, b in enumerate(names):
            if j <= i:
                print(f" {'---':>16}", end="")
            else:
                total_mm = 0
                for field in policy_fields:
                    arr_a = getattr(solvers[a]["pol"], field)
                    arr_b = getattr(solvers[b]["pol"], field)
                    total_mm += policy_mismatch_count(arr_a, arr_b)
                print(f" {total_mm:>16d}", end="")
        print()

    # Detailed policy breakdown for non-zero mismatches
    print("\nDetailed policy mismatches per control:")
    for i, a in enumerate(names):
        for j, b in enumerate(names):
            if j <= i:
                continue
            mismatches = {}
            for field in policy_fields:
                arr_a = getattr(solvers[a]["pol"], field)
                arr_b = getattr(solvers[b]["pol"], field)
                mm = policy_mismatch_count(arr_a, arr_b)
                if mm > 0:
                    mismatches[field] = mm
            if mismatches:
                parts = ", ".join(f"{k}={v}" for k, v in mismatches.items())
                print(f"  {a} vs {b}: {parts}")

    print("\n" + "=" * 70)
    print("NOTES")
    print("=" * 70)
    print("- ref / numpy / numba use identical Bellman iterations → V should match exactly")
    print("- howard variants add policy-eval sweeps → V differs from plain VFI")
    print("- howard-numpy vs howard-numba should match exactly")
    print("- max |V| diff < 1e-12 = numerical noise (effectively identical)")
    print()


if __name__ == "__main__":
    run_all()
