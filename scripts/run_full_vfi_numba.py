"""Full production VFI run with Numba acceleration."""

from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

try:
    import numba
except ImportError:
    raise ImportError("Numba is required for this script. Install it with: pip install numba")

from scripts._shared import ensure_dir

from dpsaddlen.gridsn.stategridsn import build_state_grids
from dpsaddlen.gridsn.shocksn import build_shock_grids
from dpsaddlen.modeln.paramsn import ParamsN
from dpsaddlen.numericsn.precomputeinterpn import build_ze_precompute
from dpsaddlen.solversn.vfi_n_policy_arrays import vfi_n_policy_arrays
from dpsaddlen.solversn.policiesn import PolicyIdxN


def save_artifacts(
    out_dir: Path,
    V_final: np.ndarray,
    policies_idx: PolicyIdxN,
    history: list,
    params: ParamsN,
    state_grids,
    shock_grids,
    runtime: float,
    iterations: int,
    final_diff: float,
) -> None:
    """Save all VFI output artifacts."""
    ensure_dir(out_dir)

    np.save(out_dir / "V_final.npy", V_final)
    np.save(out_dir / "history.npy", np.array(history))

    np.save(out_dir / "policy_ibprime.npy", policies_idx.ibp)
    np.save(out_dir / "policy_isig2.npy", policies_idx.isig2)
    np.save(out_dir / "policy_idprime.npy", policies_idx.idp)
    np.save(out_dir / "policy_ilamprime.npy", policies_idx.ilp)

    # Save metadata
    meta = {
        "timestamp": datetime.now().isoformat(),
        "grid_sizes": {
            "b": int(Nb),
            "d": int(Nd),
            "lam": int(Nlam),
            "ze": int(Nze),
            "n": int(Nn),
            "q": int(Nq),
            "sig2": int(state_grids.sig2.size),
        },
        "parameters": {
            "beta": float(params.beta),
            "gamma": float(params.gamma),
            "omega": float(params.omega),
            "kappa": float(params.kappa),
            "sigma_n": float(params.sigma_n),
            "sigma_q": float(params.sigma_q),
            "rho_n": float(params.rho_n),
            "rho_q": float(params.rho_q),
        },
        "runtime_seconds": float(runtime),
        "iterations": int(iterations),
        "final_diff": float(final_diff),
        "converged": bool(final_diff < 1e-6),
    }

    with open(out_dir / "meta.json", "w") as f:
        json.dump(meta, f, indent=2)

    print(f"\nArtifacts saved to: {out_dir}")


def generate_plots(
    out_dir: Path,
    V_final: np.ndarray,
    policies_idx: PolicyIdxN,
    history: list,
    state_grids,
    shock_grids,
) -> None:
    """Generate diagnostic plots."""
    ensure_dir(out_dir / "plots")

    # Convergence plot
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.semilogy(range(1, len(history) + 1), history, marker="o", markersize=3)
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Max |V_new - V_old| (log scale)")
    ax.set_title("VFI Convergence")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "plots" / "convergence.png", dpi=150)
    plt.close(fig)

    # Midpoint indices
    Nb, Nd, Nlam, Nze, Nn, Nq = V_final.shape
    ib_mid = Nb // 2
    idd_mid = Nd // 2
    ilam_mid = Nlam // 2
    ize_mid = Nze // 2
    i_n_mid = Nn // 2
    i_q_mid = Nq // 2

    # Value function slices
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))

    # V vs b (midpoint slice)
    ax = axes[0, 0]
    v_slice = V_final[:, idd_mid, ilam_mid, ize_mid, i_n_mid, i_q_mid]
    ax.plot(state_grids.b, v_slice, marker="o", markersize=4)
    ax.set_xlabel("b (net foreign assets)")
    ax.set_ylabel("V")
    ax.set_title("Value Function vs b")
    ax.grid(True, alpha=0.3)

    # V vs ze (midpoint slice)
    ax = axes[0, 1]
    v_slice = V_final[ib_mid, idd_mid, ilam_mid, :, i_n_mid, i_q_mid]
    ax.plot(state_grids.ze, v_slice, marker="o", markersize=4)
    ax.set_xlabel("ze (risk expectations)")
    ax.set_ylabel("V")
    ax.set_title("Value Function vs ze")
    ax.grid(True, alpha=0.3)

    # V vs d (midpoint slice)
    ax = axes[1, 0]
    v_slice = V_final[ib_mid, :, ilam_mid, ize_mid, i_n_mid, i_q_mid]
    ax.plot(state_grids.d, v_slice, marker="o", markersize=4)
    ax.set_xlabel("d (transformed policy)")
    ax.set_ylabel("V")
    ax.set_title("Value Function vs d")
    ax.grid(True, alpha=0.3)

    # V vs lam (midpoint slice)
    ax = axes[1, 1]
    v_slice = V_final[ib_mid, idd_mid, :, ize_mid, i_n_mid, i_q_mid]
    ax.plot(state_grids.lam, v_slice, marker="o", markersize=4)
    ax.set_xlabel("λ (Lagrange multiplier)")
    ax.set_ylabel("V")
    ax.set_title("Value Function vs λ")
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_dir / "plots" / "value_slices.png", dpi=150)
    plt.close(fig)

    # Policy slices
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))

    # b' vs b
    ax = axes[0, 0]
    bprime_vals = state_grids.b[policies_idx.ibp[:, idd_mid, ilam_mid, ize_mid, i_n_mid, i_q_mid]]
    ax.plot(state_grids.b, bprime_vals, marker="o", markersize=4, label="b'")
    ax.plot(state_grids.b, state_grids.b, "k--", alpha=0.3, label="45°")
    ax.set_xlabel("b")
    ax.set_ylabel("b' (policy)")
    ax.set_title("Policy b' vs b")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # σ² vs n
    ax = axes[0, 1]
    sig2_vals = state_grids.sig2[policies_idx.isig2[ib_mid, idd_mid, ilam_mid, ize_mid, :, i_q_mid]]
    ax.plot(shock_grids.n, sig2_vals, marker="o", markersize=4)
    ax.set_xlabel("n (shock)")
    ax.set_ylabel("σ² (policy)")
    ax.set_title("Policy σ² vs n")
    ax.grid(True, alpha=0.3)

    # d' vs ze
    ax = axes[1, 0]
    dprime_vals = state_grids.d[policies_idx.idp[ib_mid, idd_mid, ilam_mid, :, i_n_mid, i_q_mid]]
    ax.plot(state_grids.ze, dprime_vals, marker="o", markersize=4)
    ax.set_xlabel("ze (risk expectations)")
    ax.set_ylabel("d' (policy)")
    ax.set_title("Policy d' vs ze")
    ax.grid(True, alpha=0.3)

    # λ' vs ze
    ax = axes[1, 1]
    lamprime_vals = state_grids.lam[policies_idx.ilp[ib_mid, idd_mid, ilam_mid, :, i_n_mid, i_q_mid]]
    ax.plot(state_grids.ze, lamprime_vals, marker="o", markersize=4)
    ax.set_xlabel("ze (risk expectations)")
    ax.set_ylabel("λ' (policy)")
    ax.set_title("Policy λ' vs ze")
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_dir / "plots" / "policy_slices.png", dpi=150)
    plt.close(fig)

    print(f"Plots saved to: {out_dir / 'plots'}")


def export_csv_slices(
    out_dir: Path,
    V_final: np.ndarray,
    policies_idx: PolicyIdxN,
    state_grids,
    shock_grids,
) -> None:
    """Export readable CSV slices."""
    ensure_dir(out_dir / "csv")

    Nb, Nd, Nlam, Nze, Nn, Nq = V_final.shape
    ib_mid = Nb // 2
    idd_mid = Nd // 2
    ilam_mid = Nlam // 2
    ize_mid = Nze // 2
    i_n_mid = Nn // 2
    i_q_mid = Nq // 2

    # Slice vs b
    rows = ["b,V,bprime,sig2,dprime,lamprime"]
    for ib in range(Nb):
        idx = (ib, idd_mid, ilam_mid, ize_mid, i_n_mid, i_q_mid)
        rows.append(
            f"{state_grids.b[ib]:.6f},{V_final[idx]:.6f},"
            f"{state_grids.b[policies_idx.ibp[idx]]:.6f},"
            f"{state_grids.sig2[policies_idx.isig2[idx]]:.6f},"
            f"{state_grids.d[policies_idx.idp[idx]]:.6f},"
            f"{state_grids.lam[policies_idx.ilp[idx]]:.6f}"
        )
    with open(out_dir / "csv" / "slice_vs_b.csv", "w") as f:
        f.write("\n".join(rows))

    # Slice vs ze
    rows = ["ze,V,bprime,sig2,dprime,lamprime"]
    for ize in range(Nze):
        idx = (ib_mid, idd_mid, ilam_mid, ize, i_n_mid, i_q_mid)
        rows.append(
            f"{state_grids.ze[ize]:.6f},{V_final[idx]:.6f},"
            f"{state_grids.b[policies_idx.ibp[idx]]:.6f},"
            f"{state_grids.sig2[policies_idx.isig2[idx]]:.6f},"
            f"{state_grids.d[policies_idx.idp[idx]]:.6f},"
            f"{state_grids.lam[policies_idx.ilp[idx]]:.6f}"
        )
    with open(out_dir / "csv" / "slice_vs_ze.csv", "w") as f:
        f.write("\n".join(rows))

    print(f"CSV slices saved to: {out_dir / 'csv'}")


def main() -> None:
    """Run full production VFI with Numba."""
    print("=" * 70)
    print("FULL PRODUCTION VFI RUN (NUMBA)")
    print("=" * 70)

    # Create timestamped output directory
    timestamp = datetime.now().strftime("%Y%m%dT%H%M%S")
    out_dir = Path("out") / "production_vfi" / timestamp
    ensure_dir(out_dir)

    # Define parameters
    params = ParamsN(
        b_size=11,
        d_size=11,
        lam_size=11,
        ze_size=7,
        n_size=7,
        q_size=7,
        sig2_size=7,
        beta=0.99,
        gamma=0.3,
        omega=100.0,
        kappa=1e-3,
        sigma_n=0.05,
        sigma_q=0.05,
        rho_n=0.9,  # default
        rho_q=0.9,  # default
    )

    print("\nGrid sizes:")
    print(f"  b: {params.b_size}")
    print(f"  d: {params.d_size}")
    print(f"  λ: {params.lam_size}")
    print(f"  ze: {params.ze_size}")
    print(f"  n: {params.n_size}")
    print(f"  q: {params.q_size}")
    print(f"  σ²: {params.sig2_size}")

    print("\nParameters:")
    print(f"  β = {params.beta}")
    print(f"  γ = {params.gamma}")
    print(f"  ω = {params.omega}")
    print(f"  κ = {params.kappa}")
    print(f"  σ_n = {params.sigma_n}")
    print(f"  σ_q = {params.sigma_q}")

    # Build grids
    print("\nBuilding grids...")
    state_grids = build_state_grids(params)
    shock_grids = build_shock_grids(params)

    print(f"  b: [{state_grids.b[0]:.2f}, {state_grids.b[-1]:.2f}]")
    print(f"  d: [{state_grids.d[0]:.2f}, {state_grids.d[-1]:.2f}]")
    print(f"  λ: [{state_grids.lam[0]:.2f}, {state_grids.lam[-1]:.2f}]")
    print(f"  ze: [{state_grids.ze[0]:.2f}, {state_grids.ze[-1]:.2f}]")
    print(f"  σ²: [{state_grids.sig2[0]:.5f}, {state_grids.sig2[-1]:.5f}]")
    print(f"  n: [{shock_grids.n[0]:.2f}, {shock_grids.n[-1]:.2f}]")
    print(f"  q: [{shock_grids.q[0]:.2f}, {shock_grids.q[-1]:.2f}]")

    # Precompute interpolation weights
    print("\nPrecomputing interpolation weights...")
    precomp = build_ze_precompute(state_grids, shock_grids, params)

    # Initialize value function
    print("\nInitializing value function...")
    V0 = np.zeros(
        (
            state_grids.b.size,
            state_grids.d.size,
            state_grids.lam.size,
            state_grids.ze.size,
            shock_grids.n.size,
            shock_grids.q.size,
        ),
        dtype=np.float64,
    )

    # Run VFI
    print("\nRunning VFI (Numba)...")
    print(f"  max_iter: 500")
    print(f"  tol: 1e-6")
    print()

    start_time = time.perf_counter()
    V_final, policies_idx, history = vfi_n_policy_arrays(
        V0,
        state_grids,
        shock_grids,
        params,
        max_iter=500,
        tol=1e-6,
        verbose=True,
        return_history=True,
        solver="numba",
        precomp=precomp,
    )
    runtime = time.perf_counter() - start_time

    iterations = len(history)
    final_diff = history[-1] if history else 0.0

    print(f"\nVFI completed:")
    print(f"  Runtime: {runtime:.2f} seconds")
    print(f"  Iterations: {iterations}")
    print(f"  Final diff: {final_diff:.6e}")
    print(f"  Converged: {final_diff < 1e-6}")

    # Save artifacts
    print("\nSaving artifacts...")
    save_artifacts(
        out_dir,
        V_final,
        policies_idx,
        history,
        params,
        state_grids,
        shock_grids,
        runtime,
        iterations,
        final_diff,
    )

    # Generate plots
    print("\nGenerating plots...")
    generate_plots(out_dir, V_final, policies_idx, history, state_grids, shock_grids)

    # Export CSV slices
    print("\nExporting CSV slices...")
    export_csv_slices(out_dir, V_final, policies_idx, state_grids, shock_grids)

    print("\n" + "=" * 70)
    print("PRODUCTION RUN COMPLETE")
    print("=" * 70)
    print(f"\nAll outputs saved to: {out_dir}")


if __name__ == "__main__":
    main()
