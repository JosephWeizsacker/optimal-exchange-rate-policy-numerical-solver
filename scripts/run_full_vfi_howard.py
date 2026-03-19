"""Full production VFI run with Numba Howard acceleration.

Supports both default and strict Howard schedules via --strict flag.
"""

from __future__ import annotations

import argparse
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

from dpsaddlen.gridsn.stategridsn import build_state_grids
from dpsaddlen.gridsn.shocksn import build_shock_grids
from dpsaddlen.modeln.paramsn import ParamsN
from dpsaddlen.numericsn.precomputeinterpn import build_ze_precompute
from dpsaddlen.solversn.vfi_n_howard import vfi_n_howard

from scripts._shared import ensure_dir


# ---------------------------------------------------------------------------
# Strict Howard schedule override
# ---------------------------------------------------------------------------

def _resolve_howard_steps_strict(diff: float, howard_steps: int, howard_dynamic: bool) -> int:
    """Stricter dynamic schedule - earlier cutoffs, fewer evaluation steps."""
    if not howard_dynamic:
        return howard_steps
    if diff > 5e-3:  # 0.005 - much earlier than 0.01
        return 0
    if diff > 5e-5:  # 0.00005 - earlier than 0.0001
        return 5  # Fewer steps than 10
    return 15  # Fewer steps than 30


# ---------------------------------------------------------------------------
# Artifacts
# ---------------------------------------------------------------------------

def save_artifacts(
    out_dir: Path,
    V_final: np.ndarray,
    policies_idx,
    history: list,
    params: ParamsN,
    state_grids,
    shock_grids,
    runtime: float,
    iterations: int,
    final_diff: float,
    howard_steps: int,
    howard_dynamic: bool,
    *,
    strict: bool,
) -> None:
    """Save all VFI output artifacts."""
    ensure_dir(out_dir)

    np.save(out_dir / "V_final.npy", V_final)
    np.save(out_dir / "history.npy", np.array(history))

    np.save(out_dir / "policy_ibprime.npy", policies_idx.ibp)
    np.save(out_dir / "policy_isig2.npy", policies_idx.isig2)
    np.save(out_dir / "policy_idprime.npy", policies_idx.idp)
    np.save(out_dir / "policy_ilamprime.npy", policies_idx.ilp)

    # Save grid arrays and grids.json
    grid_arrays = {
        "b": state_grids.b,
        "d": state_grids.d,
        "lam": state_grids.lam,
        "ze": state_grids.ze,
        "n": shock_grids.n,
        "q": shock_grids.q,
    }
    for name, arr in grid_arrays.items():
        np.save(out_dir / f"grid_{name}.npy", arr)

    Nb, Nd, Nlam, Nze, Nn, Nq = V_final.shape
    axis_order = ["b", "d", "lam", "ze", "n", "q"]
    grids_info = {
        "axis_order": axis_order,
        "lengths": {
            "b": int(Nb),
            "d": int(Nd),
            "lam": int(Nlam),
            "ze": int(Nze),
            "n": int(Nn),
            "q": int(Nq),
        },
        "ranges": {
            "b": [float(grid_arrays["b"].min()), float(grid_arrays["b"].max())],
            "d": [float(grid_arrays["d"].min()), float(grid_arrays["d"].max())],
            "lam": [float(grid_arrays["lam"].min()), float(grid_arrays["lam"].max())],
            "ze": [float(grid_arrays["ze"].min()), float(grid_arrays["ze"].max())],
            "n": [float(grid_arrays["n"].min()), float(grid_arrays["n"].max())],
            "q": [float(grid_arrays["q"].min()), float(grid_arrays["q"].max())],
        },
    }
    with open(out_dir / "grids.json", "w") as f:
        json.dump(grids_info, f, indent=2)

    if strict:
        variant = "strict_schedule"
        schedule_note = "Strict: diff > 5e-3 → 0, diff > 5e-5 → 5, else → 15 steps"
    else:
        variant = "default_schedule"
        schedule_note = "Default dynamic schedule"

    meta = {
        "timestamp": datetime.now().isoformat(),
        "variant": variant,
        "grid_sizes": {
            "b": int(Nb),
            "d": int(Nd),
            "lam": int(Nlam),
            "ze": int(Nze),
            "n": int(Nn),
            "q": int(Nq),
            "sig2": int(state_grids.sig2.size),
        },
        "grids": grids_info,
        "parameters": {
            "beta": float(params.beta),
            "gamma": float(params.gamma),
            "omega": float(params.omega),
            "kappa": float(params.kappa),
            "sigma_n": float(params.sigma_n),
            "sigma_q": float(params.sigma_q),
            "rho_n": float(params.rho_n),
            "rho_q": float(params.rho_q),
            "sig2_min": float(params.sig2_min),
            "sig2_max": float(params.sig2_max),
            "sig2_size": int(params.sig2_size),
            "sig2_grid_min": float(state_grids.sig2.min()),
        },
        "howard": {
            "steps": int(howard_steps),
            "dynamic": bool(howard_dynamic),
            "schedule_note": schedule_note,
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
    policies_idx,
    history: list,
    state_grids,
    shock_grids,
    *,
    strict: bool,
) -> None:
    """Generate diagnostic plots."""
    ensure_dir(out_dir / "plots")

    schedule_label = "Strict Schedule" if strict else "Howard"

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.semilogy(range(1, len(history) + 1), history, marker="o", markersize=3)
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Max |V_new - V_old| (log scale)")
    ax.set_title(f"VFI Convergence ({schedule_label})")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "plots" / "convergence.png", dpi=150)
    plt.close(fig)

    Nb, Nd, Nlam, Nze, Nn, Nq = V_final.shape
    ib_mid = Nb // 2
    idd_mid = Nd // 2
    ilam_mid = Nlam // 2
    ize_mid = Nze // 2
    i_n_mid = Nn // 2
    i_q_mid = Nq // 2

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))

    ax = axes[0, 0]
    v_slice = V_final[:, idd_mid, ilam_mid, ize_mid, i_n_mid, i_q_mid]
    ax.plot(state_grids.b, v_slice, marker="o", markersize=4)
    ax.set_xlabel("b (net foreign assets)")
    ax.set_ylabel("V")
    ax.set_title("Value Function vs b")
    ax.grid(True, alpha=0.3)

    ax = axes[0, 1]
    v_slice = V_final[ib_mid, idd_mid, ilam_mid, :, i_n_mid, i_q_mid]
    ax.plot(state_grids.ze, v_slice, marker="o", markersize=4)
    ax.set_xlabel("ze (risk expectations)")
    ax.set_ylabel("V")
    ax.set_title("Value Function vs ze")
    ax.grid(True, alpha=0.3)

    ax = axes[1, 0]
    v_slice = V_final[ib_mid, :, ilam_mid, ize_mid, i_n_mid, i_q_mid]
    ax.plot(state_grids.d, v_slice, marker="o", markersize=4)
    ax.set_xlabel("d (transformed policy)")
    ax.set_ylabel("V")
    ax.set_title("Value Function vs d")
    ax.grid(True, alpha=0.3)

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

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))

    ax = axes[0, 0]
    bprime_vals = []
    for ib in range(Nb):
        idx = (ib, idd_mid, ilam_mid, ize_mid, i_n_mid, i_q_mid)
        bprime_vals.append(state_grids.b[int(policies_idx.ibp[idx])])
    ax.plot(state_grids.b, bprime_vals, marker="o", markersize=4, label="b'")
    ax.plot(state_grids.b, state_grids.b, "k--", alpha=0.3, label="45°")
    ax.set_xlabel("b")
    ax.set_ylabel("b' (policy)")
    ax.set_title("Policy b' vs b")
    ax.legend()
    ax.grid(True, alpha=0.3)

    ax = axes[0, 1]
    sig2_vals = []
    for i_n in range(Nn):
        idx = (ib_mid, idd_mid, ilam_mid, ize_mid, i_n, i_q_mid)
        sig2_vals.append(state_grids.sig2[int(policies_idx.isig2[idx])])
    ax.plot(shock_grids.n, sig2_vals, marker="o", markersize=4)
    ax.set_xlabel("n (shock)")
    ax.set_ylabel("σ² (policy)")
    ax.set_title("Policy σ² vs n")
    ax.grid(True, alpha=0.3)

    ax = axes[1, 0]
    dprime_vals = []
    for ize in range(Nze):
        idx = (ib_mid, idd_mid, ilam_mid, ize, i_n_mid, i_q_mid)
        dprime_vals.append(state_grids.d[int(policies_idx.idp[idx])])
    ax.plot(state_grids.ze, dprime_vals, marker="o", markersize=4)
    ax.set_xlabel("ze (risk expectations)")
    ax.set_ylabel("d' (policy)")
    ax.set_title("Policy d' vs ze")
    ax.grid(True, alpha=0.3)

    ax = axes[1, 1]
    lamprime_vals = []
    for ize in range(Nze):
        idx = (ib_mid, idd_mid, ilam_mid, ize, i_n_mid, i_q_mid)
        lamprime_vals.append(state_grids.lam[int(policies_idx.ilp[idx])])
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
    policies_idx,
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

    rows = []
    rows.append("b,V,bprime,sig2,dprime,lamprime")
    for ib in range(Nb):
        idx = (ib, idd_mid, ilam_mid, ize_mid, i_n_mid, i_q_mid)
        v = V_final[idx]
        rows.append(
            f"{state_grids.b[ib]:.6f},{v:.6f},"
            f"{state_grids.b[int(policies_idx.ibp[idx])]:.6f},"
            f"{state_grids.sig2[int(policies_idx.isig2[idx])]:.6f},"
            f"{state_grids.d[int(policies_idx.idp[idx])]:.6f},"
            f"{state_grids.lam[int(policies_idx.ilp[idx])]:.6f}"
        )
    with open(out_dir / "csv" / "slice_vs_b.csv", "w") as f:
        f.write("\n".join(rows))

    rows = []
    rows.append("ze,V,bprime,sig2,dprime,lamprime")
    for ize in range(Nze):
        idx = (ib_mid, idd_mid, ilam_mid, ize, i_n_mid, i_q_mid)
        v = V_final[idx]
        rows.append(
            f"{state_grids.ze[ize]:.6f},{v:.6f},"
            f"{state_grids.b[int(policies_idx.ibp[idx])]:.6f},"
            f"{state_grids.sig2[int(policies_idx.isig2[idx])]:.6f},"
            f"{state_grids.d[int(policies_idx.idp[idx])]:.6f},"
            f"{state_grids.lam[int(policies_idx.ilp[idx])]:.6f}"
        )
    with open(out_dir / "csv" / "slice_vs_ze.csv", "w") as f:
        f.write("\n".join(rows))

    print(f"CSV slices saved to: {out_dir / 'csv'}")


def main() -> None:
    """Run full production Howard VFI with Numba."""
    parser = argparse.ArgumentParser(
        description="Full production VFI run with Numba Howard acceleration.",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        default=False,
        help="Use the strict Howard schedule (tighter thresholds, fewer steps).",
    )
    args = parser.parse_args()
    strict = args.strict

    label = "STRICT SCHEDULE" if strict else "DEFAULT"
    print("=" * 70)
    print(f"FULL PRODUCTION VFI RUN (NUMBA HOWARD - {label})")
    print("=" * 70)

    timestamp = datetime.now().strftime("%Y%m%dT%H%M%S")
    sub_dir = "production_vfi_howard_strict" if strict else "production_vfi_howard"
    out_dir = Path("out") / sub_dir / timestamp
    ensure_dir(out_dir)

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
        rho_n=0.9,
        rho_q=0.9,
    )

    howard_steps = 10
    howard_dynamic = True

    max_iter = 200 if strict else 300
    tol = 1e-6 if strict else 1e-5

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

    if strict:
        print("\nHoward settings (STRICT SCHEDULE):")
        print(f"  howard_steps (base) = {howard_steps}")
        print(f"  howard_dynamic = {howard_dynamic}")
        print("  Schedule: diff > 5e-3 → 0 steps")
        print("            diff > 5e-5 → 5 steps")
        print("            else        → 15 steps")
    else:
        print("\nHoward settings:")
        print(f"  howard_steps = {howard_steps}")
        print(f"  howard_dynamic = {howard_dynamic}")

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

    print("\nPrecomputing interpolation weights...")
    precomp = build_ze_precompute(state_grids, shock_grids, params)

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

    print(f"\nRunning VFI (Numba Howard{' - STRICT' if strict else ''})...")
    print(f"  max_iter: {max_iter}")
    print(f"  tol: {tol}")
    print()

    start_time = time.perf_counter()
    V_final, policies_idx, history = vfi_n_howard(
        V0,
        state_grids,
        shock_grids,
        params,
        max_iter=max_iter,
        tol=tol,
        verbose=True,
        return_history=True,
        solver="numba",
        precomp=precomp,
        howard_steps=howard_steps,
        howard_dynamic=howard_dynamic,
        schedule_fn=_resolve_howard_steps_strict if strict else None,
    )
    runtime = time.perf_counter() - start_time

    iterations = len(history)
    final_diff = history[-1] if history else 0.0

    print("\nVFI completed:")
    print(f"  Runtime: {runtime:.2f} seconds")
    print(f"  Iterations: {iterations}")
    print(f"  Final diff: {final_diff:.6e}")
    print(f"  Converged: {final_diff < 1e-6}")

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
        howard_steps,
        howard_dynamic,
        strict=strict,
    )

    print("\nGenerating plots...")
    generate_plots(
        out_dir, V_final, policies_idx, history, state_grids, shock_grids,
        strict=strict,
    )

    print("\nExporting CSV slices...")
    export_csv_slices(out_dir, V_final, policies_idx, state_grids, shock_grids)

    suffix = " (STRICT SCHEDULE)" if strict else ""
    print("\n" + "=" * 70)
    print(f"PRODUCTION HOWARD RUN COMPLETE{suffix}")
    print("=" * 70)
    print(f"\nAll outputs saved to: {out_dir}")


if __name__ == "__main__":
    main()
