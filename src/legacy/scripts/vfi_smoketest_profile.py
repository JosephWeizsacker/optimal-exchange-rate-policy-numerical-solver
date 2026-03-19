"""
VFI smoke-test with profiling and diagnostic plots.

Constructs coarse grids (same boundaries as the canonical calibration),
runs a short VFI, generates diagnostic plots, and profiles the run.

Usage:
    python -m scripts.vfi_smoketest_profile
    python -m scripts.vfi_smoketest_profile --max-iter 20 --tol 1e-5
"""
from __future__ import annotations

import cProfile
import io
import json
import os
import pstats
import sys
from datetime import datetime, timezone
from pathlib import Path

# Force non-interactive backend before any matplotlib import
os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from legacy.dp_saddle.model.parameters import Params
from legacy.dp_saddle.model.transitions import tauchen_fixed_grid, build_joint_transition
from legacy.dp_saddle.solvers.vfi import vfi

# ═══════════════════════════════════════════════════════════════════════════════
# Helpers
# ═══════════════════════════════════════════════════════════════════════════════

def _c64(a: np.ndarray) -> np.ndarray:
    return np.asarray(a, dtype=np.float64, order="C")


def _ensure(p: Path) -> Path:
    p.mkdir(parents=True, exist_ok=True)
    return p


def _policy_arrays(policies: dict, shape: tuple[int, ...]) -> dict[str, np.ndarray]:
    """Convert dict-of-dicts policies to dense 6-D arrays."""
    if not policies:
        return {}
    example = next(iter(policies.values()))
    if not isinstance(example, dict):
        return {}
    arrays: dict[str, np.ndarray] = {}
    for key in example:
        arrays[key] = np.full(shape, np.nan, dtype=np.float64)
    for idx, pol in policies.items():
        for key, arr in arrays.items():
            if key in pol:
                arr[idx] = pol[key]
    return arrays


# ═══════════════════════════════════════════════════════════════════════════════
# Grid + transition construction
# ═══════════════════════════════════════════════════════════════════════════════

def build_smoketest_setup(params: Params):
    """
    Build coarse grids and proper Tauchen transition matrices.

    Returns (grids_dict, P_joint, sizes_dict).
    """
    b_grid   = np.linspace(params.b_min,   params.b_max,   params.b_size,   dtype=np.float64)
    d_grid   = np.linspace(params.d_min,   params.d_max,   params.d_size,   dtype=np.float64)
    lam_grid = np.linspace(params.lam_min, params.lam_max, params.lam_size, dtype=np.float64)
    ze_grid  = np.linspace(params.ze_min,  params.ze_max,  params.ze_size,  dtype=np.float64)
    n_grid   = np.linspace(-2.0 * params.sigma_n, 2.0 * params.sigma_n, params.n_size, dtype=np.float64)
    q_grid   = np.linspace(-2.0 * params.sigma_q, 2.0 * params.sigma_q, params.q_size, dtype=np.float64)

    grids_dict = {
        "b":   _c64(b_grid),
        "d":   _c64(d_grid),
        "lam": _c64(lam_grid),
        "ze":  _c64(ze_grid),
        "n":   _c64(n_grid),
        "q":   _c64(q_grid),
    }

    # Tauchen transition matrices using the model's rho and sigma
    Pn = tauchen_fixed_grid(n_grid, rho=params.rho_n, sigma_eps=params.sigma_n)
    Pq = tauchen_fixed_grid(q_grid, rho=params.rho_q, sigma_eps=params.sigma_q)
    P_joint = _c64(build_joint_transition(Pn, Pq))

    sizes = {
        "Nb": b_grid.size, "Nd": d_grid.size, "Nlam": lam_grid.size,
        "Nze": ze_grid.size, "Nn": n_grid.size, "Nq": q_grid.size,
    }
    return grids_dict, P_joint, sizes


# ═══════════════════════════════════════════════════════════════════════════════
# Plotting
# ═══════════════════════════════════════════════════════════════════════════════

def _midpoint(n: int) -> int:
    return n // 2


def plot_V_vs_b(V, grids, sizes, plots_dir: Path):
    """Plot 1: V(b) for at least two shock states."""
    b = grids["b"]
    id0 = _midpoint(sizes["Nd"])
    il0 = _midpoint(sizes["Nlam"])
    iz0 = _midpoint(sizes["Nze"])
    Nn, Nq = sizes["Nn"], sizes["Nq"]

    fig, ax = plt.subplots(figsize=(7, 4.5))
    shocks_to_plot = [0, Nn * Nq - 1]
    if Nn * Nq > 2:
        shocks_to_plot.insert(1, (Nn * Nq) // 2)

    for sidx in shocks_to_plot:
        i_n = sidx // Nq
        i_q = sidx % Nq
        y = V[:, id0, il0, iz0, i_n, i_q]
        ax.plot(b, y, marker="o", markersize=3,
                label=f"n={grids['n'][i_n]:.3f}, q={grids['q'][i_q]:.3f}")

    ax.set_title(f"V vs b  (d={grids['d'][id0]:.2f}, lam={grids['lam'][il0]:.2f}, ze={grids['ze'][iz0]:.3f})")
    ax.set_xlabel("b")
    ax.set_ylabel("V")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(plots_dir / "V_vs_b_shocks.png", dpi=150)
    plt.close(fig)


def plot_V_vs_ze(V, grids, sizes, plots_dir: Path):
    """Plot 2: V(ze) for at least two shock states."""
    ze = grids["ze"]
    ib0 = _midpoint(sizes["Nb"])
    id0 = _midpoint(sizes["Nd"])
    il0 = _midpoint(sizes["Nlam"])
    Nn, Nq = sizes["Nn"], sizes["Nq"]

    fig, ax = plt.subplots(figsize=(7, 4.5))
    shocks_to_plot = [0, Nn * Nq - 1]
    if Nn * Nq > 2:
        shocks_to_plot.insert(1, (Nn * Nq) // 2)

    for sidx in shocks_to_plot:
        i_n = sidx // Nq
        i_q = sidx % Nq
        y = V[ib0, id0, il0, :, i_n, i_q]
        ax.plot(ze, y, marker="o", markersize=3,
                label=f"n={grids['n'][i_n]:.3f}, q={grids['q'][i_q]:.3f}")

    ax.set_title(f"V vs ze  (b={grids['b'][ib0]:.2f}, d={grids['d'][id0]:.2f}, lam={grids['lam'][il0]:.2f})")
    ax.set_xlabel("ze")
    ax.set_ylabel("V")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(plots_dir / "V_vs_ze_shocks.png", dpi=150)
    plt.close(fig)


def plot_policy_vs_b(policy_arrays, grids, sizes, plots_dir: Path):
    """Plot 3: b'(b) and sig2(b) overlay across shocks."""
    b = grids["b"]
    id0 = _midpoint(sizes["Nd"])
    il0 = _midpoint(sizes["Nlam"])
    iz0 = _midpoint(sizes["Nze"])
    Nn, Nq = sizes["Nn"], sizes["Nq"]

    shocks_to_plot = [0, Nn * Nq - 1]
    if Nn * Nq > 2:
        shocks_to_plot.insert(1, (Nn * Nq) // 2)

    for key, ylabel in [("bprime", "b'"), ("sig2", "sig2")]:
        if key not in policy_arrays:
            continue
        arr = policy_arrays[key]
        fig, ax = plt.subplots(figsize=(7, 4.5))
        for sidx in shocks_to_plot:
            i_n = sidx // Nq
            i_q = sidx % Nq
            y = arr[:, id0, il0, iz0, i_n, i_q]
            ax.plot(b, y, marker="o", markersize=3,
                    label=f"n={grids['n'][i_n]:.3f}, q={grids['q'][i_q]:.3f}")
        ax.set_title(f"{ylabel}(b)  (d={grids['d'][id0]:.2f}, lam={grids['lam'][il0]:.2f}, ze={grids['ze'][iz0]:.3f})")
        ax.set_xlabel("b")
        ax.set_ylabel(ylabel)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(plots_dir / f"policy_{key}_vs_b_shocks.png", dpi=150)
        plt.close(fig)


def plot_heatmaps_b_ze(V, policy_arrays, grids, sizes, plots_dir: Path):
    """Plot 4: Heatmaps over (b, ze) at fixed (d_mid, lam_mid, shock=0)."""
    b = grids["b"]
    ze = grids["ze"]
    id0 = _midpoint(sizes["Nd"])
    il0 = _midpoint(sizes["Nlam"])

    shock_idx = 0
    i_n = shock_idx // sizes["Nq"]
    i_q = shock_idx % sizes["Nq"]

    title_suffix = (
        f"d={grids['d'][id0]:.2f}, lam={grids['lam'][il0]:.2f}, "
        f"n={grids['n'][i_n]:.3f}, q={grids['q'][i_q]:.3f}"
    )

    for key, cbar_label in [("bprime", "b'"), ("sig2", "sig2")]:
        if key not in policy_arrays:
            continue
        arr = policy_arrays[key]
        # shape: arr[:, id0, il0, :, i_n, i_q] -> (Nb, Nze)
        data = arr[:, id0, il0, :, i_n, i_q]

        fig, ax = plt.subplots(figsize=(7, 5))
        im = ax.imshow(
            data.T, origin="lower", aspect="auto",
            extent=[b[0], b[-1], ze[0], ze[-1]],
            interpolation="nearest",
        )
        ax.set_title(f"{cbar_label}(b, ze)  ({title_suffix})")
        ax.set_xlabel("b")
        ax.set_ylabel("ze")
        fig.colorbar(im, ax=ax, shrink=0.8, label=cbar_label)
        fig.tight_layout()
        fig.savefig(plots_dir / f"heatmap_{key}_b_ze.png", dpi=150)
        plt.close(fig)


def plot_convergence(history, plots_dir: Path):
    """Plot 5: sup-norm convergence per iteration."""
    if not history:
        return
    fig, ax = plt.subplots(figsize=(7, 4.5))
    iters = list(range(1, len(history) + 1))
    ax.semilogy(iters, history, marker="o", markersize=4)
    ax.set_title("VFI convergence: sup-norm ||V_{k+1} - V_k||")
    ax.set_xlabel("Iteration")
    ax.set_ylabel("sup-norm (log scale)")
    ax.grid(True, alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(plots_dir / "convergence.png", dpi=150)
    plt.close(fig)


def plot_bprime_histogram(policy_arrays, grids, sizes, plots_dir: Path):
    """Plot 6: Histogram of selected b' index across all states."""
    if "bprime" not in policy_arrays:
        return
    bprime_arr = policy_arrays["bprime"]
    b_grid = grids["b"]

    # Map continuous bprime values to nearest grid index
    bprime_flat = bprime_arr[~np.isnan(bprime_arr)].ravel()
    indices = np.array([int(np.argmin(np.abs(b_grid - bp))) for bp in bprime_flat])

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.hist(indices, bins=np.arange(-0.5, len(b_grid) + 0.5, 1),
            edgecolor="black", alpha=0.7)
    ax.set_xticks(range(len(b_grid)))
    ax.set_xticklabels([f"{v:.2f}" for v in b_grid], rotation=45, fontsize=7)
    ax.set_title("Histogram of chosen b' grid index (all states)")
    ax.set_xlabel("b' grid value")
    ax.set_ylabel("Count")
    ax.grid(True, alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(plots_dir / "bprime_index_histogram.png", dpi=150)
    plt.close(fig)


# ═══════════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════════

def main() -> None:
    import argparse
    parser = argparse.ArgumentParser(description="VFI smoketest with profiling and diagnostic plots.")
    parser.add_argument("--max-iter", type=int, default=10, help="Max VFI iterations (default: 10)")
    parser.add_argument("--tol", type=float, default=1e-3, help="Convergence tolerance (default: 1e-3)")
    args = parser.parse_args()

    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = _ensure(Path("artifacts") / "smoketest" / ts)
    plots_dir = _ensure(out_dir / "plots")

    print(f"Output directory: {out_dir}")

    # ── Coarse grids (same boundaries as canonical) ──
    params = Params(
        b_size=5,
        d_size=5,
        lam_size=5,
        ze_size=5,
        n_size=3,
        q_size=3,
        sig2_size=5,
    )
    params.validate()

    grids, P_joint, sizes = build_smoketest_setup(params)
    Nb, Nd, Nlam, Nze, Nn, Nq = (
        sizes["Nb"], sizes["Nd"], sizes["Nlam"],
        sizes["Nze"], sizes["Nn"], sizes["Nq"],
    )
    Nshock = Nn * Nq

    V0 = _c64(np.zeros((Nb, Nd, Nlam, Nze, Nn, Nq)))

    print(f"Grid sizes:  Nb={Nb}, Nd={Nd}, Nlam={Nlam}, Nze={Nze}, Nn={Nn}, Nq={Nq}")
    print(f"Shock states: {Nshock}")
    print(f"Total state points: {Nb * Nd * Nlam * Nze * Nshock}")
    print(f"P_joint shape: {P_joint.shape}")
    print(f"sig2 grid points: {params.sig2_size}")
    print(f"VFI: max_iter={args.max_iter}, tol={args.tol}")
    print()

    # ── Sanity checks ──
    row_sums = P_joint.sum(axis=1)
    assert np.allclose(row_sums, 1.0, atol=1e-12), "P_joint rows not stochastic"
    assert not np.any(np.isnan(V0)) and not np.any(np.isinf(V0)), "V0 has NaN/inf"

    # ── Run VFI under cProfile ──
    print("=" * 60)
    print("Running VFI with cProfile ...")
    print("=" * 60)

    profiler = cProfile.Profile()
    profiler.enable()
    V_final, policies, history = vfi(
        V0, grids, P_joint, params,
        max_iter=args.max_iter, tol=args.tol,
        verbose=True, return_history=True,
    )
    profiler.disable()

    # ── Sanity check output ──
    assert not np.any(np.isnan(V_final)), "V_final contains NaN"
    assert not np.any(np.isinf(V_final)), "V_final contains inf"

    if history:
        print(f"\nFinal sup-norm: {history[-1]:.6e}")
        converged = history[-1] < args.tol
        print(f"Converged: {converged}")
    else:
        converged = False

    # ── Save profiler outputs ──
    print("\nWriting profile data ...")
    profiler.dump_stats(str(out_dir / "profile.prof"))

    buf = io.StringIO()
    ps = pstats.Stats(profiler, stream=buf).strip_dirs().sort_stats("cumulative")
    ps.print_stats(60)
    buf.write("\n" + "=" * 60 + "\n")
    buf.write("Top callers:\n")
    buf.write("=" * 60 + "\n")
    ps.print_callers(30)
    (out_dir / "profile_top.txt").write_text(buf.getvalue(), encoding="utf-8")

    # ── Save V and policies ──
    np.save(out_dir / "V.npy", V_final)
    pol_arrays = _policy_arrays(policies, V_final.shape)
    for name, arr in pol_arrays.items():
        np.save(out_dir / f"policy_{name}.npy", arr)

    # ── Save metadata ──
    meta = {
        "timestamp": ts,
        "converged": converged,
        "iterations": len(history) if history else 0,
        "final_supnorm": float(history[-1]) if history else None,
        "grid_sizes": sizes,
        "grid_boundaries": {
            "b": [float(grids["b"][0]), float(grids["b"][-1])],
            "d": [float(grids["d"][0]), float(grids["d"][-1])],
            "lam": [float(grids["lam"][0]), float(grids["lam"][-1])],
            "ze": [float(grids["ze"][0]), float(grids["ze"][-1])],
            "n": [float(grids["n"][0]), float(grids["n"][-1])],
            "q": [float(grids["q"][0]), float(grids["q"][-1])],
        },
        "params": {
            "beta": params.beta, "gamma": params.gamma,
            "omega": params.omega, "kappa": params.kappa,
            "sigma_n": params.sigma_n, "sigma_q": params.sigma_q,
            "rho_n": params.rho_n, "rho_q": params.rho_q,
            "sig2_min": params.sig2_min, "sig2_max": params.sig2_max,
            "sig2_size": params.sig2_size,
        },
        "vfi_settings": {
            "max_iter": args.max_iter,
            "tol": args.tol,
            "fast_path": True,
        },
    }
    with (out_dir / "metadata.json").open("w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, sort_keys=True)

    # ── Generate plots ──
    print("\nGenerating diagnostic plots ...")

    plot_V_vs_b(V_final, grids, sizes, plots_dir)
    plot_V_vs_ze(V_final, grids, sizes, plots_dir)
    plot_policy_vs_b(pol_arrays, grids, sizes, plots_dir)
    plot_heatmaps_b_ze(V_final, pol_arrays, grids, sizes, plots_dir)
    plot_convergence(history, plots_dir)
    plot_bprime_histogram(pol_arrays, grids, sizes, plots_dir)

    print(f"\nAll outputs saved to: {out_dir}")
    print("Contents:")
    for p in sorted(out_dir.rglob("*")):
        if p.is_file():
            rel = p.relative_to(out_dir)
            size_kb = p.stat().st_size / 1024
            print(f"  {rel}  ({size_kb:.1f} KB)")


if __name__ == "__main__":
    main()
