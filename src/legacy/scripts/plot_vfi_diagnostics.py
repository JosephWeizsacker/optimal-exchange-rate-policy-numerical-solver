from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from legacy.dp_saddle.grids.grids import build_grids
from legacy.dp_saddle.model.parameters import Params
from legacy.dp_saddle.model.transitions import build_joint_transition
from legacy.dp_saddle.solvers.vfi import vfi


def build_policy_arrays(policies, shape):
    """Convert policies dict into dense arrays for plotting."""
    bprime = np.full(shape, np.nan, dtype=np.float64)
    sig2 = np.full(shape, np.nan, dtype=np.float64)
    dprime = np.full(shape, np.nan, dtype=np.float64)
    lamprime = np.full(shape, np.nan, dtype=np.float64)

    for idx, pol in policies.items():
        bprime[idx] = pol["bprime"]
        sig2[idx] = pol["sig2"]
        dprime[idx] = pol["dprime"]
        lamprime[idx] = pol["lamprime"]

    return bprime, sig2, dprime, lamprime


def main():
    parser = argparse.ArgumentParser(description="Plot VFI convergence and policy diagnostics.")
    parser.add_argument("--out", default="results", help="Output directory for plots")
    parser.add_argument("--max-iter", type=int, default=10, help="Max VFI iterations")
    parser.add_argument("--tol", type=float, default=1e-6, help="Convergence tolerance")
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Small, fast diagnostic grid
    params = Params(b_size=7, d_size=5, lam_size=5, ze_size=5, n_size=3, q_size=3)
    grids = build_grids(params)
    grids_dict = {
        "b": grids.b,
        "d": grids.d,
        "lam": grids.lam,
        "ze": grids.ze,
        "n": grids.n,
        "q": grids.q,
    }
    P_n = np.eye(grids.n.size)
    P_q = np.eye(grids.q.size)
    P_joint = build_joint_transition(P_n, P_q)

    V0 = np.zeros((grids.b.size, grids.d.size, grids.lam.size, grids.ze.size, grids.n.size, grids.q.size))

    V_final, policies, history = vfi(
        V0, grids_dict, P_joint, params, max_iter=args.max_iter, tol=args.tol, verbose=True,
        return_history=True,
    )

    # Plot convergence history
    plt.figure(figsize=(6, 4))
    plt.plot(np.arange(1, len(history) + 1), history, marker="o")
    plt.yscale("log")
    plt.xlabel("Iteration")
    plt.ylabel("Max diff")
    plt.title("VFI Convergence")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_dir / "vfi_convergence.png", dpi=150)
    plt.close()

    # Policy diagnostics: plot bprime and sig2 vs b for mid fixed indices
    shape = V_final.shape
    bprime, sig2, dprime, lamprime = build_policy_arrays(policies, shape)

    i_d = shape[1] // 2
    i_lam = shape[2] // 2
    i_ze = shape[3] // 2
    i_n = shape[4] // 2
    i_q = shape[5] // 2

    b_grid = grids.b
    bprime_slice = bprime[:, i_d, i_lam, i_ze, i_n, i_q]
    sig2_slice = sig2[:, i_d, i_lam, i_ze, i_n, i_q]

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(b_grid, bprime_slice, marker="o")
    axes[0].set_title("Policy bprime vs b")
    axes[0].set_xlabel("b")
    axes[0].set_ylabel("bprime")
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(b_grid, sig2_slice, marker="o", color="tab:orange")
    axes[1].set_title("Policy sig2 vs b")
    axes[1].set_xlabel("b")
    axes[1].set_ylabel("sig2")
    axes[1].grid(True, alpha=0.3)

    fig.suptitle("Policy Function Diagnostics (mid state slice)")
    fig.tight_layout()
    fig.savefig(out_dir / "vfi_policy_slice.png", dpi=150)
    plt.close(fig)

    print(f"Saved plots to {out_dir}")


if __name__ == "__main__":
    main()
