from __future__ import annotations

import os
import json
import argparse
import cProfile
import pstats
import io
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np
import matplotlib.pyplot as plt

from legacy.dp_saddle.grids.grids import build_grids
from legacy.dp_saddle.model.parameters import Params
from legacy.dp_saddle.model.transitions import build_joint_transition
from legacy.dp_saddle.solvers.vfi import vfi


def _as_c64(a):
    return np.asarray(a, dtype=np.float64, order="C")


def _ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def _save_json(path: Path, payload: dict) -> None:
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, sort_keys=True)


def _policy_arrays_from_dict(policies: dict, shape: tuple[int, ...]) -> dict[str, np.ndarray]:
    arrays: dict[str, np.ndarray] = {}
    if not isinstance(policies, dict) or len(policies) == 0:
        return arrays

    example = next(iter(policies.values()))
    if not isinstance(example, dict):
        return arrays

    for key in example.keys():
        arrays[key] = np.full(shape, np.nan, dtype=np.float64, order="C")

    for idx, pol in policies.items():
        for key, arr in arrays.items():
            if key in pol:
                arr[idx] = pol[key]

    return arrays


def _plot_1d(x, y, title, xlabel, ylabel, path: Path) -> None:
    plt.figure(figsize=(6, 4))
    plt.plot(x, y, marker="o")
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def _plot_heatmap(x, y, z, title, xlabel, ylabel, path: Path) -> None:
    plt.figure(figsize=(6, 5))
    im = plt.imshow(z.T, origin="lower", aspect="auto",
                    extent=[x[0], x[-1], y[0], y[-1]])
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.colorbar(im, shrink=0.8)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def _run_vfi(V0, grids_dict, P_joint, params):
    """
    Wrapper to support both vfi() signatures:
      - returns (V_final, policies, history) if return_history=True is supported
      - otherwise returns (V_final, policies, None)
    """
    try:
        return vfi(
            V0, grids_dict, P_joint, params,
            max_iter=10, tol=1e-3, verbose=True,
            return_history=True,
        )
    except TypeError:
        V_final, policies = vfi(
            V0, grids_dict, P_joint, params,
            max_iter=5, tol=1e-6, verbose=True,
        )
        return V_final, policies, None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", action="store_true", help="Run cProfile on the VFI call only.")
    parser.add_argument(
        "--profile-out",
        type=str,
        default="out/smoketest_tinygrid/profile.txt",
        help="Where to write human-readable profiler output.",
    )
    args = parser.parse_args()

    out_dir = Path("out/smoketest_tinygrid")
    plots_dir = out_dir / "plots"
    _ensure_dir(plots_dir)

    params = Params(
        b_size=5,
        d_size=5,
        lam_size=5,
        ze_size=5,
        n_size=2,
        q_size=2,
    )

    grids = build_grids(params)
    grids_dict = {
        "b": _as_c64(grids.b),
        "d": _as_c64(grids.d),
        "lam": _as_c64(grids.lam),
        "ze": _as_c64(grids.ze),
        "n": _as_c64(grids.n),
        "q": _as_c64(grids.q),
    }

    P_n = np.eye(grids.n.size, dtype=np.float64)
    P_q = np.eye(grids.q.size, dtype=np.float64)
    P_joint = _as_c64(build_joint_transition(P_n, P_q))

    Nb, Nd, Nlam, Nze, Nn, Nq = (
        grids.b.size,
        grids.d.size,
        grids.lam.size,
        grids.ze.size,
        grids.n.size,
        grids.q.size,
    )

    V0 = _as_c64(np.zeros((Nb, Nd, Nlam, Nze, Nn, Nq)))

    print("Shapes:")
    print("  V0:", V0.shape)
    print("  P_joint:", P_joint.shape)
    print("  grids:", {k: v.shape for k, v in grids_dict.items()})

    row_sums = P_joint.sum(axis=1)
    if not np.allclose(row_sums, 1.0, atol=1e-12):
        raise ValueError("P_joint rows do not sum to 1 within tolerance")

    if np.isnan(V0).any() or np.isinf(V0).any():
        raise ValueError("V0 contains NaN/inf")

    if args.profile:
        pr = cProfile.Profile()
        pr.enable()
        V_final, policies, history = _run_vfi(V0, grids_dict, P_joint, params)
        pr.disable()

        s = io.StringIO()
        ps = pstats.Stats(pr, stream=s).strip_dirs().sort_stats("cumtime")
        ps.print_stats(50)     # top 50 by cumulative time
        ps.print_callers(20)   # callers of slow functions
        _ensure_dir(Path(args.profile_out).parent)
        Path(args.profile_out).write_text(s.getvalue(), encoding="utf-8")
        print(f"[profile] wrote {args.profile_out}")
    else:
        V_final, policies, history = _run_vfi(V0, grids_dict, P_joint, params)

    if np.isnan(V_final).any() or np.isinf(V_final).any():
        raise ValueError("V_final contains NaN/inf")

    if history is not None and len(history) > 0:
        print("Final sup norm diff:", history[-1])

    _ensure_dir(out_dir)
    np.save(out_dir / "V_final.npy", V_final)

    policy_arrays = _policy_arrays_from_dict(policies, V_final.shape)
    for name, arr in policy_arrays.items():
        np.save(out_dir / f"policy_{name}.npy", arr)

    metadata = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "grid_sizes": {
            "Nb": Nb,
            "Nd": Nd,
            "Nlam": Nlam,
            "Nze": Nze,
            "Nn": Nn,
            "Nq": Nq,
        },
        "params": {
            "beta": params.beta,
            "gamma": params.gamma,
            "omega": params.omega,
            "kappa": params.kappa,
            "sigma_n": params.sigma_n,
            "sigma_q": params.sigma_q,
            "rho_n": params.rho_n,
            "rho_q": params.rho_q,
            "sig2_min": params.sig2_min,
            "sig2_max": params.sig2_max,
            "sig2_size": params.sig2_size,
        },
    }
    _save_json(out_dir / "metadata.json", metadata)

    ib0 = Nb // 2
    id0 = Nd // 2
    ilam0 = Nlam // 2
    ize0 = Nze // 2
    in0 = Nn // 2
    iq0 = Nq // 2

    # 1D slices of V
    _plot_1d(grids.b, V_final[:, id0, ilam0, ize0, in0, iq0],
             "V slice vs b", "b", "V", plots_dir / "V_vs_b.png")
    _plot_1d(grids.d, V_final[ib0, :, ilam0, ize0, in0, iq0],
             "V slice vs d", "d", "V", plots_dir / "V_vs_d.png")
    _plot_1d(grids.lam, V_final[ib0, id0, :, ize0, in0, iq0],
             "V slice vs lam", "lam", "V", plots_dir / "V_vs_lam.png")
    _plot_1d(grids.ze, V_final[ib0, id0, ilam0, :, in0, iq0],
             "V slice vs ze", "ze", "V", plots_dir / "V_vs_ze.png")

    # Policy plots (1D over b)
    for key in ["bprime", "dprime", "lamprime", "sig2"]:
        if key not in policy_arrays:
            print(f"Policy '{key}' not available; skipping plot")
            continue
        arr = policy_arrays[key]
        _plot_1d(grids.b, arr[:, id0, ilam0, ize0, in0, iq0],
                 f"Policy {key} vs b", "b", key, plots_dir / f"policy_{key}_vs_b.png")

    # Heatmaps (b,d)
    _plot_heatmap(grids.b, grids.d,
                  V_final[:, :, ilam0, ize0, in0, iq0],
                  "V heatmap (b,d)", "b", "d", plots_dir / "V_heatmap_b_d.png")

    if "bprime" in policy_arrays:
        _plot_heatmap(grids.b, grids.d,
                      policy_arrays["bprime"][:, :, ilam0, ize0, in0, iq0],
                      "bprime heatmap (b,d)", "b", "d",
                      plots_dir / "policy_bprime_heatmap_b_d.png")
    else:
        print("Policy 'bprime' not available; skipping heatmap")

    print(f"Saved outputs to {out_dir}")


if __name__ == "__main__":
    main()
