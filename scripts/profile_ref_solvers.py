from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from scripts._shared import ensure_dir, profile_run, policy_mismatch_count

from dpsaddlen.gridsn.stategridsn import build_state_grids
from dpsaddlen.gridsn.shocksn import build_shock_grids
from dpsaddlen.modeln.paramsn import ParamsN
from dpsaddlen.numericsn.precomputeinterpn import build_ze_precompute
from dpsaddlen.solversn.saddlerefn import solve_saddle_single_state_ref
from dpsaddlen.solversn.saddlerefwithmoreprecompute import (
    solve_saddle_single_state_ref_precompute,
)


def _run_solver(
    V: np.ndarray,
    state_grids,
    shock_grids,
    params,
    *,
    use_precompute: bool,
    precomp=None,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    Nb, Nd, Nlam, Nze, Nn, Nq = V.shape
    V_next = np.zeros_like(V)

    policies = {
        "ibprime": np.zeros((Nb, Nd, Nlam, Nze, Nn, Nq), dtype=np.int16),
        "isig2": np.zeros((Nb, Nd, Nlam, Nze, Nn, Nq), dtype=np.int16),
        "idprime": np.zeros((Nb, Nd, Nlam, Nze, Nn, Nq), dtype=np.int16),
        "ilamprime": np.zeros((Nb, Nd, Nlam, Nze, Nn, Nq), dtype=np.int16),
    }

    for ib in range(Nb):
        for idd in range(Nd):
            for ilam in range(Nlam):
                for ize in range(Nze):
                    for i_n in range(Nn):
                        for i_q in range(Nq):
                            idx = (ib, idd, ilam, ize, i_n, i_q)
                            if use_precompute:
                                res = solve_saddle_single_state_ref_precompute(
                                    V,
                                    state_grids,
                                    shock_grids,
                                    params,
                                    idx,
                                    precomp,
                                )
                            else:
                                res = solve_saddle_single_state_ref(
                                    V,
                                    state_grids,
                                    shock_grids,
                                    params,
                                    idx,
                                    validate_ev=False,
                                )

                            V_next[ib, idd, ilam, ize, i_n, i_q] = res.value_total
                            policies["ibprime"][ib, idd, ilam, ize, i_n, i_q] = res.ibprime
                            policies["isig2"][ib, idd, ilam, ize, i_n, i_q] = res.isig2
                            policies["idprime"][ib, idd, ilam, ize, i_n, i_q] = res.idprime
                            policies["ilamprime"][ib, idd, ilam, ize, i_n, i_q] = res.ilamprime

    return V_next, policies


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=str, default="out/profile_ref_compare")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--b-size", type=int, default=5)
    parser.add_argument("--d-size", type=int, default=5)
    parser.add_argument("--lam-size", type=int, default=5)
    parser.add_argument("--ze-size", type=int, default=3)
    parser.add_argument("--n-size", type=int, default=2)
    parser.add_argument("--q-size", type=int, default=2)
    parser.add_argument("--sig2-size", type=int, default=3)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    ensure_dir(out_dir)

    params = ParamsN(
        b_size=args.b_size,
        d_size=args.d_size,
        lam_size=args.lam_size,
        ze_size=args.ze_size,
        n_size=args.n_size,
        q_size=args.q_size,
        sig2_size=args.sig2_size,
    )

    state_grids = build_state_grids(params)
    shock_grids = build_shock_grids(params)
    precomp = build_ze_precompute(state_grids, shock_grids, params)

    rng = np.random.default_rng(args.seed)
    V = rng.normal(size=(
        state_grids.b.size,
        state_grids.d.size,
        state_grids.lam.size,
        state_grids.ze.size,
        shock_grids.n.size,
        shock_grids.q.size,
    )).astype(np.float64)

    ref_result = {}
    pre_result = {}

    def run_ref():
        ref_result["V"], ref_result["pol"] = _run_solver(
            V, state_grids, shock_grids, params, use_precompute=False
        )

    def run_pre():
        pre_result["V"], pre_result["pol"] = _run_solver(
            V, state_grids, shock_grids, params, use_precompute=True, precomp=precomp
        )

    ref_time = profile_run(run_ref, out_dir / "saddleref_profile.txt")
    pre_time = profile_run(run_pre, out_dir / "saddleref_precompute_profile.txt")

    V_ref = ref_result["V"]
    V_pre = pre_result["V"]

    max_abs = float(np.max(np.abs(V_ref - V_pre)))

    pol_ref = ref_result["pol"]
    pol_pre = pre_result["pol"]

    mismatches = {
        "ibprime": policy_mismatch_count(pol_ref["ibprime"], pol_pre["ibprime"]),
        "isig2": policy_mismatch_count(pol_ref["isig2"], pol_pre["isig2"]),
        "idprime": policy_mismatch_count(pol_ref["idprime"], pol_pre["idprime"]),
        "ilamprime": policy_mismatch_count(pol_ref["ilamprime"], pol_pre["ilamprime"]),
    }

    print("Profile outputs:")
    print(f"  {out_dir / 'saddleref_profile.txt'}")
    print(f"  {out_dir / 'saddleref_precompute_profile.txt'}")
    print("Timing:")
    print(f"  saddleref: {ref_time:.6f}s")
    print(f"  saddleref_precompute: {pre_time:.6f}s")
    print("Outputs:")
    print(f"  max |V_ref - V_pre| = {max_abs:.6e}")
    print("  policy mismatches:")
    for key, val in mismatches.items():
        print(f"    {key}: {val}")


if __name__ == "__main__":
    main()
