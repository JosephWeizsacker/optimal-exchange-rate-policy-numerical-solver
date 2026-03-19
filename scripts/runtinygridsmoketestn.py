"""Tiny-grid smoketest for vfi_n with legacy comparison and profiling."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from scripts._shared import ensure_dir, profile_run

from legacy.dp_saddle.model.parameters import Params as LegacyParams
from legacy.dp_saddle.grids.grids import build_grids
from legacy.dp_saddle.model.transitions import tauchen_fixed_grid, build_joint_transition
from legacy.dp_saddle.solvers.vfi import vfi as legacy_vfi

from dpsaddlen.gridsn.stategridsn import build_state_grids
from dpsaddlen.gridsn.shocksn import build_shock_grids
from dpsaddlen.modeln.paramsn import ParamsN
from dpsaddlen.numericsn.precomputeinterpn import build_ze_precompute
from dpsaddlen.solversn.vfin import vfi_n


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=str, default="out/smoketest_vfi_n")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--max-iter", type=int, default=1)
    parser.add_argument("--tol", type=float, default=0.0)
    parser.add_argument("--legacy-fast", action="store_true", help="Use legacy fast_path for comparison.")
    parser.add_argument("--legacy-skip", action="store_true", help="Skip legacy run entirely.")
    parser.add_argument("--b-size", type=int, default=5)
    parser.add_argument("--d-size", type=int, default=5)
    parser.add_argument("--lam-size", type=int, default=5)
    parser.add_argument("--ze-size", type=int, default=3)
    parser.add_argument("--n-size", type=int, default=2)
    parser.add_argument("--q-size", type=int, default=2)
    parser.add_argument("--sig2-size", type=int, default=3)
    args = parser.parse_args()

    params_n = ParamsN(
        b_size=args.b_size,
        d_size=args.d_size,
        lam_size=args.lam_size,
        ze_size=args.ze_size,
        n_size=args.n_size,
        q_size=args.q_size,
        sig2_size=args.sig2_size,
    )
    params_legacy = LegacyParams(
        b_size=params_n.b_size,
        d_size=params_n.d_size,
        lam_size=params_n.lam_size,
        ze_size=params_n.ze_size,
        n_size=params_n.n_size,
        q_size=params_n.q_size,
        sig2_size=params_n.sig2_size,
    )

    state_grids = build_state_grids(params_n)
    shock_grids = build_shock_grids(params_n)
    precomp = build_ze_precompute(state_grids, shock_grids, params_n)

    grids_legacy = build_grids(params_legacy)
    grids_dict = {
        "b": grids_legacy.b,
        "d": grids_legacy.d,
        "lam": grids_legacy.lam,
        "ze": grids_legacy.ze,
        "n": grids_legacy.n,
        "q": grids_legacy.q,
    }

    Pn = tauchen_fixed_grid(grids_legacy.n, rho=params_legacy.rho_n, sigma_eps=params_legacy.sigma_n)
    Pq = tauchen_fixed_grid(grids_legacy.q, rho=params_legacy.rho_q, sigma_eps=params_legacy.sigma_q)
    P_joint = build_joint_transition(Pn, Pq)

    rng = np.random.default_rng(args.seed)
    V0 = rng.normal(size=(
        state_grids.b.size,
        state_grids.d.size,
        state_grids.lam.size,
        state_grids.ze.size,
        shock_grids.n.size,
        shock_grids.q.size,
    )).astype(np.float64)

    results = {}

    def run_vfi_n():
        results["vfi_n"] = vfi_n(
            V0,
            state_grids,
            shock_grids,
            params_n,
            max_iter=args.max_iter,
            tol=args.tol,
            verbose=False,
            solver="numpy",
            precomp=precomp,
        )

    def run_vfi_legacy():
        results["vfi_legacy"] = legacy_vfi(
            V0,
            grids_dict,
            P_joint,
            params_legacy,
            max_iter=args.max_iter,
            tol=args.tol,
            verbose=False,
            return_history=False,
            fast_path=bool(args.legacy_fast),
        )

    out_dir = Path(args.out_dir)
    ensure_dir(out_dir)

    t_n = profile_run(run_vfi_n, out_dir / "vfi_n_profile.txt")

    V_n, pol_n = results["vfi_n"]

    print("Profile outputs:")
    print(f"  {out_dir / 'vfi_n_profile.txt'}")
    print("Timing:")
    print(f"  vfi_n (numpy): {t_n:.6f}s")

    if args.legacy_skip:
        print("Legacy run skipped.")
        return

    t_leg = profile_run(run_vfi_legacy, out_dir / "vfi_legacy_profile.txt")
    V_leg, pol_leg = results["vfi_legacy"]

    max_abs = float(np.max(np.abs(V_n - V_leg)))
    mismatches = sum(1 for k in pol_n if pol_n[k] != pol_leg.get(k))

    print(f"  {out_dir / 'vfi_legacy_profile.txt'}")
    print(f"  legacy vfi ({'fast' if args.legacy_fast else 'ref'}): {t_leg:.6f}s")
    print("Outputs:")
    print(f"  max |V_n - V_legacy| = {max_abs:.6e}")
    print(f"  policy mismatches: {mismatches}")


if __name__ == "__main__":
    main()
