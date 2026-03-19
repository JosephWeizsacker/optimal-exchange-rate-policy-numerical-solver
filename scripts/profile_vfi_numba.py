from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from scripts._shared import ensure_dir, profile_run

from dpsaddlen.gridsn.stategridsn import build_state_grids
from dpsaddlen.gridsn.shocksn import build_shock_grids
from dpsaddlen.modeln.paramsn import ParamsN
from dpsaddlen.numericsn.expectationsn import ev_zeprimetable_weights
from dpsaddlen.numericsn.precomputeinterpn import build_ze_precompute
from dpsaddlen.solversn.vfin import vfi_n

GAP_TOL = 1e-10


def _index_for_value(grid: np.ndarray, value: float, name: str) -> int:
    matches = np.where(grid == value)[0]
    if matches.size == 1:
        return int(matches[0])
    matches = np.where(np.isclose(grid, value, rtol=0.0, atol=1e-12))[0]
    if matches.size == 1:
        return int(matches[0])
    raise ValueError(f"{name} value {value} not found in grid")


def _top2_gap(table: np.ndarray) -> tuple[float, float, float]:
    flat = table.ravel()
    if flat.size < 2:
        val = float(flat.max()) if flat.size else 0.0
        return 0.0, val, val
    idx = np.argpartition(flat, -2)[-2:]
    top2 = flat[idx]
    max_val = float(np.max(top2))
    second = float(np.min(top2))
    return max_val - second, max_val, second


def _inside_table_and_outside(
    V: np.ndarray,
    state_grids,
    shock_grids,
    params: ParamsN,
    precomp,
    state_idx: tuple[int, int, int, int, int, int],
    ibp: int,
    isig2: int,
) -> tuple[np.ndarray, float]:
    ib, idd, ilam, ize, i_n, i_q = state_idx

    b = float(state_grids.b[ib])
    d = float(state_grids.d[idd])
    lam = float(state_grids.lam[ilam])
    ze = float(state_grids.ze[ize])
    n_val = float(shock_grids.n[i_n])
    q = float(shock_grids.q[i_q])

    bprime = float(state_grids.b[ibp])
    sig2 = float(state_grids.sig2[isig2])

    beta = float(params.beta)
    gamma = float(params.gamma)
    kappa = float(params.kappa)

    frac = d / (1.0 + d)
    outside = (1.0 - gamma) * frac * (ze * ze)

    x = b - beta * bprime
    y = x - q

    const = (
        gamma * (x * x)
        + (1.0 - gamma) * frac * (y * y)
        - ((2.0 * (1.0 - gamma) * frac * ze) + lam) * x
    )

    ze_p = (b - beta * bprime) + params.omega * sig2 * (n_val - bprime)
    ilo, w = precomp.lookup(ib, i_n, ibp, isig2)

    shock_idx = i_n * shock_grids.q.size + i_q
    P_row = np.asarray(shock_grids.Pjoint[shock_idx, :], dtype=np.float64)
    weights = P_row.reshape(shock_grids.n.size, shock_grids.q.size)

    EV_table = ev_zeprimetable_weights(V, weights, ibp, int(ilo), float(w))

    dprime_col = state_grids.d[:, None]
    lamprime_row = state_grids.lam[None, :]

    t3 = -beta * (1.0 - gamma) * dprime_col * sig2 - (kappa * 0.5) * (
        lamprime_row * lamprime_row + dprime_col * dprime_col - sig2 * sig2
    )
    t4 = beta * lamprime_row * ze_p

    inside_table = const + t3 + t4 + beta * EV_table
    return inside_table, float(outside)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=str, default="out/profile_vfi_numba")
    parser.add_argument("--seed", type=int, default=21)
    parser.add_argument("--max-iter", type=int, default=1)
    parser.add_argument("--tol", type=float, default=0.0)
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
    V0 = rng.normal(size=(
        state_grids.b.size,
        state_grids.d.size,
        state_grids.lam.size,
        state_grids.ze.size,
        shock_grids.n.size,
        shock_grids.q.size,
    )).astype(np.float64)

    res = {}

    def run_numpy():
        res["numpy"] = vfi_n(
            V0,
            state_grids,
            shock_grids,
            params,
            max_iter=args.max_iter,
            tol=args.tol,
            verbose=False,
            solver="numpy",
            precomp=precomp,
        )

    def run_numba():
        res["numba"] = vfi_n(
            V0,
            state_grids,
            shock_grids,
            params,
            max_iter=args.max_iter,
            tol=args.tol,
            verbose=False,
            solver="numba",
            precomp=precomp,
        )

    # Warmup numba compilation.
    run_numba()

    t_np = profile_run(run_numpy, out_dir / "vfi_numpy_profile.txt")
    t_nb = profile_run(run_numba, out_dir / "vfi_numba_profile.txt")

    V_np, pol_np = res["numpy"]
    V_nb, pol_nb = res["numba"]

    max_abs = float(np.max(np.abs(V_np - V_nb)))
    mismatches = sum(1 for k in pol_np if pol_np[k] != pol_nb.get(k))
    mismatch_keys = [k for k in pol_np if pol_np[k] != pol_nb.get(k)]

    gap_np = []
    gap_nb = []
    near_ties = 0
    obj_diffs = []

    for state_idx in mismatch_keys:
        pol_a = pol_np[state_idx]
        pol_b = pol_nb[state_idx]

        ibp_a = _index_for_value(state_grids.b, pol_a["bprime"], "bprime")
        isig2_a = _index_for_value(state_grids.sig2, pol_a["sig2"], "sig2")
        idp_a = _index_for_value(state_grids.d, pol_a["dprime"], "dprime")
        ilp_a = _index_for_value(state_grids.lam, pol_a["lamprime"], "lamprime")

        ibp_b = _index_for_value(state_grids.b, pol_b["bprime"], "bprime")
        isig2_b = _index_for_value(state_grids.sig2, pol_b["sig2"], "sig2")
        idp_b = _index_for_value(state_grids.d, pol_b["dprime"], "dprime")
        ilp_b = _index_for_value(state_grids.lam, pol_b["lamprime"], "lamprime")

        inside_a, outside_a = _inside_table_and_outside(
            V_np, state_grids, shock_grids, params, precomp, state_idx, ibp_a, isig2_a
        )
        inside_b, outside_b = _inside_table_and_outside(
            V_np, state_grids, shock_grids, params, precomp, state_idx, ibp_b, isig2_b
        )

        gap_a, _, _ = _top2_gap(inside_a)
        gap_b, _, _ = _top2_gap(inside_b)
        gap_np.append(gap_a)
        gap_nb.append(gap_b)

        if min(gap_a, gap_b) < GAP_TOL:
            near_ties += 1

        obj_a = outside_a + float(inside_a[idp_a, ilp_a])
        obj_b = outside_b + float(inside_b[idp_b, ilp_b])
        obj_diffs.append(abs(obj_a - obj_b))

    print("Profile outputs:")
    print(f"  {out_dir / 'vfi_numpy_profile.txt'}")
    print(f"  {out_dir / 'vfi_numba_profile.txt'}")
    print("Timing:")
    print(f"  vfi_n (numpy): {t_np:.6f}s")
    print(f"  vfi_n (numba): {t_nb:.6f}s")
    print("Outputs:")
    print(f"  max |V_numpy - V_numba| = {max_abs:.6e}")
    print(f"  policy mismatches: {mismatches}")

    if mismatches:
        gap_np_arr = np.asarray(gap_np, dtype=np.float64)
        gap_nb_arr = np.asarray(gap_nb, dtype=np.float64)
        obj_diff_arr = np.asarray(obj_diffs, dtype=np.float64)

        print("Mismatch diagnostics (inside_table gap):")
        print(
            "  numpy gap min/median/max = "
            f"{gap_np_arr.min():.3e} / {np.median(gap_np_arr):.3e} / {gap_np_arr.max():.3e}"
        )
        print(
            "  numba gap min/median/max = "
            f"{gap_nb_arr.min():.3e} / {np.median(gap_nb_arr):.3e} / {gap_nb_arr.max():.3e}"
        )
        print(f"  near-tie mismatches (< {GAP_TOL:.1e}): {near_ties}")
        print(
            "  obj |numpy(policy) - numba(policy)| max = "
            f"{obj_diff_arr.max():.3e}"
        )


if __name__ == "__main__":
    main()
