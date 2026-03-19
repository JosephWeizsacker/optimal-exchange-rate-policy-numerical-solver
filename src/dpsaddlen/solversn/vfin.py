"""VFI driver for the refactor namespace."""

from __future__ import annotations

from typing import Dict, Tuple, Union

import numpy as np

from dpsaddlen.gridsn.stategridsn import StateGridsN
from dpsaddlen.gridsn.shocksn import ShockGridsN
from dpsaddlen.modeln.paramsn import ParamsN
from dpsaddlen.numericsn.precomputeinterpn import ZePrecompute, build_ze_precompute
from dpsaddlen.numericsn.validaten import validate_shapes
from dpsaddlen.solversn.policiesn import PolicyIdxN
from dpsaddlen.solversn.saddlerefn import solve_saddle_single_state_ref
from dpsaddlen.solversn.saddlenumpyn import solve_saddle_single_state_numpy
from dpsaddlen.solversn.saddlenumban import solve_saddle_single_state_numba


def vfi_n(
    V0: np.ndarray,
    state_grids: StateGridsN,
    shock_grids: ShockGridsN,
    params: ParamsN,
    *,
    max_iter: int = 100,
    tol: float = 1e-4,
    verbose: bool = True,
    return_history: bool = False,
    return_policy_arrays: bool = False,
    solver: str = "numpy",
    precomp: ZePrecompute | None = None,
) -> Union[
    Tuple[np.ndarray, Dict[tuple, dict]],
    Tuple[np.ndarray, Dict[tuple, dict], list],
    Tuple[np.ndarray, PolicyIdxN],
    Tuple[np.ndarray, PolicyIdxN, list],
]:
    """
    Value function iteration for the refactor namespace.

    solver: "numpy" (vectorized) or "ref" (literal loops) or "numba"
    return_policy_arrays: if True, return PolicyIdxN index arrays instead of
        the default Dict[tuple, dict] policy mapping.
    """
    validate_shapes(V0, state_grids, shock_grids)

    solver = str(solver).lower()
    if solver not in {"numpy", "ref", "numba"}:
        raise ValueError("solver must be 'numpy', 'ref', or 'numba'")

    if solver in {"numpy", "numba"}:
        if precomp is None:
            precomp = build_ze_precompute(state_grids, shock_grids, params)

    V_current = np.asarray(V0, dtype=np.float64).copy(order="C")

    Nb, Nd, Nlam, Nze, Nn, Nq = V_current.shape
    history: list[float] = []

    if return_policy_arrays:
        ibp = np.zeros((Nb, Nd, Nlam, Nze, Nn, Nq), dtype=np.int32)
        isig2 = np.zeros((Nb, Nd, Nlam, Nze, Nn, Nq), dtype=np.int32)
        idp = np.zeros((Nb, Nd, Nlam, Nze, Nn, Nq), dtype=np.int32)
        ilp = np.zeros((Nb, Nd, Nlam, Nze, Nn, Nq), dtype=np.int32)
    else:
        policies: Dict[tuple, dict] = {}

    for iteration in range(max_iter):
        V_next = np.zeros_like(V_current)

        for ib in range(Nb):
            for idd in range(Nd):
                for ilam in range(Nlam):
                    for ize in range(Nze):
                        for i_n in range(Nn):
                            for i_q in range(Nq):
                                idx = (ib, idd, ilam, ize, i_n, i_q)

                                if solver == "numpy":
                                    res = solve_saddle_single_state_numpy(
                                        V_current,
                                        state_grids,
                                        shock_grids,
                                        params,
                                        idx,
                                        precomp,
                                    )
                                elif solver == "numba":
                                    res = solve_saddle_single_state_numba(
                                        V_current,
                                        state_grids,
                                        shock_grids,
                                        params,
                                        idx,
                                        precomp,
                                    )
                                else:
                                    res = solve_saddle_single_state_ref(
                                        V_current,
                                        state_grids,
                                        shock_grids,
                                        params,
                                        idx,
                                        validate_ev=False,
                                    )

                                V_next[idx] = res.value_total
                                if return_policy_arrays:
                                    ibp[idx] = res.ibprime
                                    isig2[idx] = res.isig2
                                    idp[idx] = res.idprime
                                    ilp[idx] = res.ilamprime
                                else:
                                    policies[idx] = {
                                        "bprime": res.bprime,
                                        "sig2": res.sig2,
                                        "dprime": res.dprime,
                                        "lamprime": res.lamprime,
                                    }

        diff = float(np.max(np.abs(V_next - V_current)))
        history.append(diff)

        if verbose:
            print(f"Iteration {iteration + 1}: max diff = {diff:.6e}")

        if diff < tol:
            if verbose:
                print(f"Converged in {iteration + 1} iterations")
            if return_policy_arrays:
                policies_idx = PolicyIdxN(ibp=ibp, isig2=isig2, idp=idp, ilp=ilp)
                if return_history:
                    return V_next, policies_idx, history
                return V_next, policies_idx
            else:
                if return_history:
                    return V_next, policies, history
                return V_next, policies

        V_current = V_next

    if verbose:
        print(f"Did not converge after {max_iter} iterations")

    if return_policy_arrays:
        policies_idx = PolicyIdxN(ibp=ibp, isig2=isig2, idp=idp, ilp=ilp)
        if return_history:
            return V_current, policies_idx, history
        return V_current, policies_idx
    else:
        if return_history:
            return V_current, policies, history
        return V_current, policies
