"""Howard-accelerated VFI driver using policy evaluation sweeps."""

from __future__ import annotations

from typing import Callable, Optional, Tuple

import numpy as np

from dpsaddlen.gridsn.stategridsn import StateGridsN
from dpsaddlen.gridsn.shocksn import ShockGridsN
from dpsaddlen.modeln.paramsn import ParamsN
from dpsaddlen.numericsn.precomputeinterpn import ZePrecompute, build_ze_precompute
from dpsaddlen.numericsn.validaten import validate_shapes
from dpsaddlen.solversn.policiesn import PolicyIdxN
from dpsaddlen.solversn.policy_evaln import policy_eval_step_numba, policy_eval_step_numpy
from dpsaddlen.solversn.saddlerefn import solve_saddle_single_state_ref
from dpsaddlen.solversn.saddlenumpyn import solve_saddle_single_state_numpy
from dpsaddlen.solversn.saddlenumban import solve_saddle_single_state_numba


def _resolve_howard_steps(diff: float, howard_steps: int, howard_dynamic: bool) -> int:
    if not howard_dynamic:
        return howard_steps
    if diff > 1e-2:
        return 0
    if diff > 1e-4:
        return 10
    return 30


def vfi_n_howard(
    V0: np.ndarray,
    state_grids: StateGridsN,
    shock_grids: ShockGridsN,
    params: ParamsN,
    *,
    max_iter: int = 100,
    tol: float = 1e-4,
    verbose: bool = True,
    return_history: bool = False,
    solver: str = "numpy",
    precomp: ZePrecompute | None = None,
    howard_steps: int = 10,
    howard_dynamic: bool = False,
    schedule_fn: Optional[Callable[[float, int, bool], int]] = None,
) -> Tuple[np.ndarray, PolicyIdxN] | Tuple[np.ndarray, PolicyIdxN, list]:
    """Value function iteration with Howard policy evaluation steps."""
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

    ibp = np.zeros((Nb, Nd, Nlam, Nze, Nn, Nq), dtype=np.int32)
    isig2 = np.zeros((Nb, Nd, Nlam, Nze, Nn, Nq), dtype=np.int32)
    idp = np.zeros((Nb, Nd, Nlam, Nze, Nn, Nq), dtype=np.int32)
    ilp = np.zeros((Nb, Nd, Nlam, Nze, Nn, Nq), dtype=np.int32)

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
                                ibp[idx] = res.ibprime
                                isig2[idx] = res.isig2
                                idp[idx] = res.idprime
                                ilp[idx] = res.ilamprime

        diff = float(np.max(np.abs(V_next - V_current)))
        history.append(diff)

        if verbose:
            print(f"Iteration {iteration + 1}: max diff = {diff:.6e}")

        if diff < tol:
            if verbose:
                print(f"Converged in {iteration + 1} iterations")
            policies_idx = PolicyIdxN(ibp=ibp, isig2=isig2, idp=idp, ilp=ilp)
            if return_history:
                return V_next, policies_idx, history
            return V_next, policies_idx

        V_current = V_next

        _schedule = schedule_fn if schedule_fn is not None else _resolve_howard_steps
        steps = _schedule(diff, howard_steps, howard_dynamic)
        if steps > 0:
            policies_idx = PolicyIdxN(ibp=ibp, isig2=isig2, idp=idp, ilp=ilp)
            for _ in range(steps):
                if solver == "numba":
                    V_current = policy_eval_step_numba(
                        V_current,
                        state_grids,
                        shock_grids,
                        params,
                        policies_idx,
                        precomp,
                    )
                else:
                    V_current = policy_eval_step_numpy(
                        V_current,
                        state_grids,
                        shock_grids,
                        params,
                        policies_idx,
                        precomp,
                    )

    if verbose:
        print(f"Did not converge after {max_iter} iterations")

    policies_idx = PolicyIdxN(ibp=ibp, isig2=isig2, idp=idp, ilp=ilp)
    if return_history:
        return V_current, policies_idx, history
    return V_current, policies_idx
