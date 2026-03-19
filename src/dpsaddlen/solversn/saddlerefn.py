"""Reference single-state saddle solver (slow, literal loops)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Optional, Tuple

import numpy as np

from dpsaddlen.numericsn.ev_interp import EV_zeprime
from dpsaddlen.gridsn.stategridsn import StateGridsN
from dpsaddlen.gridsn.shocksn import ShockGridsN, shock_to_joint
from dpsaddlen.modeln.paramsn import ParamsN
from dpsaddlen.modeln.primitivesn import current_payoff, outside_term, ze_law_of_motion


@dataclass(frozen=True)
class SaddleResultN:
    value_total: float
    outside: float
    inside: float

    bprime: float
    sig2: float
    dprime: float
    lamprime: float

    ibprime: int
    isig2: int
    idprime: int
    ilamprime: int


def _as_1d(x: np.ndarray, name: str) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be a 1D array")
    if arr.size < 2:
        raise ValueError(f"{name} must have at least 2 points")
    return arr


def _validate_v_shape(V: np.ndarray, state: StateGridsN, shocks: ShockGridsN) -> None:
    if V.ndim != 6:
        raise ValueError("V must be 6D with shape (Nb, Nd, Nlam, Nze, Nn, Nq)")
    expected = (
        state.b.size,
        state.d.size,
        state.lam.size,
        state.ze.size,
        shocks.n.size,
        shocks.q.size,
    )
    if V.shape != expected:
        raise ValueError(f"V.shape {V.shape} does not match expected {expected}")


def solve_saddle_single_state_ref(
    V: np.ndarray,
    state_grids: StateGridsN,
    shock_grids: ShockGridsN,
    params: ParamsN,
    state_idx: Tuple[int, int, int, int, int, int],
    *,
    control_grids: Optional[Mapping[str, np.ndarray]] = None,
    validate_ev: bool = True,
) -> SaddleResultN:
    """
    Solve at one state:
        min_{b', sig2} max_{d', lam'} total

    state_idx = (ib, id, ilam, ize, in, iq)
    """
    _validate_v_shape(np.asarray(V), state_grids, shock_grids)

    ib, idd, ilam, ize, i_n, i_q = map(int, state_idx)
    shock_idx = shock_to_joint(i_n, i_q, shock_grids.q.size)

    state = {
        "b": float(state_grids.b[ib]),
        "d": float(state_grids.d[idd]),
        "lam": float(state_grids.lam[ilam]),
        "ze": float(state_grids.ze[ize]),
        "n": float(shock_grids.n[i_n]),
        "q": float(shock_grids.q[i_q]),
    }

    if control_grids is None:
        control_grids = {}

    bprime_grid = _as_1d(control_grids.get("bprime", state_grids.b), "bprime_grid")
    dprime_grid = _as_1d(control_grids.get("dprime", state_grids.d), "dprime_grid")
    lamprime_grid = _as_1d(control_grids.get("lamprime", state_grids.lam), "lamprime_grid")
    sig2_grid = _as_1d(control_grids.get("sig2", state_grids.sig2), "sig2_grid")

    best_outer_total = np.inf
    best_choice = None

    for ibp, bprime in enumerate(bprime_grid):
        for isig2, sig2 in enumerate(sig2_grid):
            best_inner_total = -np.inf
            best_inner = None

            ze_p = ze_law_of_motion(state["b"], float(bprime), state["n"], float(sig2), params)

            for idp, dprime in enumerate(dprime_grid):
                for ilp, lamprime in enumerate(lamprime_grid):
                    controls = {
                        "bprime": float(bprime),
                        "sig2": float(sig2),
                        "dprime": float(dprime),
                        "lamprime": float(lamprime),
                    }

                    EV_next = EV_zeprime(
                        V_array=V,
                        grids_dict={
                            "b": state_grids.b,
                            "d": state_grids.d,
                            "lam": state_grids.lam,
                            "ze": state_grids.ze,
                            "n": shock_grids.n,
                            "q": shock_grids.q,
                        },
                        P_joint=shock_grids.Pjoint,
                        state_idx_3=(ibp, idp, ilp),
                        ze_prime=float(ze_p),
                        shock_idx_current=int(shock_idx),
                        check_stochastic=True,
                        validate=validate_ev,
                    )

                    inside = current_payoff(state, controls, params, ze_prime_val=ze_p) + (
                        params.beta * float(EV_next)
                    )
                    outside = outside_term(state, params)
                    total = outside + inside

                    if total > best_inner_total:
                        best_inner_total = float(total)
                        best_inner = (
                            idp,
                            ilp,
                            float(dprime),
                            float(lamprime),
                            float(outside),
                            float(inside),
                            float(total),
                        )

            if best_inner is None:
                raise RuntimeError("Inner maximization evaluated no candidates")

            if best_inner_total < best_outer_total:
                best_outer_total = float(best_inner_total)
                idp, ilp, dprime, lamprime, outside, inside, total = best_inner
                best_choice = (ibp, isig2, idp, ilp, outside, inside, total, dprime, lamprime)

    if best_choice is None:
        raise RuntimeError("Outer minimization evaluated no candidates")

    ibp, isig2, idp, ilp, outside, inside, total, dprime, lamprime = best_choice

    return SaddleResultN(
        value_total=float(total),
        outside=float(outside),
        inside=float(inside),
        bprime=float(bprime_grid[ibp]),
        sig2=float(sig2_grid[isig2]),
        dprime=float(dprime),
        lamprime=float(lamprime),
        ibprime=int(ibp),
        isig2=int(isig2),
        idprime=int(idp),
        ilamprime=int(ilp),
    )
