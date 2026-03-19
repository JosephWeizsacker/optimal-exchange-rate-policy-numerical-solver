"""Reference NumPy single-state saddle solver (pre-optimization)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Optional, Tuple

import numpy as np

from dpsaddlen.gridsn.stategridsn import StateGridsN
from dpsaddlen.gridsn.shocksn import ShockGridsN, shock_to_joint
from dpsaddlen.modeln.paramsn import ParamsN
from dpsaddlen.modeln.primitivesn import outside_term, ze_law_of_motion
from dpsaddlen.numericsn.expectationsn import ev_zeprimetable
from dpsaddlen.numericsn.precomputeinterpn import ZePrecompute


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


def solve_saddle_single_state_numpy_ref(
    V: np.ndarray,
    state_grids: StateGridsN,
    shock_grids: ShockGridsN,
    params: ParamsN,
    state_idx: Tuple[int, int, int, int, int, int],
    precomp: ZePrecompute,
    *,
    control_grids: Optional[Mapping[str, np.ndarray]] = None,
) -> SaddleResultN:
    """
    Pre-optimization NumPy-based single-state saddle solver.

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

    b = state["b"]
    d = state["d"]
    lam = state["lam"]
    ze = state["ze"]
    q = state["q"]

    beta = float(params.beta)
    gamma = float(params.gamma)
    kappa = float(params.kappa)

    frac = d / (1.0 + d)
    outside = outside_term(state, params)

    dprime_col = dprime_grid[:, None]
    lamprime_row = lamprime_grid[None, :]

    best_outer_total = np.inf
    best_choice = None

    for ibp, bprime in enumerate(bprime_grid):
        x = b - beta * float(bprime)
        y = x - q

        const = (
            gamma * (x * x)
            + (1.0 - gamma) * frac * (y * y)
            - ((2.0 * (1.0 - gamma) * frac * ze) + lam) * x
        )

        for isig2, sig2 in enumerate(sig2_grid):
            ze_p = ze_law_of_motion(b, float(bprime), state["n"], float(sig2), params)
            ilo, w = precomp.lookup(ib, i_n, ibp, isig2)

            EV_table = ev_zeprimetable(
                V,
                shock_grids.Pjoint,
                i_n,
                i_q,
                ibp,
                int(ilo),
                float(w),
            )

            t3 = -beta * (1.0 - gamma) * dprime_col * float(sig2) - (kappa * 0.5) * (
                lamprime_row * lamprime_row + dprime_col * dprime_col - float(sig2) * float(sig2)
            )
            t4 = beta * lamprime_row * float(ze_p)

            inside_table = const + t3 + t4 + beta * EV_table
            flat_index = int(np.argmax(inside_table))
            idp, ilp = np.unravel_index(flat_index, inside_table.shape)
            best_inner_total = float(inside_table[idp, ilp])

            if best_inner_total < best_outer_total:
                best_outer_total = best_inner_total
                best_choice = (
                    ibp,
                    isig2,
                    idp,
                    ilp,
                    float(sig2),
                    float(bprime),
                    float(inside_table[idp, ilp]),
                )

    if best_choice is None:
        raise RuntimeError("Outer minimization evaluated no candidates")

    ibp, isig2, idp, ilp, sig2, bprime, inside = best_choice
    total = outside + inside

    return SaddleResultN(
        value_total=float(total),
        outside=float(outside),
        inside=float(inside),
        bprime=float(bprime_grid[ibp]),
        sig2=float(sig2_grid[isig2]),
        dprime=float(dprime_grid[idp]),
        lamprime=float(lamprime_grid[ilp]),
        ibprime=int(ibp),
        isig2=int(isig2),
        idprime=int(idp),
        ilamprime=int(ilp),
    )
