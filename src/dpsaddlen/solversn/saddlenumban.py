"""Numba single-state saddle solver."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Optional, Tuple

import numpy as np

from dpsaddlen.gridsn.stategridsn import StateGridsN
from dpsaddlen.gridsn.shocksn import ShockGridsN, shock_to_joint
from dpsaddlen.modeln.paramsn import ParamsN
from dpsaddlen.numericsn.precomputeinterpn import ZePrecompute

TIE_TOL = 1e-10

try:
    from numba import njit
except Exception:  # pragma: no cover - optional dependency
    njit = None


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


if njit is not None:

    @njit(cache=True)
    def _solve_numba(
        V: np.ndarray,
        b_grid: np.ndarray,
        d_grid: np.ndarray,
        lam_grid: np.ndarray,
        ze_grid: np.ndarray,
        n_grid: np.ndarray,
        q_grid: np.ndarray,
        sig2_grid: np.ndarray,
        weights: np.ndarray,
        ilo_table: np.ndarray,
        w_table: np.ndarray,
        ib: int,
        idd: int,
        ilam: int,
        ize: int,
        i_n: int,
        i_q: int,
        beta: float,
        gamma: float,
        kappa: float,
        omega: float,
    ) -> tuple:
        b = b_grid[ib]
        d = d_grid[idd]
        lam = lam_grid[ilam]
        ze = ze_grid[ize]
        n_val = n_grid[i_n]
        q_val = q_grid[i_q]

        frac = d / (1.0 + d)
        outside = (1.0 - gamma) * frac * (ze * ze)

        best_outer = 1e300
        best_ibp = 0
        best_isig2 = 0
        best_idp = 0
        best_ilp = 0
        best_inside = 0.0

        for ibp in range(b_grid.size):
            bprime = b_grid[ibp]
            x = b - beta * bprime
            y = x - q_val
            const = (
                gamma * (x * x)
                + (1.0 - gamma) * frac * (y * y)
                - ((2.0 * (1.0 - gamma) * frac * ze) + lam) * x
            )

            for isig2 in range(sig2_grid.size):
                sig2 = sig2_grid[isig2]
                ze_p = (b - beta * bprime) + omega * sig2 * (n_val - bprime)

                ilo = ilo_table[ib, i_n, ibp, isig2]
                w = w_table[ib, i_n, ibp, isig2]

                best_inner = -1e300
                best_local_idp = 0
                best_local_ilp = 0

                for idp in range(d_grid.size):
                    dprime = d_grid[idp]
                    for ilp in range(lam_grid.size):
                        lamprime = lam_grid[ilp]

                        ev = 0.0
                        for n_next in range(n_grid.size):
                            for q_next in range(q_grid.size):
                                prob = weights[n_next, q_next]
                                if prob == 0.0:
                                    continue
                                v_lo = V[ibp, idp, ilp, ilo, n_next, q_next]
                                v_hi = V[ibp, idp, ilp, ilo + 1, n_next, q_next]
                                v_interp = (1.0 - w) * v_lo + w * v_hi
                                ev += prob * v_interp

                        t3 = -beta * (1.0 - gamma) * dprime * sig2 - (kappa * 0.5) * (
                            lamprime * lamprime + dprime * dprime - sig2 * sig2
                        )
                        t4 = beta * lamprime * ze_p

                        inside = const + t3 + t4 + beta * ev
                        if inside > best_inner + TIE_TOL:
                            best_inner = inside
                            best_local_idp = idp
                            best_local_ilp = ilp

                if best_inner < best_outer - TIE_TOL:
                    best_outer = best_inner
                    best_ibp = ibp
                    best_isig2 = isig2
                    best_idp = best_local_idp
                    best_ilp = best_local_ilp
                    best_inside = best_inner

        total = outside + best_inside
        return total, outside, best_inside, best_ibp, best_isig2, best_idp, best_ilp


def solve_saddle_single_state_numba(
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
    Numba single-state saddle solver.

    state_idx = (ib, id, ilam, ize, in, iq)
    """
    if njit is None:
        raise ImportError("numba is not installed; install it to use saddlenumban")

    _validate_v_shape(np.asarray(V), state_grids, shock_grids)

    ib, idd, ilam, ize, i_n, i_q = map(int, state_idx)
    shock_idx = shock_to_joint(i_n, i_q, shock_grids.q.size)

    if control_grids is None:
        control_grids = {}

    bprime_grid = _as_1d(control_grids.get("bprime", state_grids.b), "bprime_grid")
    dprime_grid = _as_1d(control_grids.get("dprime", state_grids.d), "dprime_grid")
    lamprime_grid = _as_1d(control_grids.get("lamprime", state_grids.lam), "lamprime_grid")
    sig2_grid = _as_1d(control_grids.get("sig2", state_grids.sig2), "sig2_grid")

    P_row = np.asarray(shock_grids.Pjoint[shock_idx, :], dtype=np.float64)
    weights = P_row.reshape(shock_grids.n.size, shock_grids.q.size)

    total, outside, inside, ibp, isig2, idp, ilp = _solve_numba(
        V,
        state_grids.b,
        state_grids.d,
        state_grids.lam,
        state_grids.ze,
        shock_grids.n,
        shock_grids.q,
        sig2_grid,
        weights,
        precomp.ilo,
        precomp.w,
        ib,
        idd,
        ilam,
        ize,
        i_n,
        i_q,
        float(params.beta),
        float(params.gamma),
        float(params.kappa),
        float(params.omega),
    )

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
