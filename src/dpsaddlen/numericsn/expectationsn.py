"""Expectations routines for the refactor namespace."""

from __future__ import annotations

import numpy as np

from dpsaddlen.gridsn.shocksn import shock_to_joint


def ev_zeprimetable(
    V: np.ndarray,
    Pjoint: np.ndarray,
    i_n: int,
    i_q: int,
    ibp: int,
    ilo: int,
    w: float,
) -> np.ndarray:
    """
    Vectorized expected continuation value table over (d', lam').

    Returns array with shape (Nd, Nlam) for fixed (b', ze' weights) and
    current shock (i_n, i_q).
    """
    V = np.asarray(V, dtype=np.float64)
    if V.ndim != 6:
        raise ValueError("V must be 6D with shape (Nb, Nd, Nlam, Nze, Nn, Nq)")

    Nn = V.shape[-2]
    Nq = V.shape[-1]
    if not (0 <= ilo <= V.shape[3] - 2):
        raise ValueError("ilo must satisfy 0 <= ilo <= Nze-2")
    if not (0.0 <= w <= 1.0):
        raise ValueError("w must be in [0,1]")

    shock_idx = shock_to_joint(i_n, i_q, Nq)
    P_row = np.asarray(Pjoint[shock_idx, :], dtype=np.float64)
    if P_row.size != Nn * Nq:
        raise ValueError("Pjoint row size must equal Nn*Nq")

    weights = P_row.reshape(Nn, Nq)

    v_lo = V[ibp, :, :, ilo, :, :]
    v_hi = V[ibp, :, :, ilo + 1, :, :]
    v_interp = (1.0 - w) * v_lo + w * v_hi

    ev = np.sum(v_interp * weights[None, None, :, :], axis=(2, 3))
    return np.asarray(ev, dtype=np.float64)


def ev_zeprimetable_weights(
    V: np.ndarray,
    weights: np.ndarray,
    ibp: int,
    ilo: int,
    w: float,
) -> np.ndarray:
    """
    Vectorized expected continuation value table using precomputed weights.

    weights must have shape (Nn, Nq).
    """
    V = np.asarray(V, dtype=np.float64)
    if V.ndim != 6:
        raise ValueError("V must be 6D with shape (Nb, Nd, Nlam, Nze, Nn, Nq)")
    if weights.ndim != 2:
        raise ValueError("weights must be 2D with shape (Nn, Nq)")

    if not (0 <= ilo <= V.shape[3] - 2):
        raise ValueError("ilo must satisfy 0 <= ilo <= Nze-2")
    if not (0.0 <= w <= 1.0):
        raise ValueError("w must be in [0,1]")

    v_lo = V[ibp, :, :, ilo, :, :]
    v_hi = V[ibp, :, :, ilo + 1, :, :]
    v_interp = (1.0 - w) * v_lo + w * v_hi

    ev = np.sum(v_interp * weights[None, None, :, :], axis=(2, 3))
    return np.asarray(ev, dtype=np.float64)
