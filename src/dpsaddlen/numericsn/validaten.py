"""Validation helpers for the refactor namespace."""

from __future__ import annotations

import numpy as np

from dpsaddlen.gridsn.stategridsn import StateGridsN
from dpsaddlen.gridsn.shocksn import ShockGridsN


def validate_shapes(V: np.ndarray, state_grids: StateGridsN, shock_grids: ShockGridsN) -> None:
    V = np.asarray(V)
    if V.ndim != 6:
        raise ValueError("V must be 6D with shape (Nb, Nd, Nlam, Nze, Nn, Nq)")
    expected = (
        state_grids.b.size,
        state_grids.d.size,
        state_grids.lam.size,
        state_grids.ze.size,
        shock_grids.n.size,
        shock_grids.q.size,
    )
    if V.shape != expected:
        raise ValueError(f"V.shape {V.shape} does not match expected {expected}")
    if V.dtype != np.float64:
        raise ValueError("V must be float64")
    if not V.flags["C_CONTIGUOUS"]:
        raise ValueError("V must be C-contiguous")
