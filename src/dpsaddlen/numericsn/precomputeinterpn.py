"""Interpolation and precompute utilities for the refactor namespace."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from dpsaddlen.gridsn.stategridsn import StateGridsN
from dpsaddlen.gridsn.shocksn import ShockGridsN
from dpsaddlen.modeln.paramsn import ParamsN


def ze_weights(ze_grid: np.ndarray, ze_prime_val: float) -> tuple[int, float]:
    """Compute interpolation bracket and weight for ze_prime_val."""
    grid = np.asarray(ze_grid, dtype=np.float64)
    if grid.ndim != 1 or grid.size < 2:
        raise ValueError("ze_grid must be a 1D array with at least 2 points")

    lo = float(grid[0])
    hi = float(grid[-1])

    if ze_prime_val <= lo:
        return 0, 0.0
    if ze_prime_val >= hi:
        return grid.shape[0] - 2, 1.0

    r = int(np.searchsorted(grid, ze_prime_val, side="right"))
    l = r - 1
    xl = float(grid[l])
    xr = float(grid[r])
    w = (float(ze_prime_val) - xl) / (xr - xl)
    return l, float(w)


@dataclass(frozen=True)
class ZePrecompute:
    """Precomputed interpolation weights for z_e' over (b, n, bprime, sig2)."""

    ilo: np.ndarray  # (Nb, Nn, Nb, Nsig2)
    w: np.ndarray    # (Nb, Nn, Nb, Nsig2)

    def lookup(self, ib: int, i_n: int, ibp: int, isig2: int) -> tuple[int, float]:
        return int(self.ilo[ib, i_n, ibp, isig2]), float(self.w[ib, i_n, ibp, isig2])


def build_ze_precompute(
    state_grids: StateGridsN,
    shock_grids: ShockGridsN,
    params: ParamsN,
    *,
    bprime_grid: np.ndarray | None = None,
    sig2_grid: np.ndarray | None = None,
) -> ZePrecompute:
    """
    Precompute (ilo, w) for z_e' over (b, n, bprime, sig2).

    Returns ZePrecompute with shapes (Nb, Nn, Nb, Nsig2).
    """
    b = np.asarray(state_grids.b, dtype=np.float64)
    ze_grid = np.asarray(state_grids.ze, dtype=np.float64)
    n = np.asarray(shock_grids.n, dtype=np.float64)
    bprime = np.asarray(bprime_grid if bprime_grid is not None else state_grids.b, dtype=np.float64)
    sig2 = np.asarray(sig2_grid if sig2_grid is not None else state_grids.sig2, dtype=np.float64)

    if ze_grid.ndim != 1 or ze_grid.size < 2:
        raise ValueError("ze grid must be 1D with at least 2 points")

    Nb = b.size
    Nn = n.size
    Nbp = bprime.size
    Nsig2 = sig2.size

    b_b = b[:, None, None, None]
    n_b = n[None, :, None, None]
    bp_b = bprime[None, None, :, None]
    s2_b = sig2[None, None, None, :]

    ze_prime = (b_b - params.beta * bp_b) + params.omega * s2_b * (n_b - bp_b)
    z_flat = ze_prime.reshape(-1)

    r = np.searchsorted(ze_grid, z_flat, side="right")
    ilo = r - 1
    ilo = np.clip(ilo, 0, ze_grid.size - 2)

    z_lo = ze_grid[ilo]
    z_hi = ze_grid[ilo + 1]
    w = (z_flat - z_lo) / (z_hi - z_lo)

    w = np.clip(w, 0.0, 1.0)

    ilo = ilo.reshape(Nb, Nn, Nbp, Nsig2)
    w = w.reshape(Nb, Nn, Nbp, Nsig2)

    max_ilo = ze_grid.size - 2
    if max_ilo <= np.iinfo(np.int16).max:
        ilo = ilo.astype(np.int16)
    else:
        ilo = ilo.astype(np.int32)
    w = w.astype(np.float64)

    return ZePrecompute(ilo=ilo, w=w)
