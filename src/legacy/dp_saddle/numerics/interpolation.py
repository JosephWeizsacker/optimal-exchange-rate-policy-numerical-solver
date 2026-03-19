from __future__ import annotations

import numpy as np
from legacy.dp_saddle.grids.grids import Grids


def _grid(grids, key: str):
    return grids[key] if isinstance(grids, dict) else getattr(grids, key)


def _clip(x: float, lo: float, hi: float) -> float:
    return float(min(max(x, lo), hi))

def interp_1d(xgrid: np.ndarray, yvals: np.ndarray, x: float) -> float:
    """
    Linear interpolation on a strictly increasing grid.
    Clips x to [xgrid[0], xgrid[-1]].

    xgrid: (N,)
    yvals: (N,)
    """
    x = _clip(x, xgrid[0], xgrid[-1])

    # Find right index r such that xgrid[r-1] <= x <= xgrid[r]
    r = int(np.searchsorted(xgrid, x, side="right"))
    if r == 0:
        return float(yvals[0])
    if r >= xgrid.size:
        return float(yvals[-1])

    l = r - 1
    xl, xr = xgrid[l], xgrid[r]
    wl = (xr - x) / (xr - xl)
    wr = 1.0 - wl
    return float(wl * yvals[l] + wr * yvals[r])


def _V_interp_ze_only_indices(
    V: np.ndarray,
    grids: Grids | dict,
    ib: int,
    idd: int,
    ilam: int,
    ze: float,
    in_idx: int,
    iq_idx: int,
) -> float:
    """
    Fast path: assume b,d,lam are exactly on-grid indices (ib, idd, ilam).
    Only interpolate along ze dimension.

    V shape: (Nb, Nd, Nlam, Nze, Nn, Nq)
    """
    # Slice the ze line at fixed (b,d,lam,shock)
    y = V[ib, idd, ilam, :, in_idx, iq_idx]  # (Nze,)
    return interp_1d(_grid(grids, "ze"), y, ze)


def V_interp_ze_only(
    V: np.ndarray,
    grids: Grids | dict,
    ib: int,
    idd: int,
    ilam: int,
    ze: float,
    in_idx: int = 0,
    iq_idx: int = 0,
) -> float:
    """
    Interpolate only along ze for on-grid (b,d,lam) indices.
    Accepts either a Grids instance or a grids dict.
    """
    return _V_interp_ze_only_indices(V, grids, ib, idd, ilam, ze, in_idx, iq_idx)

# ---------------------------------------------------------------------------
# HOT-PATH scalar interpolation (phase-1 refactor)
# ---------------------------------------------------------------------------
# These functions are called millions of times in the innermost solver loop.
# They MUST NOT call np.asarray, reshape, _as_float, _clip, or any generic
# conversion helper.  All inputs are assumed to be plain Python float / int
# and contiguous float64 numpy arrays already validated by the caller.
# ---------------------------------------------------------------------------

def interp_1d_scalar(xgrid: np.ndarray, yvals: np.ndarray, x: float) -> float:
    """
    HOT-PATH 1-D linear interpolation — allocation-free.

    Assumes:
        * xgrid is a 1-D float64 C-contiguous, strictly increasing array.
        * yvals is a 1-D float64 array of the same length.
        * x is a plain Python float.
    Clips x to [xgrid[0], xgrid[-1]] inline (no helper call).
    """
    lo = xgrid[0]
    hi = xgrid[-1]
    if x <= lo:
        return float(yvals[0])
    if x >= hi:
        return float(yvals[-1])

    # searchsorted is the one numpy call we keep — it is O(log N).
    r = int(np.searchsorted(xgrid, x, side="right"))
    # After clip x to (lo, hi) open bounds, r is in [1, N-1].
    l = r - 1
    xl = xgrid[l]
    xr = xgrid[r]
    wl = (xr - x) / (xr - xl)
    return float(wl * yvals[l] + (1.0 - wl) * yvals[r])