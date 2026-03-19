"""
Phase-3 precomputed interpolation weights for ze'.

Instead of calling searchsorted inside every EV shock-loop iteration,
compute (ilo, w) once from (ze_grid, ze_prime_val) and reuse across
all shock states.

    interp_value = (1 - w) * y[ilo] + w * y[ilo + 1]

Edge behaviour matches interp_1d_scalar exactly:
    ze' <= ze_grid[0]  ->  ilo=0, w=0.0   ->  y[0]
    ze' >= ze_grid[-1] ->  ilo=N-2, w=1.0 ->  y[N-1]
"""

from __future__ import annotations

import numpy as np


def ze_interp_weights(ze_grid: np.ndarray, ze_prime_val: float) -> tuple:
    """
    HOT-PATH: compute interpolation bracket and weight for *ze_prime_val*.

    Returns
    -------
    (ilo, w) : (int, float)
        ilo  -- left bracket index, 0 <= ilo <= N-2
        w    -- weight on the *right* neighbour, 0 <= w <= 1

    So the interpolated value for any y array of length N is:
        (1 - w) * y[ilo] + w * y[ilo + 1]

    Assumes
    -------
    * ze_grid is 1-D float64, strictly increasing, length >= 2.
    * ze_prime_val is a plain Python float.
    """
    lo = ze_grid[0]
    hi = ze_grid[-1]

    if ze_prime_val <= lo:
        return 0, 0.0
    if ze_prime_val >= hi:
        return ze_grid.shape[0] - 2, 1.0

    r = int(np.searchsorted(ze_grid, ze_prime_val, side="right"))
    l = r - 1
    xl = ze_grid[l]
    xr = ze_grid[r]
    w = (ze_prime_val - xl) / (xr - xl)
    return l, float(w)
