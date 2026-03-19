"""Expected-value computation with ze interpolation.

Self-contained versions of EV_zeprime and EV_zeprime_preinterp,
eliminating the legacy dependency.
"""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# Interpolation helpers (inlined from legacy to avoid dependency)
# ---------------------------------------------------------------------------

def _interp_1d_scalar(xgrid: np.ndarray, yvals: np.ndarray, x: float) -> float:
    """1-D linear interpolation, allocation-free.  Clips x to grid bounds."""
    lo = xgrid[0]
    hi = xgrid[-1]
    if x <= lo:
        return float(yvals[0])
    if x >= hi:
        return float(yvals[-1])
    r = int(np.searchsorted(xgrid, x, side="right"))
    l = r - 1
    xl = xgrid[l]
    xr = xgrid[r]
    wl = (xr - x) / (xr - xl)
    return float(wl * yvals[l] + (1.0 - wl) * yvals[r])


def _V_interp_ze_only(
    V: np.ndarray,
    ze_grid: np.ndarray,
    ib: int,
    idd: int,
    ilam: int,
    ze: float,
    in_idx: int,
    iq_idx: int,
) -> float:
    """Interpolate V along ze only, given on-grid (b,d,lam) indices."""
    y = V[ib, idd, ilam, :, in_idx, iq_idx]
    return _interp_1d_scalar(ze_grid, y, ze)


# ---------------------------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------------------------

def _decode_shock(shock_idx: int, Nq: int) -> Tuple[int, int]:
    i_n = int(shock_idx // Nq)
    i_q = int(shock_idx % Nq)
    return i_n, i_q


def _row_checks(row: np.ndarray, *, atol_row_sum: float, atol_negative: float) -> None:
    if not np.isfinite(row).all():
        raise ValueError("P_joint row contains non-finite entries")
    if np.any(row < -atol_negative):
        raise ValueError("P_joint contains significantly negative probabilities")
    s = float(row.sum())
    if abs(s - 1.0) > atol_row_sum:
        raise ValueError("P_joint rows must sum to 1 (within tolerance)")


# ---------------------------------------------------------------------------
# EV_zeprime — used by saddlerefn.py
# ---------------------------------------------------------------------------

def EV_zeprime(
    V_array: np.ndarray,
    grids_dict: Dict[str, np.ndarray],
    P_joint: np.ndarray,
    state_idx_3: Tuple[int, int, int],
    *,
    ze_prime: float,
    shock_idx_current: int,
    check_stochastic: bool = True,
    atol_row_sum: float = 1e-10,
    atol_negative: float = 1e-15,
    validate: bool = False,
) -> float:
    """
    Expected continuation value with 1-D ze interpolation.

    V_array: 6D (Nb, Nd, Nlam, Nze, Nn, Nq)
    state_idx_3: (ib, id, ilam) — next-period on-grid indices
    """
    ib, idd, ilam = map(int, state_idx_3)

    V = np.asarray(V_array, dtype=np.float64)
    Nn = int(np.asarray(grids_dict["n"]).size)
    Nq = int(np.asarray(grids_dict["q"]).size)
    ze_grid = np.asarray(grids_dict["ze"], dtype=np.float64)
    Nshock = Nn * Nq
    shock_idx_current = int(shock_idx_current)
    row = np.asarray(P_joint[shock_idx_current, :], dtype=np.float64)

    if validate and check_stochastic:
        _row_checks(row, atol_row_sum=atol_row_sum, atol_negative=atol_negative)

    if np.any(row < 0.0):
        row = np.clip(row, 0.0, None)
        s = float(row.sum())
        if s > 0.0:
            row = row / s

    ev = 0.0
    for shock_idx_next in range(Nshock):
        prob = float(row[shock_idx_next])
        if prob == 0.0:
            continue
        i_n_next, i_q_next = _decode_shock(shock_idx_next, Nq)
        v_next = _V_interp_ze_only(V, ze_grid, ib, idd, ilam, float(ze_prime), i_n_next, i_q_next)
        ev += prob * float(v_next)

    return float(ev)


# ---------------------------------------------------------------------------
# EV_zeprime_preinterp — used by saddlerefwithmoreprecompute.py
# ---------------------------------------------------------------------------

def EV_zeprime_preinterp(
    V: np.ndarray,
    P_row: np.ndarray,
    ib: int,
    idd: int,
    ilam: int,
    ilo: int,
    w: float,
    Nn: int,
    Nq: int,
) -> float:
    """
    Expected continuation value using precomputed interpolation weights.

    Uses (1-w)*V[..., ilo, ...] + w*V[..., ilo+1, ...] instead of searchsorted.
    """
    Nshock = Nn * Nq
    w_left = 1.0 - w
    ilo1 = ilo + 1
    ev = 0.0
    for shock_next in range(Nshock):
        prob = float(P_row[shock_next])
        if prob == 0.0:
            continue
        i_n_next = shock_next // Nq
        i_q_next = shock_next % Nq
        yvals = V[ib, idd, ilam, :, i_n_next, i_q_next]
        v_next = w_left * float(yvals[ilo]) + w * float(yvals[ilo1])
        ev += prob * v_next
    return ev
