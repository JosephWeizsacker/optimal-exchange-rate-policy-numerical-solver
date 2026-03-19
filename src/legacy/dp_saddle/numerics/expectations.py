from __future__ import annotations

from typing import Dict, Tuple

import numpy as np

from legacy.dp_saddle.numerics.interpolation import V_interp_ze_only, interp_1d_scalar


def _as_1d(x: np.ndarray, name: str) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be a 1D array")
    return arr


def _validate_grids(grids_dict: Dict[str, np.ndarray]) -> Tuple[int, int]:
    """
    Validate required grids and return (Nn, Nq).
    """
    required = ("b", "d", "lam", "ze", "n", "q")
    for k in required:
        if k not in grids_dict:
            raise KeyError(f"grids_dict missing required key '{k}'")

    Nn = int(_as_1d(grids_dict["n"], "n").size)
    Nq = int(_as_1d(grids_dict["q"], "q").size)
    if Nn < 1 or Nq < 1:
        raise ValueError("n and q grids must be non-empty")
    return Nn, Nq


def _validate_p_joint(P_joint: np.ndarray, Nn: int, Nq: int) -> None:
    P = np.asarray(P_joint, dtype=np.float64)
    if P.ndim != 2 or P.shape[0] != P.shape[1]:
        raise ValueError("P_joint must be a square 2D array")
    if P.shape[0] != Nn * Nq:
        raise ValueError(
            f"P_joint shape {P.shape} inconsistent with Nn*Nq={Nn*Nq} "
            f"(Nn={Nn}, Nq={Nq})"
        )


def _decode_shock(shock_idx: int, Nq: int) -> Tuple[int, int]:
    """
    Kronecker indexing consistent with P_joint = kron(Pn, Pq):

        shock_idx = i_n * Nq + i_q

    where q is the "fast" index. This matches numpy.kron ordering.
    """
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


def validate_expectations_inputs(
    V_array: np.ndarray,
    grids_dict: Dict[str, np.ndarray],
    P_joint: np.ndarray,
    *,
    check_stochastic: bool = True,
    atol_row_sum: float = 1e-10,
    atol_negative: float = 1e-15,
) -> Tuple[int, int]:
    """
    One-time validation for EV computations.

    Returns:
        (Nn, Nq)
    """
    Nn, Nq = _validate_grids(grids_dict)
    _validate_p_joint(P_joint, Nn, Nq)

    V = np.asarray(V_array, dtype=np.float64)
    if V.ndim != 6:
        raise ValueError(
            "V_array must be 6D with shape (Nb, Nd, Nlam, Nze, Nn, Nq). "
            f"Got ndim={V.ndim}, shape={V.shape}."
        )
    if V.shape[-2] != Nn or V.shape[-1] != Nq:
        raise ValueError(
            "V_array last two dims must match (Nn, Nq) from grids_dict. "
            f"Got V.shape[-2:]={V.shape[-2:]}, expected ({Nn}, {Nq})."
        )

    if check_stochastic:
        Nshock = Nn * Nq
        for s in range(Nshock):
            row = np.asarray(P_joint[s, :], dtype=np.float64)
            _row_checks(row, atol_row_sum=atol_row_sum, atol_negative=atol_negative)

    return Nn, Nq


def EV(
    V_array: np.ndarray,
    grids_dict: Dict[str, np.ndarray],
    P_joint: np.ndarray,
    state_idx: Tuple[int, int, int, int],
    shock_idx_current: int,
    *,
    check_stochastic: bool = True,
    atol_row_sum: float = 1e-10,
    atol_negative: float = 1e-15,
) -> float:
    """
    Expected continuation value at a *current grid node* (ib, id, ilam, ize).

    This is a compatibility helper: it uses ze_current = grids['ze'][ize]
    and then calls EV_zeprime(..., ze_prime=ze_current, ...).

    Shocks are ONLY (n, q). ze is an endogenous continuous state.
    Interpolation is ONLY 1D in ze via V_interp_ze_only.
    """
    if not isinstance(state_idx, tuple) or len(state_idx) != 4:
        raise ValueError("state_idx must be a tuple (i_b, i_d, i_lam, i_ze)")

    ib, idd, ilam, ize = map(int, state_idx)
    ze_grid = _as_1d(grids_dict["ze"], "ze")
    ze_current = float(ze_grid[ize])

    return EV_zeprime(
        V_array,
        grids_dict,
        P_joint,
        (ib, idd, ilam),
        ze_prime=ze_current,
        shock_idx_current=int(shock_idx_current),
        check_stochastic=check_stochastic,
        atol_row_sum=atol_row_sum,
        atol_negative=atol_negative,
        validate=True,
    )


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
    Main EV used by the Bellman/solver.

    REQUIREMENT (strict):
        V_array must be 6D with shape (Nb, Nd, Nlam, Nze, Nn, Nq).

    Computes:
        sum_{n',q'} P_joint[shock_current, shock_next] * V(ib, id, ilam, ze_prime; n', q')

    where shock_next is decoded as:
        (i_n_next, i_q_next) with shock_next = i_n_next*Nq + i_q_next.

    ze is an endogenous continuous state. Interpolation is ONLY 1D in ze
    via V_interp_ze_only.

    If validate=True, this function performs the same grid/V/transition
    checks as the original implementation. If validate=False, all checks
    are skipped (assumes pre-validation upstream).
    """
    if not isinstance(state_idx_3, tuple) or len(state_idx_3) != 3:
        raise ValueError("state_idx_3 must be a tuple (i_b, i_d, i_lam)")

    ib, idd, ilam = map(int, state_idx_3)

    if validate:
        # Validate shock grids + transition matrix dimensions
        Nn, Nq = _validate_grids(grids_dict)
        _validate_p_joint(P_joint, Nn, Nq)

        # Enforce strict 6D V storage: (Nb, Nd, Nlam, Nze, Nn, Nq)
        V = np.asarray(V_array, dtype=np.float64)
        if V.ndim != 6:
            raise ValueError(
                "V_array must be 6D with shape (Nb, Nd, Nlam, Nze, Nn, Nq). "
                f"Got ndim={V.ndim}, shape={V.shape}."
            )
        if V.shape[-2] != Nn or V.shape[-1] != Nq:
            raise ValueError(
                "V_array last two dims must match (Nn, Nq) from grids_dict. "
                f"Got V.shape[-2:]={V.shape[-2:]}, expected ({Nn}, {Nq})."
            )

        Nshock = Nn * Nq
        shock_idx_current = int(shock_idx_current)
        if not (0 <= shock_idx_current < Nshock):
            raise ValueError("shock_idx_current out of bounds for P_joint")

        row = np.asarray(P_joint[shock_idx_current, :], dtype=np.float64)

        if check_stochastic:
            _row_checks(row, atol_row_sum=atol_row_sum, atol_negative=atol_negative)
    else:
        V = np.asarray(V_array, dtype=np.float64)
        Nn = int(np.asarray(grids_dict["n"]).size)
        Nq = int(np.asarray(grids_dict["q"]).size)
        Nshock = Nn * Nq
        shock_idx_current = int(shock_idx_current)
        row = np.asarray(P_joint[shock_idx_current, :], dtype=np.float64)

    # Clean tiny negatives, then renormalize (helps with numerical noise).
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

        v_next = V_interp_ze_only(
            V,
            grids_dict,
            ib,
            idd,
            ilam,
            float(ze_prime),
            in_idx=i_n_next,
            iq_idx=i_q_next,
        )
        ev += prob * float(v_next)

    return float(ev)


# ---------------------------------------------------------------------------
# HOT-PATH expected-value computation (phase-1 refactor)
# ---------------------------------------------------------------------------
# EV_zeprime_fast is called once per (bprime, sig2) pair inside the solver.
# It MUST NOT call _validate_grids, _validate_p_joint, _row_checks, or
# np.asarray on V/P_joint.  All inputs are pre-validated by the solver
# before the control-grid loop begins.
# ---------------------------------------------------------------------------

def EV_zeprime_fast(
    V: np.ndarray,
    ze_grid: np.ndarray,
    P_row: np.ndarray,
    ib: int,
    idd: int,
    ilam: int,
    ze_prime_val: float,
    Nn: int,
    Nq: int,
) -> float:
    """
    HOT-PATH expected continuation value — allocation-free.

    Computes the same quantity as ``EV_zeprime`` but skips all validation.

    Assumes (caller guarantees):
        * V is a 6-D float64 array (Nb, Nd, Nlam, Nze, Nn, Nq).
        * ze_grid is a 1-D float64 sorted array.
        * P_row is P_joint[shock_current, :], 1-D float64, length Nn*Nq,
          already cleaned (non-negative, sums to 1).
        * ib, idd, ilam are valid indices into dim 0..2 of V.
        * ze_prime_val is a plain Python float.
    """
    Nshock = Nn * Nq
    ev = 0.0
    for shock_next in range(Nshock):
        prob = float(P_row[shock_next])
        if prob == 0.0:
            continue

        i_n_next = shock_next // Nq
        i_q_next = shock_next % Nq

        # Inline the 1-D ze interpolation: V[ib, idd, ilam, :, in', iq']
        yvals = V[ib, idd, ilam, :, i_n_next, i_q_next]
        v_next = interp_1d_scalar(ze_grid, yvals, ze_prime_val)
        ev += prob * v_next

    return ev


# ---------------------------------------------------------------------------
# HOT-PATH expected-value computation with precomputed weights (phase 3)
# ---------------------------------------------------------------------------
# EV_zeprime_preinterp eliminates ALL searchsorted / interp_1d_scalar calls.
# The caller computes (ilo, w) once via ze_interp_weights() and passes them
# in.  The inner shock loop then does a single weighted V lookup per shock
# state — no function calls, no numpy overhead.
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
    HOT-PATH expected continuation value using precomputed interp weights.

    Instead of ``interp_1d_scalar(ze_grid, yvals, ze_prime_val)`` per shock,
    uses ``(1-w)*V[..., ilo, ...] + w*V[..., ilo+1, ...]`` directly.

    Assumes (caller guarantees):
        * V is a 6-D float64 array (Nb, Nd, Nlam, Nze, Nn, Nq).
        * P_row is the cleaned P_joint row, length Nn*Nq.
        * ilo, w come from ``ze_interp_weights(ze_grid, ze_prime_val)``.
        * 0 <= ilo <= Nze-2, 0 <= w <= 1.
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

        # Use 1D view (cheap) then scalar access, NOT 6D scalar indexing
        yvals = V[ib, idd, ilam, :, i_n_next, i_q_next]
        v_next = w_left * float(yvals[ilo]) + w * float(yvals[ilo1])
        ev += prob * v_next

    return ev
