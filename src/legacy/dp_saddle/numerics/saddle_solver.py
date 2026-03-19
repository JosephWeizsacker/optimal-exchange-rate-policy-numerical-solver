from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Mapping, Optional, Tuple

import numpy as np

from legacy.dp_saddle.model.parameters import Params
from legacy.dp_saddle.numerics.bellman import bellman_parts
from legacy.dp_saddle.numerics.expectations import EV_zeprime_fast, EV_zeprime_preinterp
from legacy.dp_saddle.numerics.interp_precompute import ze_interp_weights


@dataclass(frozen=True)
class SaddleResult:
    """Discrete saddle result at a single state."""
    value_total: float
    outside: float
    inside: float

    # chosen controls (outer min, inner max)
    bprime: float
    sig2: float
    dprime: float
    lamprime: float

    # indices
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


def default_sig2_grid(params: Params) -> np.ndarray:
    return np.linspace(params.sig2_min, params.sig2_max, params.sig2_size, dtype=np.float64)


def _assert_control_grid_matches_state(
    control_grid: np.ndarray, state_grid: np.ndarray, name: str
) -> None:
    """Raise ``ValueError`` if a control grid differs from the state grid.

    The solver uses control-grid indices as direct look-up indices into the
    value function V(b, d, lam, ...).  This is only valid when the control
    grid is identical to the state grid.  If they differ, the index
    mapping is invalid and produces silently wrong continuation values.
    """
    if control_grid.shape != state_grid.shape or not np.allclose(
        control_grid, state_grid, atol=1e-14
    ):
        raise ValueError(
            f"Control grid '{name}' must be identical to the state grid. "
            f"Custom control grids with different points are not supported; "
            f"the solver requires exact grid-to-grid index mapping. "
            f"Control grid = {control_grid.tolist()}, "
            f"state grid = {state_grid.tolist()}"
        )


def _validate_sig2_nonneg(sig2_grid: np.ndarray) -> None:
    """Raise ``ValueError`` if any element of sig2_grid is negative."""
    if np.any(sig2_grid < 0.0):
        raise ValueError(
            f"sig2_grid contains negative values, violating sigma^2 >= 0. "
            f"sig2_grid = {sig2_grid.tolist()}"
        )


def solve_saddle_single_state(
    V: np.ndarray,
    grids: Mapping[str, np.ndarray],
    P_joint: np.ndarray,
    params: Params,
    state_idx: Tuple[int, int, int, int],
    shock_idx: int,
    *,
    control_grids: Optional[Dict[str, np.ndarray]] = None,
    return_bruteforce_value: bool = False,
    validate_ev: bool = True,
) -> Tuple[SaddleResult, Optional[float]]:
    """
    Solve at one state:
        min_{b', sig2} max_{d', lam'}  TOTAL Bellman RHS

    The continuation value beta * E[V(b', d', lam', ze'; n', q')] is
    evaluated at the *next-state* grid indices (ibp, idp, ilp) for each
    candidate control combination.

    Control grids for bprime, dprime, lamprime must be identical to the
    corresponding state grids (grids["b"], grids["d"], grids["lam"]) so
    that control-grid indices can be used directly as V-lookup indices.

    Returns (result, brute_force_total_or_None).
    """
    # Construct state from state_idx and grids
    i_b, i_d, i_lam, i_ze = map(int, state_idx)

    # Decode current shock state from shock_idx
    # shock_idx represents the joint (n,q) shock in {0, ..., Nn*Nq-1}
    # using Kronecker indexing: shock_idx = i_n * Nq + i_q
    Nn = grids["n"].size
    Nq = grids["q"].size
    i_n_cur = shock_idx // Nq
    i_q_cur = shock_idx % Nq

    state = {
        'b': float(grids['b'][i_b]),
        'd': float(grids['d'][i_d]),
        'lam': float(grids['lam'][i_lam]),
        'ze': float(grids['ze'][i_ze]),
        'n': float(grids['n'][i_n_cur]),
        'q': float(grids['q'][i_q_cur]),
    }

    if control_grids is None:
        control_grids = {}

    bprime_grid = _as_1d(control_grids.get("bprime", grids["b"]), "bprime_grid")
    dprime_grid = _as_1d(control_grids.get("dprime", grids["d"]), "dprime_grid")
    lamprime_grid = _as_1d(control_grids.get("lamprime", grids["lam"]), "lamprime_grid")
    sig2_grid = _as_1d(control_grids.get("sig2", default_sig2_grid(params)), "sig2_grid")

    # --- Safety: control grids must equal state grids ---
    _assert_control_grid_matches_state(bprime_grid, np.asarray(grids["b"], dtype=np.float64), "bprime")
    _assert_control_grid_matches_state(dprime_grid, np.asarray(grids["d"], dtype=np.float64), "dprime")
    _assert_control_grid_matches_state(lamprime_grid, np.asarray(grids["lam"], dtype=np.float64), "lamprime")
    _validate_sig2_nonneg(sig2_grid)

    best_outer_total = np.inf
    best_choice = None  # (ibp, isig2, idp, ilp, outside, inside, total, dprime, lamprime)

    for ibp, bprime in enumerate(bprime_grid):
        for isig2, sig2 in enumerate(sig2_grid):

            # inner max over total (same argmax as inside)
            best_inner_total = -np.inf
            best_inner = None  # (idp, ilp, dprime, lamprime, outside, inside, total)

            for idp, dprime in enumerate(dprime_grid):
                for ilp, lamprime in enumerate(lamprime_grid):
                    controls = {
                        "bprime": float(bprime),
                        "sig2": float(sig2),
                        "dprime": float(dprime),
                        "lamprime": float(lamprime),
                    }

                    outside, inside, total = bellman_parts(
                        V=V,
                        grids=grids,
                        P_joint=P_joint,
                        params=params,
                        state_idx=state_idx,
                        shock_idx=shock_idx,
                        state=state,
                        controls=controls,
                        check_stochastic=True,
                        validate=validate_ev,
                        next_state_idx_3=(ibp, idp, ilp),
                    )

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
                raise RuntimeError("Inner maximization evaluated no candidates.")

            # outer min over achieved inner max
            if best_inner_total < best_outer_total:
                best_outer_total = float(best_inner_total)
                idp, ilp, dprime, lamprime, outside, inside, total = best_inner
                best_choice = (ibp, isig2, idp, ilp, outside, inside, total, dprime, lamprime)

    if best_choice is None:
        raise RuntimeError("Outer minimization evaluated no candidates.")

    ibp, isig2, idp, ilp, outside, inside, total, dprime, lamprime = best_choice

    res = SaddleResult(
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

    brute_force_val = None
    if return_bruteforce_value:
        brute_force_val = brute_force_minmax_total(
            V=V,
            grids=grids,
            P_joint=P_joint,
            params=params,
            state_idx=state_idx,
            shock_idx=shock_idx,
            state=state,
            control_grids={
                "bprime": bprime_grid,
                "sig2": sig2_grid,
                "dprime": dprime_grid,
                "lamprime": lamprime_grid,
            },
        )

    return res, brute_force_val


def brute_force_minmax_total(
    V: np.ndarray,
    grids: Mapping[str, np.ndarray],
    P_joint: np.ndarray,
    params: Params,
    state_idx: Tuple[int, int, int, int],
    shock_idx: int,
    state: Mapping[str, float],
    *,
    control_grids: Dict[str, np.ndarray],
) -> float:
    """
    Reference brute-force:
        min_{b',sig2} max_{d',lam'} total
    """
    bprime_grid = _as_1d(control_grids["bprime"], "bprime_grid")
    sig2_grid = _as_1d(control_grids["sig2"], "sig2_grid")
    dprime_grid = _as_1d(control_grids["dprime"], "dprime_grid")
    lamprime_grid = _as_1d(control_grids["lamprime"], "lamprime_grid")

    best_outer = np.inf
    for bprime in bprime_grid:
        for sig2 in sig2_grid:
            best_inner = -np.inf
            for dprime in dprime_grid:
                for lamprime in lamprime_grid:
                    controls = {
                        "bprime": float(bprime),
                        "sig2": float(sig2),
                        "dprime": float(dprime),
                        "lamprime": float(lamprime),
                    }
                    _, _, total = bellman_parts(
                        V=V,
                        grids=grids,
                        P_joint=P_joint,
                        params=params,
                        state_idx=state_idx,
                        shock_idx=shock_idx,
                        state=state,
                        controls=controls,
                        check_stochastic=True,
                    )
                    if total > best_inner:
                        best_inner = float(total)
            if best_inner < best_outer:
                best_outer = float(best_inner)
    return float(best_outer)


# ---------------------------------------------------------------------------
# HOT-PATH saddle-point solver (phase-1 refactor)
# ---------------------------------------------------------------------------
# solve_saddle_single_state_fast is the fast counterpart of
# solve_saddle_single_state.  It pre-extracts all scalars and array slices
# once and uses pure-scalar arithmetic in the inner loops.
#
# CORRECTNESS NOTE (EV index fix):
# The continuation value  beta * E[V(b', d', lam', ze'; n', q')]  must be
# evaluated at the *next-state* grid indices (ibp, idp, ilp).  The
# z-interpolation weights (ilo, w_interp) still depend only on (bprime, sig2)
# and are computed once per (bprime, sig2) pair for performance, but the
# EV_zeprime_preinterp call is inside the (dprime, lamprime) loop so that
# (idp, ilp) vary correctly.
#
# Key performance wins retained:
# 1. No dict creation per control combination.
# 2. z-interp weights computed once per (bprime, sig2).
# 3. No _f / np.asarray / reshape in the inner loop.
# 4. No validation per call (grids, P_joint, V validated once upfront).
# ---------------------------------------------------------------------------

def build_precomputed(
    grids: Mapping[str, np.ndarray],
    P_joint: np.ndarray,
    params: Params,
    *,
    control_grids: Optional[Dict[str, np.ndarray]] = None,
) -> Dict:
    """
    Pre-build all arrays and scalars that are constant across states.
    Pass the returned dict as ``_precomputed`` to ``solve_saddle_single_state_fast``
    to avoid redundant per-state allocation.

    Control grids for bprime, dprime, lamprime must be identical to the
    corresponding state grids so that control-grid indices can be used
    directly as V-lookup indices.
    """
    if control_grids is None:
        control_grids = {}

    Nn = grids["n"].size
    Nq = grids["q"].size
    Nshock = Nn * Nq

    bprime_grid = np.asarray(control_grids.get("bprime", grids["b"]), dtype=np.float64)
    dprime_grid = np.asarray(control_grids.get("dprime", grids["d"]), dtype=np.float64)
    lamprime_grid = np.asarray(control_grids.get("lamprime", grids["lam"]), dtype=np.float64)
    sig2_grid = np.asarray(control_grids.get("sig2", default_sig2_grid(params)), dtype=np.float64)
    ze_grid = np.asarray(grids["ze"], dtype=np.float64)

    # --- Safety: control grids must equal state grids ---
    _assert_control_grid_matches_state(bprime_grid, np.asarray(grids["b"], dtype=np.float64), "bprime")
    _assert_control_grid_matches_state(dprime_grid, np.asarray(grids["d"], dtype=np.float64), "dprime")
    _assert_control_grid_matches_state(lamprime_grid, np.asarray(grids["lam"], dtype=np.float64), "lamprime")
    _validate_sig2_nonneg(sig2_grid)

    # Pre-clean all P_joint rows
    P_rows = {}
    for s in range(Nshock):
        row = np.asarray(P_joint[s, :], dtype=np.float64).copy()
        if np.any(row < 0.0):
            np.clip(row, 0.0, None, out=row)
            rs = row.sum()
            if rs > 0.0:
                row /= rs
        P_rows[s] = row

    return {
        "bprime_grid": bprime_grid,
        "dprime_grid": dprime_grid,
        "lamprime_grid": lamprime_grid,
        "sig2_grid": sig2_grid,
        "ze_grid": ze_grid,
        "n_grid": np.asarray(grids["n"], dtype=np.float64),
        "q_grid": np.asarray(grids["q"], dtype=np.float64),
        "P_rows": P_rows,
        "Nn": Nn,
        "Nq": Nq,
        "beta": float(params.beta),
        "gamma": float(params.gamma),
        "kappa": float(params.kappa),
        "omega": float(params.omega),
    }


def solve_saddle_single_state_fast(
    V: np.ndarray,
    grids: Mapping[str, np.ndarray],
    P_joint: np.ndarray,
    params: Params,
    state_idx: Tuple[int, int, int, int],
    shock_idx: int,
    *,
    control_grids: Optional[Dict[str, np.ndarray]] = None,
    _precomputed: Optional[Dict] = None,
) -> Tuple[SaddleResult, None]:
    """
    HOT-PATH saddle-point solver — same result as ``solve_saddle_single_state``.

    Returns ``(SaddleResult, None)`` to match the original signature.

    The continuation value beta * E[V(b', d', lam', ze'; n', q')] is
    evaluated at the *next-state* grid indices (ibp, idp, ilp) for each
    candidate control combination.  The z-interpolation weights are
    still computed once per (bprime, sig2) for performance, but the
    EV lookup varies with (dprime, lamprime) as required by the Bellman
    equation.

    Control grids for bprime, dprime, lamprime must be identical to the
    corresponding state grids so that control-grid indices can be used
    directly as V-lookup indices.

    The optional ``_precomputed`` dict (built by ``build_precomputed``)
    eliminates redundant per-state allocation of control grids, P_joint
    rows, and parameter extraction.
    """
    i_b, i_d, i_lam, i_ze = state_idx

    # Decode current shock state from shock_idx
    # shock_idx = i_n_cur * Nq + i_q_cur
    if _precomputed is not None:
        Nn = _precomputed["Nn"]
        Nq = _precomputed["Nq"]
    else:
        Nn = grids["n"].size
        Nq = grids["q"].size

    i_n_cur = shock_idx // Nq
    i_q_cur = shock_idx % Nq

    if _precomputed is not None:
        pc = _precomputed
        b = float(grids["b"][i_b])
        d = float(grids["d"][i_d])
        lam = float(grids["lam"][i_lam])
        ze = float(grids["ze"][i_ze])
        n = float(pc["n_grid"][i_n_cur])
        q = float(pc["q_grid"][i_q_cur])
        beta = pc["beta"]
        gamma = pc["gamma"]
        kappa = pc["kappa"]
        omega = pc["omega"]
        bprime_grid = pc["bprime_grid"]
        dprime_grid = pc["dprime_grid"]
        lamprime_grid = pc["lamprime_grid"]
        sig2_grid = pc["sig2_grid"]
        ze_grid = pc["ze_grid"]
        P_row = pc["P_rows"][shock_idx]
    else:
        # --- Extract state scalars once ---
        b = float(grids["b"][i_b])
        d = float(grids["d"][i_d])
        lam = float(grids["lam"][i_lam])
        ze = float(grids["ze"][i_ze])
        n = float(grids["n"][i_n_cur])
        q = float(grids["q"][i_q_cur])

        # --- Extract params scalars once ---
        beta = float(params.beta)
        gamma = float(params.gamma)
        kappa = float(params.kappa)
        omega = float(params.omega)

        # --- Control grids ---
        if control_grids is None:
            control_grids = {}

        bprime_grid = np.asarray(
            control_grids.get("bprime", grids["b"]), dtype=np.float64
        )
        dprime_grid = np.asarray(
            control_grids.get("dprime", grids["d"]), dtype=np.float64
        )
        lamprime_grid = np.asarray(
            control_grids.get("lamprime", grids["lam"]), dtype=np.float64
        )
        sig2_grid = np.asarray(
            control_grids.get("sig2", default_sig2_grid(params)), dtype=np.float64
        )

        ze_grid = np.asarray(grids["ze"], dtype=np.float64)

        # --- Safety: control grids must equal state grids ---
        _assert_control_grid_matches_state(bprime_grid, np.asarray(grids["b"], dtype=np.float64), "bprime")
        _assert_control_grid_matches_state(dprime_grid, np.asarray(grids["d"], dtype=np.float64), "dprime")
        _assert_control_grid_matches_state(lamprime_grid, np.asarray(grids["lam"], dtype=np.float64), "lamprime")
        _validate_sig2_nonneg(sig2_grid)

        # --- Pre-extract the P_joint row and clean once ---
        P_row = np.asarray(P_joint[shock_idx, :], dtype=np.float64).copy()
        if np.any(P_row < 0.0):
            np.clip(P_row, 0.0, None, out=P_row)
            s = P_row.sum()
            if s > 0.0:
                P_row /= s

    # --- Pre-compute outside (constant across controls) ---
    frac = d / (1.0 + d)
    outside = (1.0 - gamma) * frac * (ze * ze)

    # Cache for (dprime, lamprime)-independent terms
    halfkappa = kappa * 0.5

    # --- Outer min over (bprime, sig2) ---
    best_outer_total = np.inf
    best_ibp = 0
    best_isig2 = 0
    best_idp = 0
    best_ilp = 0
    best_outside = 0.0
    best_inside = 0.0
    best_total = 0.0
    best_dprime = 0.0
    best_lamprime = 0.0

    Nbp = bprime_grid.size
    Nsig2 = sig2_grid.size
    Ndp = dprime_grid.size
    Nlp = lamprime_grid.size

    for ibp in range(Nbp):
        bprime = float(bprime_grid[ibp])

        # Parts that only depend on bprime (constant over sig2, dprime, lamprime)
        x = b - beta * bprime

        for isig2 in range(Nsig2):
            sig2 = float(sig2_grid[isig2])

            # --- ze_prime (inline, no function call) ---
            ze_p = (b - beta * bprime) + omega * sig2 * (n - bprime)

            # --- Precompute interp weights ONCE per (bprime, sig2) ---
            # These depend only on ze_p (which depends on bprime, sig2),
            # not on (dprime, lamprime).
            ilo, w_interp = ze_interp_weights(ze_grid, ze_p)

            # Base inside terms that are constant over (dprime, lamprime)
            # NOTE: does NOT include beta*EV_next — that varies with (idp, ilp).
            y = x - q
            base_no_ev = (
                gamma * (x * x)
                + (1.0 - gamma) * frac * (y * y)
                - ((2.0 * (1.0 - gamma) * frac * ze) + lam) * x
                + halfkappa * (sig2 * sig2)
            )

            # --- Inner max over (dprime, lamprime) ---
            best_inner_total = -np.inf
            inner_idp = 0
            inner_ilp = 0
            inner_dprime = 0.0
            inner_lamprime = 0.0
            inner_inside = 0.0

            for idp in range(Ndp):
                dp = float(dprime_grid[idp])
                # dprime-only terms
                dp_part = (
                    - beta * (1.0 - gamma) * dp * sig2
                    - halfkappa * (dp * dp)
                )

                for ilp in range(Nlp):
                    lp = float(lamprime_grid[ilp])
                    # lamprime-only terms
                    lp_part = (
                        - halfkappa * (lp * lp)
                        + beta * lp * ze_p
                    )

                    # --- EV at NEXT-STATE indices (ibp, idp, ilp) ---
                    # Previously this was computed once per (bprime, sig2)
                    # at CURRENT state indices (i_b, i_d, i_lam), which
                    # made EV constant w.r.t. (d', lam') — incorrect.
                    # Now EV varies with the candidate next state.
                    EV_next = EV_zeprime_preinterp(
                        V, P_row, ibp, idp, ilp, ilo, w_interp, Nn, Nq,
                    )

                    inside = base_no_ev + dp_part + lp_part + beta * EV_next
                    total = outside + inside

                    if total > best_inner_total:
                        best_inner_total = total
                        inner_idp = idp
                        inner_ilp = ilp
                        inner_dprime = dp
                        inner_lamprime = lp
                        inner_inside = inside

            # --- Outer min ---
            if best_inner_total < best_outer_total:
                best_outer_total = best_inner_total
                best_ibp = ibp
                best_isig2 = isig2
                best_idp = inner_idp
                best_ilp = inner_ilp
                best_outside = outside
                best_inside = inner_inside
                best_total = best_inner_total
                best_dprime = inner_dprime
                best_lamprime = inner_lamprime

    res = SaddleResult(
        value_total=best_total,
        outside=best_outside,
        inside=best_inside,
        bprime=float(bprime_grid[best_ibp]),
        sig2=float(sig2_grid[best_isig2]),
        dprime=best_dprime,
        lamprime=best_lamprime,
        ibprime=best_ibp,
        isig2=best_isig2,
        idprime=best_idp,
        ilamprime=best_ilp,
    )

    return res, None
