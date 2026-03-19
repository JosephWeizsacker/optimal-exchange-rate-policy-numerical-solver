from __future__ import annotations

from typing import Mapping, Optional, Tuple

import numpy as np

from legacy.dp_saddle.model.parameters import Params
from legacy.dp_saddle.numerics.expectations import EV_zeprime
from legacy.dp_saddle.numerics.state_update import ze_prime


def _f(d: Mapping[str, float], key: str) -> float:
    if key not in d:
        raise KeyError(f"Missing key '{key}'")
    return float(np.asarray(d[key]).reshape(()))


def _find_grid_index(grid: np.ndarray, value: float, name: str) -> int:
    """Find the index of *value* in a sorted state grid.

    The value must match a grid point within floating-point tolerance.
    Used to map a control value (e.g. bprime) to the corresponding
    state-grid index when the caller does not supply explicit indices.
    """
    arr = np.asarray(grid, dtype=np.float64)
    idx = int(np.argmin(np.abs(arr - value)))
    if abs(float(arr[idx]) - value) > 1e-12:
        raise ValueError(
            f"Control value {name}={value} does not match any point on the "
            f"state grid.  Grid = {arr.tolist()}"
        )
    return idx


def bellman_outside(state: Mapping[str, float], params: Params) -> float:
    """
    Term outside the min/max in Eq. (4):
        (1-gamma) * d/(1+d) * ze^2
    Depends only on current state.
    """
    d = _f(state, "d")
    ze = _f(state, "ze")

    if d <= -1.0:
        raise ValueError("d must satisfy d > -1.")

    gamma = float(params.gamma)
    frac = d / (1.0 + d)
    return float((1.0 - gamma) * frac * (ze**2))


def bellman_inside_from_EV(
    state: Mapping[str, float],
    controls: Mapping[str, float],
    params: Params,
    *,
    ze_prime_val: float,
    EV_next: float,
) -> float:
    """
    Control-dependent 'inside' term in Eq. (4), given ze' and EV_next.
    This is the piece you maximize/minimize over controls.

    IMPORTANT: This function does not compute ze' or EV_next; it just uses them.
    """
    b = _f(state, "b")
    d = _f(state, "d")
    lam = _f(state, "lam")
    ze = _f(state, "ze")
    q = _f(state, "q")

    bprime = _f(controls, "bprime")
    sig2 = _f(controls, "sig2")
    dprime = _f(controls, "dprime")
    lamprime = _f(controls, "lamprime")

    if d <= -1.0:
        raise ValueError("d must satisfy d > -1.")
    if sig2 < 0.0:
        raise ValueError("sig2 (=sigma^2) must satisfy sig2 >= 0.")

    beta = float(params.beta)
    gamma = float(params.gamma)
    kappa = float(params.kappa)

    frac = d / (1.0 + d)

    x = b - beta * bprime
    y = b - beta * bprime - q

    # sigma^4 = (sigma^2)^2 = sig2^2
    inside = (
        gamma * (x**2)
        + (1.0 - gamma) * frac * (y**2)
        - ((2.0 * (1.0 - gamma) * frac * ze) + lam) * x
        - beta * (1.0 - gamma) * dprime * sig2
        - (kappa / 2.0) * (lamprime**2 + dprime**2 - (sig2**2))
        + beta * lamprime * float(ze_prime_val)
        + beta * float(EV_next)
    )
    return float(inside)


def bellman_parts(
    V: np.ndarray,
    grids: Mapping[str, np.ndarray],
    P_joint: np.ndarray,
    params: Params,
    state_idx: Tuple[int, int, int, int],
    shock_idx: int,
    state: Mapping[str, float],
    controls: Mapping[str, float],
    *,
    check_stochastic: bool = True,
    validate: bool = True,
    next_state_idx_3: Optional[Tuple[int, int, int]] = None,
) -> Tuple[float, float, float]:
    """
    Compute (outside, inside, total) for Eq. (4) at a given state and controls.

    - outside depends only on current state (constant in controls)
    - inside depends on controls and includes beta*E[V(...)] evaluated at ze'
    - total = outside + inside

    The continuation value beta * E[V(b', d', lam', ze'; n', q')] is evaluated
    at the *next-state* grid indices (ibp, idp, ilp), NOT the current-state
    indices.

    Parameters
    ----------
    next_state_idx_3 : (ibp, idp, ilp), optional
        Grid indices for the chosen next state (b', d', lambda').
        When provided, these are used directly for the continuation-value
        lookup ``V[ibp, idp, ilp, ze', n', q']``.
        When ``None`` (default), the indices are inferred by matching the
        control values (bprime, dprime, lamprime) to the state grids.
        This requires that control values lie exactly on the state grid.
    """
    outside = bellman_outside(state, params)

    # deterministic endogenous transition for ze'
    b = _f(state, "b")
    n = _f(state, "n")
    bprime = _f(controls, "bprime")
    sig2 = _f(controls, "sig2")
    dprime = _f(controls, "dprime")
    lamprime = _f(controls, "lamprime")

    ze_p = ze_prime(b=b, bprime=bprime, n=n, sig2=sig2, params=params)

    # Determine next-state grid indices for (b', d', lam').
    # The continuation value must be evaluated at V[ibp, idp, ilp, ze', ...].
    if next_state_idx_3 is not None:
        ibp, idp, ilp = next_state_idx_3
    else:
        ibp = _find_grid_index(grids["b"], bprime, "bprime")
        idp = _find_grid_index(grids["d"], dprime, "dprime")
        ilp = _find_grid_index(grids["lam"], lamprime, "lamprime")

    EV_next = EV_zeprime(
        V_array=V,
        grids_dict=dict(grids),
        P_joint=P_joint,
        state_idx_3=(ibp, idp, ilp),
        ze_prime=float(ze_p),
        shock_idx_current=int(shock_idx),
        check_stochastic=check_stochastic,
        validate=validate,
    )

    inside = bellman_inside_from_EV(
        state,
        controls,
        params,
        ze_prime_val=ze_p,
        EV_next=EV_next,
    )

    total = outside + inside
    return float(outside), float(inside), float(total)


def bellman_rhs(
    V: np.ndarray,
    grids: Mapping[str, np.ndarray],
    P_joint: np.ndarray,
    params: Params,
    state_idx: Tuple[int, int, int, int],
    shock_idx: int,
    state: Mapping[str, float],
    controls: Mapping[str, float],
) -> float:
    """Convenience wrapper returning the full RHS value."""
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
        validate=True,
    )
    return float(total)


# ---------------------------------------------------------------------------
# HOT-PATH Bellman computation (phase-1 refactor)
# ---------------------------------------------------------------------------
# bellman_total_scalar is the fast counterpart of bellman_parts + bellman_rhs.
# It operates entirely on pre-extracted Python floats and MUST NOT call _f,
# np.asarray, reshape, or any generic conversion helper.
# ---------------------------------------------------------------------------

def bellman_total_scalar(
    b: float,
    d: float,
    lam: float,
    ze: float,
    q: float,
    bprime: float,
    sig2: float,
    dprime: float,
    lamprime: float,
    ze_prime_val: float,
    EV_next: float,
    beta: float,
    gamma: float,
    kappa: float,
) -> tuple:
    """
    HOT-PATH Bellman RHS — allocation-free, pure scalar arithmetic.

    Returns ``(outside, inside, total)`` identical to ``bellman_parts``, but
    expects all inputs as plain Python floats (no dicts, no numpy arrays
    except those already consumed upstream).

    Assumes (caller guarantees):
        * d > -1, sig2 >= 0  (no checks performed).
        * ze_prime_val and EV_next already computed upstream.
    """
    # --- outside ---
    frac = d / (1.0 + d)
    outside = (1.0 - gamma) * frac * (ze * ze)

    # --- inside ---
    x = b - beta * bprime
    y = x - q  # = b - beta*bprime - q

    inside = (
        gamma * (x * x)
        + (1.0 - gamma) * frac * (y * y)
        - ((2.0 * (1.0 - gamma) * frac * ze) + lam) * x
        - beta * (1.0 - gamma) * dprime * sig2
        - (kappa * 0.5) * (lamprime * lamprime + dprime * dprime - sig2 * sig2)
        + beta * lamprime * ze_prime_val
        + beta * EV_next
    )

    return outside, inside, outside + inside
