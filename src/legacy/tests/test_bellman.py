import numpy as np
import pytest

from legacy.dp_saddle.model.parameters import Params
from legacy.dp_saddle.model.transitions import build_joint_transition
from legacy.dp_saddle.numerics.bellman import (
    bellman_outside,
    bellman_inside_from_EV,
    bellman_parts,
)
from legacy.dp_saddle.numerics.state_update import ze_prime


def _tiny_grids():
    return {
        "b": np.array([-1.0, 0.0, 1.0], dtype=np.float64),
        "d": np.array([0.0, 0.5], dtype=np.float64),
        "lam": np.array([-0.5, 0.0, 0.5], dtype=np.float64),
        "ze": np.array([-0.2, 0.0, 0.2], dtype=np.float64),
        "n": np.array([-0.1, 0.0, 0.1], dtype=np.float64),
        "q": np.array([-0.1, 0.0, 0.1], dtype=np.float64),
    }


def _identity_joint(Nn, Nq):
    Pn = np.eye(Nn, dtype=np.float64)
    Pq = np.eye(Nq, dtype=np.float64)
    return build_joint_transition(Pn, Pq)  # kron(Pn,Pq)


def test_outside_is_constant_in_controls():
    params = Params(beta=0.9, gamma=0.3, omega=2.0, kappa=0.5)
    state = {"b": 1.0, "d": 0.5, "lam": 0.2, "ze": -0.1, "n": 0.1, "q": -0.1}

    out1 = bellman_outside(state, params)
    out2 = bellman_outside(state, params)

    assert out1 == pytest.approx(out2, abs=0.0)


def test_inside_matches_manual_given_EV_and_zeprime():
    params = Params(beta=0.9, gamma=0.3, omega=2.0, kappa=0.5)

    state = {"b": 1.0, "d": 0.5, "lam": 0.2, "ze": -0.1, "n": 0.1, "q": -0.1}
    controls = {"bprime": 0.0, "sig2": 0.2, "dprime": 0.25, "lamprime": -0.4}

    ze_p = ze_prime(
        b=state["b"], bprime=controls["bprime"], n=state["n"], sig2=controls["sig2"], params=params
    )
    EV_next = 7.0

    inside = bellman_inside_from_EV(state, controls, params, ze_prime_val=ze_p, EV_next=EV_next)

    b, d, lam, ze, q = state["b"], state["d"], state["lam"], state["ze"], state["q"]
    bprime, sig2, dprime, lamprime = (
        controls["bprime"],
        controls["sig2"],
        controls["dprime"],
        controls["lamprime"],
    )

    beta, gamma, kappa = params.beta, params.gamma, params.kappa
    frac = d / (1.0 + d)
    x = b - beta * bprime
    y = b - beta * bprime - q

    manual = (
        gamma * x**2
        + (1.0 - gamma) * frac * y**2
        - ((2.0 * (1.0 - gamma) * frac * ze) + lam) * x
        - beta * (1.0 - gamma) * dprime * sig2
        - (kappa / 2.0) * (lamprime**2 + dprime**2 - (sig2**2))
        + beta * lamprime * ze_p
        + beta * EV_next
    )

    assert inside == pytest.approx(manual, abs=1e-12)


def test_parts_total_equals_outside_plus_inside_and_EV_constant_under_identity_shocks():
    params = Params(beta=0.9, gamma=0.3, omega=2.0, kappa=0.5)
    grids = _tiny_grids()
    P_joint = _identity_joint(len(grids["n"]), len(grids["q"]))

    constV = 5.0
    V = np.full(
        (len(grids["b"]), len(grids["d"]), len(grids["lam"]), len(grids["ze"]),
         len(grids["n"]), len(grids["q"])),
        constV,
        dtype=np.float64,
    )

    # Control values must lie on the state grids for correct index mapping.
    # (bprime=0.0 on b-grid, dprime=0.5 on d-grid, lamprime=-0.5 on lam-grid)
    state = {"b": 1.0, "d": 0.5, "lam": 0.0, "ze": -0.1, "n": 0.1, "q": -0.1}
    controls = {"bprime": 0.0, "sig2": 0.2, "dprime": 0.5, "lamprime": -0.5}

    # current shock index: (n index 2, q index 0)
    Nq = len(grids["q"])
    shock_idx = 2 * Nq + 0

    outside, inside, total = bellman_parts(
        V=V,
        grids=grids,
        P_joint=P_joint,
        params=params,
        state_idx=(2, 1, 1, 1),
        shock_idx=shock_idx,
        state=state,
        controls=controls,
        check_stochastic=True,
    )

    assert total == pytest.approx(outside + inside, abs=1e-12)

    # Because V is constant and P is identity, EV_next is exactly constV, so inside should
    # match inside_from_EV(..., EV_next=constV)
    ze_p = ze_prime(
        b=state["b"], bprime=controls["bprime"], n=state["n"], sig2=controls["sig2"], params=params
    )
    inside_manual = bellman_inside_from_EV(state, controls, params, ze_prime_val=ze_p, EV_next=constV)
    assert inside == pytest.approx(inside_manual, abs=1e-12)


def test_domain_guardrails():
    params = Params()
    grids = _tiny_grids()
    P_joint = _identity_joint(len(grids["n"]), len(grids["q"]))

    V = np.zeros(
        (len(grids["b"]), len(grids["d"]), len(grids["lam"]), len(grids["ze"]),
         len(grids["n"]), len(grids["q"])),
        dtype=np.float64,
    )

    state_bad_d = {"b": 0.0, "d": -1.0, "lam": 0.0, "ze": 0.0, "n": 0.0, "q": 0.0}
    controls = {"bprime": 0.0, "sig2": 0.1, "dprime": 0.0, "lamprime": 0.0}

    with pytest.raises(ValueError, match="d must satisfy d > -1"):
        bellman_outside(state_bad_d, params)

    state_ok = {"b": 0.0, "d": 0.0, "lam": 0.0, "ze": 0.0, "n": 0.0, "q": 0.0}
    controls_bad_sig2 = {"bprime": 0.0, "sig2": -1e-8, "dprime": 0.0, "lamprime": 0.0}

    with pytest.raises(ValueError, match="sig2"):
        bellman_parts(
            V=V,
            grids=grids,
            P_joint=P_joint,
            params=params,
            state_idx=(1, 0, 1, 1),
            shock_idx=0,
            state=state_ok,
            controls=controls_bad_sig2,
        )
