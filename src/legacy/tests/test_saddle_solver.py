import numpy as np
import pytest

from legacy.dp_saddle.model.parameters import Params
from legacy.dp_saddle.model.transitions import build_joint_transition
from legacy.dp_saddle.numerics.saddle_solver import solve_saddle_single_state, brute_force_minmax_total
from legacy.dp_saddle.numerics.bellman import bellman_parts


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
    return build_joint_transition(Pn, Pq)


def test_nested_equals_bruteforce_total():
    params = Params(sig2_min=0.0, sig2_max=0.2, sig2_size=3, beta=0.9, gamma=0.3, omega=2.0, kappa=0.5)
    grids = _tiny_grids()
    P_joint = _identity_joint(len(grids["n"]), len(grids["q"]))

    constV = 2.0
    V = np.full(
        (len(grids["b"]), len(grids["d"]), len(grids["lam"]), len(grids["ze"]),
         len(grids["n"]), len(grids["q"])),
        constV,
        dtype=np.float64,
    )

    state_idx = (1, 1, 1, 1)
    shock_idx = 0
    state = {"b": 0.0, "d": 0.5, "lam": 0.0, "ze": 0.0, "n": 0.0, "q": 0.0}

    control_grids = {
        "bprime": grids["b"],
        "sig2": np.linspace(params.sig2_min, params.sig2_max, params.sig2_size),
        "dprime": grids["d"],
        "lamprime": grids["lam"],
    }

    res, bf = solve_saddle_single_state(
        state_idx=state_idx,
        V=V,
        grids=grids,
        P_joint=P_joint,
        params=params,
        shock_idx=shock_idx,
        control_grids=control_grids,
        return_bruteforce_value=True,
    )

    assert bf is not None
    assert res.value_total == pytest.approx(bf, abs=1e-12)

    # and total must equal outside + inside
    assert res.value_total == pytest.approx(res.outside + res.inside, abs=1e-12)


def test_discrete_saddle_inequality_holds_on_grid():
    params = Params(sig2_min=0.0, sig2_max=0.2, sig2_size=3)
    grids = _tiny_grids()
    P_joint = _identity_joint(len(grids["n"]), len(grids["q"]))

    V = np.zeros(
        (len(grids["b"]), len(grids["d"]), len(grids["lam"]), len(grids["ze"]),
         len(grids["n"]), len(grids["q"])),
        dtype=np.float64,
    )

    state_idx = (1, 1, 1, 1)
    shock_idx = 0
    state = {"b": 0.0, "d": 0.5, "lam": 0.0, "ze": 0.0, "n": 0.0, "q": 0.0}

    control_grids = {
        "bprime": grids["b"],
        "sig2": np.linspace(params.sig2_min, params.sig2_max, params.sig2_size),
        "dprime": grids["d"],
        "lamprime": grids["lam"],
    }

    res_value, res = solve_saddle_single_state(
        state_idx=state_idx,
        V=V,
        grids=grids,
        P_joint=P_joint,
        params=params,
        shock_idx=shock_idx,
        control_grids=control_grids,
    )

    def f(bprime, sig2, dprime, lamprime):
        controls = {"bprime": bprime, "sig2": sig2, "dprime": dprime, "lamprime": lamprime}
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
        return float(total)

    f_star = f(res_value.bprime, res_value.sig2, res_value.dprime, res_value.lamprime)

    # inner max check: for fixed outer controls, the chosen inner maximizer should be >= others
    for dprime in control_grids["dprime"]:
        for lamprime in control_grids["lamprime"]:
            assert f(res_value.bprime, res_value.sig2, float(dprime), float(lamprime)) <= f_star + 1e-12

    # outer min check: for fixed inner controls, the chosen outer minimizer should be <= others
    for bprime in control_grids["bprime"]:
        for sig2 in control_grids["sig2"]:
            assert f_star <= f(float(bprime), float(sig2), res_value.dprime, res_value.lamprime) + 1e-12


def test_solver_deterministic():
    params = Params(sig2_min=0.0, sig2_max=0.2, sig2_size=3)
    grids = _tiny_grids()
    P_joint = _identity_joint(len(grids["n"]), len(grids["q"]))

    V = np.zeros(
        (len(grids["b"]), len(grids["d"]), len(grids["lam"]), len(grids["ze"]),
         len(grids["n"]), len(grids["q"])),
        dtype=np.float64,
    )

    state_idx = (1, 1, 1, 1)
    state = {"b": 0.0, "d": 0.5, "lam": 0.0, "ze": 0.0, "n": 0.0, "q": 0.0}

    r1, _ = solve_saddle_single_state(V, grids, P_joint, params, state_idx, 0)
    r2, _ = solve_saddle_single_state(V, grids, P_joint, params, state_idx, 0)

    assert r1.value_total == r2.value_total
    assert r1.bprime == r2.bprime
    assert r1.sig2 == r2.sig2
    assert r1.dprime == r2.dprime
    assert r1.lamprime == r2.lamprime
