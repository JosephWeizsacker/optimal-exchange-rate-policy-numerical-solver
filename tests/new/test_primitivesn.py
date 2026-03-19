import numpy as np

from legacy.dp_saddle.model.parameters import Params
from legacy.dp_saddle.numerics.bellman import bellman_inside_from_EV, bellman_outside

from dpsaddlen.modeln.paramsn import ParamsN
from dpsaddlen.modeln.primitivesn import current_payoff, outside_term, ze_law_of_motion


def test_ze_law_of_motion_matches_legacy_formula():
    params = ParamsN(beta=0.95, omega=12.0)
    b, bprime, n, sig2 = 0.2, -0.1, 0.05, 0.002
    z = ze_law_of_motion(b, bprime, n, sig2, params)
    expected = (b - params.beta * bprime) + params.omega * sig2 * (n - bprime)
    assert np.isclose(z, expected)


def test_current_payoff_matches_legacy_inside_without_ev():
    params_n = ParamsN()
    params = Params()

    state = {
        "b": 0.1,
        "d": 0.2,
        "lam": -0.05,
        "ze": 0.03,
        "q": -0.02,
    }
    controls = {
        "bprime": -0.1,
        "sig2": 0.001,
        "dprime": 0.15,
        "lamprime": 0.07,
    }

    ze_p = ze_law_of_motion(state["b"], controls["bprime"], 0.04, controls["sig2"], params_n)
    inside_new = current_payoff(state, controls, params_n, ze_prime_val=ze_p)
    inside_legacy = bellman_inside_from_EV(state, controls, params, ze_prime_val=ze_p, EV_next=0.0)

    assert np.isclose(inside_new, inside_legacy, atol=1e-12)


def test_outside_term_matches_legacy():
    params_n = ParamsN()
    params = Params()

    state = {"d": 0.25, "ze": -0.07}

    out_new = outside_term(state, params_n)
    out_legacy = bellman_outside(state, params)

    assert np.isclose(out_new, out_legacy, atol=1e-12)
