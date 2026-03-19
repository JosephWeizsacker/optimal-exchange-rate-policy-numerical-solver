"""Economic primitives for the refactor namespace."""

from __future__ import annotations

from typing import Mapping

import numpy as np

from dpsaddlen.modeln.paramsn import ParamsN


def _f(d: Mapping[str, float], key: str) -> float:
    if key not in d:
        raise KeyError(f"Missing key '{key}'")
    return float(np.asarray(d[key]).reshape(()))


def ze_law_of_motion(b: float, bprime: float, n: float, sig2: float, params: ParamsN) -> float:
    """
    Law of motion for expectations state z_e'.

    z_e' = (b - beta*b') + omega*sig2*(n - b')
    """
    return (b - params.beta * bprime) + params.omega * sig2 * (n - bprime)


def outside_term(state: Mapping[str, float], params: ParamsN) -> float:
    """
    Term outside the min/max in Eq. (4):
        (1-gamma) * d/(1+d) * ze^2
    """
    d = _f(state, "d")
    ze = _f(state, "ze")
    if d <= -1.0:
        raise ValueError("d must satisfy d > -1")
    frac = d / (1.0 + d)
    return float((1.0 - params.gamma) * frac * (ze * ze))


def current_payoff(
    state: Mapping[str, float],
    controls: Mapping[str, float],
    params: ParamsN,
    *,
    ze_prime_val: float,
) -> float:
    """
    Control-dependent current payoff term (T1 + T2 + T3 + T4).
    Excludes the continuation value beta * EV.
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
        raise ValueError("d must satisfy d > -1")
    if sig2 < 0.0:
        raise ValueError("sig2 must satisfy sig2 >= 0")

    beta = float(params.beta)
    gamma = float(params.gamma)
    kappa = float(params.kappa)

    frac = d / (1.0 + d)
    x = b - beta * bprime
    y = x - q

    t1 = gamma * (x * x) + (1.0 - gamma) * frac * (y * y)
    t2 = -((2.0 * (1.0 - gamma) * frac * ze) + lam) * x
    t3 = -beta * (1.0 - gamma) * dprime * sig2 - (kappa * 0.5) * (
        lamprime * lamprime + dprime * dprime - sig2 * sig2
    )
    t4 = beta * lamprime * float(ze_prime_val)
    return float(t1 + t2 + t3 + t4)
