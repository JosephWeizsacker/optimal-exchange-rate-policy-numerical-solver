import numpy as np
import pytest

from legacy.dp_saddle.numerics.expectations import EV_zeprime


def _grids(Nb=3, Nd=3, Nlam=3, Nze=5, Nn=2, Nq=3):
    return {
        "b": np.linspace(-1.0, 1.0, Nb, dtype=np.float64),
        "d": np.linspace(0.0, 0.3, Nd, dtype=np.float64),
        "lam": np.linspace(-0.5, 0.5, Nlam, dtype=np.float64),
        "ze": np.linspace(-0.2, 0.2, Nze, dtype=np.float64),
        "n": np.linspace(-0.1, 0.1, Nn, dtype=np.float64),
        "q": np.linspace(-0.3, 0.3, Nq, dtype=np.float64),
    }


# -------------------------
# NEW TESTS (6D-only EV_zeprime)
# -------------------------

def test_EV_zeprime_rejects_4d_V():
    """EV_zeprime is strict 6D; passing a 4D array must raise."""
    grids = _grids(Nze=4, Nn=2, Nq=3)
    Nb, Nd, Nlam, Nze = len(grids["b"]), len(grids["d"]), len(grids["lam"]), len(grids["ze"])
    Nshock = len(grids["n"]) * len(grids["q"])

    V4 = np.zeros((Nb, Nd, Nlam, Nze), dtype=np.float64)
    P = np.eye(Nshock, dtype=np.float64)

    with pytest.raises(ValueError):
        EV_zeprime(
            V4, grids, P, (0, 0, 0), ze_prime=0.0, shock_idx_current=0, validate=True
        )


def test_EV_zeprime_rejects_6d_with_wrong_last_dims():
    """V must be (.., Nn, Nq) matching grids."""
    grids = _grids(Nze=4, Nn=2, Nq=3)
    Nb, Nd, Nlam, Nze = len(grids["b"]), len(grids["d"]), len(grids["lam"]), len(grids["ze"])
    Nshock = len(grids["n"]) * len(grids["q"])

    # wrong (Nn,Nq) = (2,2) instead of (2,3)
    V_bad = np.zeros((Nb, Nd, Nlam, Nze, 2, 2), dtype=np.float64)
    P = np.eye(Nshock, dtype=np.float64)

    with pytest.raises(ValueError):
        EV_zeprime(
            V_bad, grids, P, (0, 0, 0), ze_prime=0.0, shock_idx_current=0, validate=True
        )


def test_EV_zeprime_rejects_shock_idx_out_of_bounds():
    grids = _grids(Nze=4, Nn=2, Nq=3)
    Nb, Nd, Nlam, Nze = len(grids["b"]), len(grids["d"]), len(grids["lam"]), len(grids["ze"])
    Nn, Nq = len(grids["n"]), len(grids["q"])
    Nshock = Nn * Nq

    V6 = np.zeros((Nb, Nd, Nlam, Nze, Nn, Nq), dtype=np.float64)
    P = np.eye(Nshock, dtype=np.float64)

    with pytest.raises(ValueError):
        EV_zeprime(
            V6, grids, P, (0, 0, 0), ze_prime=0.0, shock_idx_current=Nshock, validate=True
        )


def test_EV_zeprime_rejects_bad_state_tuple_length():
    grids = _grids(Nze=4, Nn=2, Nq=3)
    Nb, Nd, Nlam, Nze = len(grids["b"]), len(grids["d"]), len(grids["lam"]), len(grids["ze"])
    Nn, Nq = len(grids["n"]), len(grids["q"])
    Nshock = Nn * Nq

    V6 = np.zeros((Nb, Nd, Nlam, Nze, Nn, Nq), dtype=np.float64)
    P = np.eye(Nshock, dtype=np.float64)

    with pytest.raises(ValueError):
        EV_zeprime(V6, grids, P, (0, 0), ze_prime=0.0, shock_idx_current=0, validate=True)


def test_EV_zeprime_rejects_non_square_P_joint():
    grids = _grids(Nze=4, Nn=2, Nq=3)
    Nb, Nd, Nlam, Nze = len(grids["b"]), len(grids["d"]), len(grids["lam"]), len(grids["ze"])
    Nn, Nq = len(grids["n"]), len(grids["q"])
    Nshock = Nn * Nq

    V6 = np.zeros((Nb, Nd, Nlam, Nze, Nn, Nq), dtype=np.float64)
    P_bad = np.zeros((Nshock, Nshock + 1), dtype=np.float64)

    with pytest.raises(ValueError):
        EV_zeprime(
            V6, grids, P_bad, (0, 0, 0), ze_prime=0.0, shock_idx_current=0, validate=True
        )


def test_EV_zeprime_row_clipping_and_renormalization_when_checks_off():
    """
    If check_stochastic=False, EV_zeprime will clip tiny negatives and renormalize.
    This test makes the expected value computable and checks the renormalization path.
    """
    grids = _grids(Nze=5, Nn=2, Nq=2)
    Nb, Nd, Nlam, Nze = len(grids["b"]), len(grids["d"]), len(grids["lam"]), len(grids["ze"])
    Nn, Nq = len(grids["n"]), len(grids["q"])
    Nshock = Nn * Nq

    # Make V independent of ze and encode shock values distinctly.
    V6 = np.zeros((Nb, Nd, Nlam, Nze, Nn, Nq), dtype=np.float64)
    for in_idx in range(Nn):
        for iq_idx in range(Nq):
            V6[:, :, :, :, in_idx, iq_idx] = 10.0 * in_idx + 1.0 * iq_idx  # 0,1,10,11

    # Build a row with a tiny negative, and sum != 1.
    # After clipping negative -> 0 and renormalizing, weights become [0.25, 0.75, 0, 0] for example.
    P = np.zeros((Nshock, Nshock), dtype=np.float64)
    row = np.array([0.2, 0.6, -1e-16, 0.0], dtype=np.float64)  # sum = 0.8, tiny negative
    P[0, :] = row

    # Expected after clipping: [0.2,0.6,0,0] sum=0.8 -> renorm => [0.25,0.75,0,0]
    expected = 0.25 * 0.0 + 0.75 * 1.0  # shock 0 -> (0,0)=0 ; shock 1 -> (0,1)=1

    val = EV_zeprime(
        V6, grids, P, (0, 0, 0),
        ze_prime=float(grids["ze"][2]),
        shock_idx_current=0,
        check_stochastic=False,
        validate=True,
    )
    assert np.isclose(val, expected, atol=1e-14)


def test_EV_zeprime_two_point_distribution_matches_manual_expectation():
    """
    Put mass on exactly two next shocks and verify EV equals the weighted average
    of the corresponding V slices.
    """
    grids = _grids(Nze=4, Nn=2, Nq=3)
    Nb, Nd, Nlam, Nze = len(grids["b"]), len(grids["d"]), len(grids["lam"]), len(grids["ze"])
    Nn, Nq = len(grids["n"]), len(grids["q"])
    Nshock = Nn * Nq

    V6 = np.zeros((Nb, Nd, Nlam, Nze, Nn, Nq), dtype=np.float64)
    for in_idx in range(Nn):
        for iq_idx in range(Nq):
            V6[:, :, :, :, in_idx, iq_idx] = 100.0 * in_idx + 10.0 * iq_idx

    # current shock = 0, next shocks: sA and sB
    sA = 0 * Nq + 2  # (0,2) -> 20
    sB = 1 * Nq + 1  # (1,1) -> 110
    wA, wB = 0.3, 0.7

    P = np.zeros((Nshock, Nshock), dtype=np.float64)
    P[0, sA] = wA
    P[0, sB] = wB

    expected = wA * (100.0 * 0 + 10.0 * 2) + wB * (100.0 * 1 + 10.0 * 1)

    val = EV_zeprime(
        V6, grids, P, (1, 1, 1), ze_prime=0.0, shock_idx_current=0, validate=True
    )
    assert np.isclose(val, expected, atol=1e-14)


def test_EV_zeprime_rejects_row_with_big_negative_when_checks_on():
    grids = _grids(Nze=4, Nn=2, Nq=2)
    Nb, Nd, Nlam, Nze = len(grids["b"]), len(grids["d"]), len(grids["lam"]), len(grids["ze"])
    Nn, Nq = len(grids["n"]), len(grids["q"])
    Nshock = Nn * Nq

    V6 = np.zeros((Nb, Nd, Nlam, Nze, Nn, Nq), dtype=np.float64)
    P = np.eye(Nshock, dtype=np.float64)
    P[0, 1] = -1e-3
    P[0, 0] = 1.001  # keep row sum ~1 but includes a significant negative

    with pytest.raises(ValueError):
        EV_zeprime(
            V6, grids, P, (0, 0, 0), ze_prime=0.0, shock_idx_current=0,
            check_stochastic=True, validate=True
        )


def test_EV_zeprime_rejects_nonfinite_in_row_when_checks_on():
    grids = _grids(Nze=4, Nn=2, Nq=2)
    Nb, Nd, Nlam, Nze = len(grids["b"]), len(grids["d"]), len(grids["lam"]), len(grids["ze"])
    Nn, Nq = len(grids["n"]), len(grids["q"])
    Nshock = Nn * Nq

    V6 = np.zeros((Nb, Nd, Nlam, Nze, Nn, Nq), dtype=np.float64)
    P = np.eye(Nshock, dtype=np.float64)
    P[0, 0] = np.nan

    with pytest.raises(ValueError):
        EV_zeprime(
            V6, grids, P, (0, 0, 0), ze_prime=0.0, shock_idx_current=0,
            check_stochastic=True, validate=True
        )


def test_EV_zeprime_works_with_ze_prime_far_outside_grid():
    """
    EV_zeprime should not crash for ze_prime outside ze grid bounds.
    (Your interpolator likely clips; this test just checks it returns a finite number.)
    """
    grids = _grids(Nze=5, Nn=2, Nq=2)
    Nb, Nd, Nlam, Nze = len(grids["b"]), len(grids["d"]), len(grids["lam"]), len(grids["ze"])
    Nn, Nq = len(grids["n"]), len(grids["q"])
    Nshock = Nn * Nq

    V6 = np.full((Nb, Nd, Nlam, Nze, Nn, Nq), 2.0, dtype=np.float64)
    P = np.eye(Nshock, dtype=np.float64)

    val = EV_zeprime(
        V6, grids, P, (0, 0, 0), ze_prime=1e6, shock_idx_current=0, validate=True
    )
    assert np.isfinite(val)
    assert np.isclose(val, 2.0)
