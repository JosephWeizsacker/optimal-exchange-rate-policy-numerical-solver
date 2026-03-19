import numpy as np

from legacy.dp_saddle.model.transitions import tauchen_fixed_grid, build_joint_transition
from legacy.dp_saddle.model.parameters import Params
from legacy.dp_saddle.grids.grids import build_grids


def test_tauchen_fixed_grid_is_stochastic():
    p = Params(rho_n=0.3)  # any rho in (-1,1)
    g = build_grids(p)

    P = tauchen_fixed_grid(g.n, rho=p.rho_n, sigma_eps=p.sigma_n)

    assert P.shape == (g.n.size, g.n.size)
    assert np.all(P >= -1e-15)
    assert np.allclose(P.sum(axis=1), 1.0, atol=1e-12)


def test_tauchen_iid_rows_identical_when_rho_zero():
    p = Params(rho_n=0.0)
    g = build_grids(p)

    P = tauchen_fixed_grid(g.n, rho=0.0, sigma_eps=p.sigma_n)
    # For iid, distribution of x' does not depend on x, so rows should match
    for i in range(1, P.shape[0]):
        assert np.allclose(P[i, :], P[0, :], atol=1e-12)


def test_build_joint_transition_shape_and_stochastic():
    p = Params(rho_n=0.0, rho_q=0.0)
    g = build_grids(p)

    Pn = tauchen_fixed_grid(g.n, rho=p.rho_n, sigma_eps=p.sigma_n)
    Pq = tauchen_fixed_grid(g.q, rho=p.rho_q, sigma_eps=p.sigma_q)
    P = build_joint_transition(Pn, Pq)

    Nn = g.n.size
    Nq = g.q.size
    assert P.shape == (Nn * Nq, Nn * Nq)
    assert np.all(P >= -1e-15)
    assert np.allclose(P.sum(axis=1), 1.0, atol=1e-12)

