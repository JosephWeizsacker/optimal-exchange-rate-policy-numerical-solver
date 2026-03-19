import numpy as np
import pytest

from legacy.dp_saddle.model.parameters import Params
from legacy.dp_saddle.grids.grids import build_grids


def test_params_validate_default():
    p = Params()
    p.validate()  # should not raise


def test_grids_match_spec():
    p = Params()
    g = build_grids(p)

    # lengths
    assert g.b.size == 11
    assert g.d.size == 11
    assert g.lam.size == 11
    assert g.ze.size == 7
    assert g.n.size == 7
    assert g.q.size == 7
    assert g.sig2.size == 7

    # endpoints
    assert np.isclose(g.b[0], -1.0) and np.isclose(g.b[-1], 1.0)
    assert np.isclose(g.d[0], 0.0) and np.isclose(g.d[-1], 0.3)
    assert np.isclose(g.lam[0], -0.75) and np.isclose(g.lam[-1], 0.75)
    assert np.isclose(g.ze[0], -0.2) and np.isclose(g.ze[-1], 0.2)

    # shocks: [-2*sigma, 2*sigma]
    assert np.isclose(g.n[0], -2.0 * p.sigma_n) and np.isclose(g.n[-1], 2.0 * p.sigma_n)
    assert np.isclose(g.q[0], -2.0 * p.sigma_q) and np.isclose(g.q[-1], 2.0 * p.sigma_q)

    # sigma^2 grid
    assert np.isclose(g.sig2[0], 0.0) and np.isclose(g.sig2[-1], 0.005)

    # monotonicity
    for arr in [g.b, g.d, g.lam, g.ze, g.n, g.q, g.sig2]:
        assert np.all(np.diff(arr) > 0)


def test_params_validate_raises_on_bad_beta():
    with pytest.raises(ValueError):
        Params(beta=1.0).validate()
