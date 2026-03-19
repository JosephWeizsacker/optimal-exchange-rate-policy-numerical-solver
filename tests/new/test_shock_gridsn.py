import numpy as np

from dpsaddlen.modeln.paramsn import ParamsN
from dpsaddlen.gridsn.shocksn import build_shock_grids


def test_shock_grids_shapes_and_row_sums():
    params = ParamsN(n_size=3, q_size=4)
    shocks = build_shock_grids(params)

    assert shocks.Pn.shape == (params.n_size, params.n_size)
    assert shocks.Pq.shape == (params.q_size, params.q_size)

    Nshock = params.n_size * params.q_size
    assert shocks.Pjoint.shape == (Nshock, Nshock)

    row_sums = shocks.Pjoint.sum(axis=1)
    assert np.allclose(row_sums, 1.0, atol=1e-12)
