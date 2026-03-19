import numpy as np
import pytest

from dpsaddlen.gridsn.stategridsn import build_state_grids
from dpsaddlen.gridsn.shocksn import build_shock_grids
from dpsaddlen.modeln.paramsn import ParamsN
from dpsaddlen.numericsn.validaten import validate_shapes


def test_validate_shapes_rejects_bad_dtype():
    params = ParamsN(b_size=3, d_size=3, lam_size=3, ze_size=3, n_size=2, q_size=2)
    state_grids = build_state_grids(params)
    shock_grids = build_shock_grids(params)

    V = np.zeros((3, 3, 3, 3, 2, 2), dtype=np.float32)
    with pytest.raises(ValueError):
        validate_shapes(V, state_grids, shock_grids)


def test_validate_shapes_rejects_bad_shape():
    params = ParamsN(b_size=3, d_size=3, lam_size=3, ze_size=3, n_size=2, q_size=2)
    state_grids = build_state_grids(params)
    shock_grids = build_shock_grids(params)

    V = np.zeros((3, 3, 3, 3, 2), dtype=np.float64)
    with pytest.raises(ValueError):
        validate_shapes(V, state_grids, shock_grids)
