import numpy as np

from dpsaddlen.modeln.paramsn import ParamsN
from dpsaddlen.gridsn.stategridsn import build_state_grids


def test_state_grids_bounds_and_contiguity():
    params = ParamsN(b_size=5, d_size=5, lam_size=5, ze_size=3, sig2_size=3)
    grids = build_state_grids(params)

    assert np.isclose(grids.b[0], params.b_min)
    assert np.isclose(grids.b[-1], params.b_max)
    assert np.isclose(grids.d[0], params.d_min)
    assert np.isclose(grids.d[-1], params.d_max)
    assert np.isclose(grids.lam[0], params.lam_min)
    assert np.isclose(grids.lam[-1], params.lam_max)
    assert np.isclose(grids.ze[0], params.ze_min)
    assert np.isclose(grids.ze[-1], params.ze_max)
    assert np.isclose(grids.sig2[0], params.sig2_min)
    assert np.isclose(grids.sig2[-1], params.sig2_max)

    assert grids.b.flags["C_CONTIGUOUS"]
    assert grids.d.flags["C_CONTIGUOUS"]
    assert grids.lam.flags["C_CONTIGUOUS"]
    assert grids.ze.flags["C_CONTIGUOUS"]
    assert grids.sig2.flags["C_CONTIGUOUS"]
