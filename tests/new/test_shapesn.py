import numpy as np

from dpsaddlen.modeln.paramsn import ParamsN
from dpsaddlen.gridsn.stategridsn import build_state_grids
from dpsaddlen.gridsn.shocksn import build_shock_grids


def test_v_shape_and_contiguity():
    params = ParamsN(b_size=5, d_size=5, lam_size=5, ze_size=3, n_size=2, q_size=2)
    state = build_state_grids(params)
    shocks = build_shock_grids(params)

    Nb = state.b.size
    Nd = state.d.size
    Nlam = state.lam.size
    Nze = state.ze.size
    Nn = shocks.n.size
    Nq = shocks.q.size

    V0 = np.zeros((Nb, Nd, Nlam, Nze, Nn, Nq), dtype=np.float64, order="C")

    assert V0.shape == (Nb, Nd, Nlam, Nze, Nn, Nq)
    assert V0.flags["C_CONTIGUOUS"]
    assert V0.dtype == np.float64
