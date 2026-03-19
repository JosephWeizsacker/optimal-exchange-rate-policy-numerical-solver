import numpy as np

from dpsaddlen.gridsn.shocksn import build_shock_grids, shock_to_joint
from dpsaddlen.modeln.paramsn import ParamsN


def test_pjoint_ordering_matches_kron():
    params = ParamsN(n_size=4, q_size=3)
    shocks = build_shock_grids(params)

    rng = np.random.default_rng(0)
    for _ in range(20):
        i_n = int(rng.integers(0, params.n_size))
        i_q = int(rng.integers(0, params.q_size))
        j_n = int(rng.integers(0, params.n_size))
        j_q = int(rng.integers(0, params.q_size))

        s = shock_to_joint(i_n, i_q, params.q_size)
        t = shock_to_joint(j_n, j_q, params.q_size)

        expected = shocks.Pn[i_n, j_n] * shocks.Pq[i_q, j_q]
        actual = shocks.Pjoint[s, t]
        assert np.isclose(actual, expected, atol=1e-12)
