import numpy as np

from dpsaddlen.gridsn.stategridsn import build_state_grids
from dpsaddlen.gridsn.shocksn import build_shock_grids
from dpsaddlen.modeln.paramsn import ParamsN
from dpsaddlen.numericsn.precomputeinterpn import build_ze_precompute, ze_weights


def test_precompute_matches_scalar_weights():
    params_n = ParamsN(b_size=4, d_size=4, lam_size=4, ze_size=5, n_size=3, q_size=2, sig2_size=3)
    state_grids = build_state_grids(params_n)
    shock_grids = build_shock_grids(params_n)
    precomp = build_ze_precompute(state_grids, shock_grids, params_n)

    for ib in range(state_grids.b.size):
        for i_n in range(shock_grids.n.size):
            for ibp in range(state_grids.b.size):
                for isig2 in range(state_grids.sig2.size):
                    ilo, w = precomp.lookup(ib, i_n, ibp, isig2)
                    ze_p = (
                        state_grids.b[ib]
                        - params_n.beta * state_grids.b[ibp]
                        + params_n.omega * state_grids.sig2[isig2] * (shock_grids.n[i_n] - state_grids.b[ibp])
                    )
                    ilo_s, w_s = ze_weights(state_grids.ze, float(ze_p))
                    assert ilo == ilo_s
                    assert np.isclose(w, w_s, atol=1e-12)
