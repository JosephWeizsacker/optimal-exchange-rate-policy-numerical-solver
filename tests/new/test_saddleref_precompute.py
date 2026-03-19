import numpy as np

from dpsaddlen.gridsn.stategridsn import build_state_grids
from dpsaddlen.gridsn.shocksn import build_shock_grids
from dpsaddlen.modeln.paramsn import ParamsN
from dpsaddlen.numericsn.precomputeinterpn import build_ze_precompute
from dpsaddlen.solversn.saddlerefn import solve_saddle_single_state_ref
from dpsaddlen.solversn.saddlerefwithmoreprecompute import solve_saddle_single_state_ref_precompute


def test_ref_precompute_matches_ref():
    params_n = ParamsN(b_size=5, d_size=5, lam_size=5, ze_size=3, n_size=2, q_size=2, sig2_size=3)
    state_grids = build_state_grids(params_n)
    shock_grids = build_shock_grids(params_n)
    precomp = build_ze_precompute(state_grids, shock_grids, params_n)

    rng = np.random.default_rng(1)
    V = rng.normal(size=(
        state_grids.b.size,
        state_grids.d.size,
        state_grids.lam.size,
        state_grids.ze.size,
        shock_grids.n.size,
        shock_grids.q.size,
    )).astype(np.float64)

    state_idx = (2, 1, 1, 1, 0, 1)

    res_ref = solve_saddle_single_state_ref(
        V,
        state_grids,
        shock_grids,
        params_n,
        state_idx,
        validate_ev=False,
    )

    res_pre = solve_saddle_single_state_ref_precompute(
        V,
        state_grids,
        shock_grids,
        params_n,
        state_idx,
        precomp,
    )

    assert np.isclose(res_ref.value_total, res_pre.value_total, atol=1e-12)
    assert res_ref.ibprime == res_pre.ibprime
    assert res_ref.isig2 == res_pre.isig2
    assert res_ref.idprime == res_pre.idprime
    assert res_ref.ilamprime == res_pre.ilamprime
