import numpy as np

from dpsaddlen.gridsn.stategridsn import build_state_grids
from dpsaddlen.gridsn.shocksn import build_shock_grids
from dpsaddlen.modeln.paramsn import ParamsN
from dpsaddlen.numericsn.precomputeinterpn import build_ze_precompute
from dpsaddlen.solversn.saddlerefn import solve_saddle_single_state_ref
from dpsaddlen.solversn.saddlenumpyn import solve_saddle_single_state_numpy


def test_edge_states_are_finite_and_match_ref():
    params_n = ParamsN(b_size=5, d_size=5, lam_size=5, ze_size=3, n_size=2, q_size=2, sig2_size=3)
    state_grids = build_state_grids(params_n)
    shock_grids = build_shock_grids(params_n)
    precomp = build_ze_precompute(state_grids, shock_grids, params_n)

    rng = np.random.default_rng(5)
    V = rng.normal(size=(
        state_grids.b.size,
        state_grids.d.size,
        state_grids.lam.size,
        state_grids.ze.size,
        shock_grids.n.size,
        shock_grids.q.size,
    )).astype(np.float64)

    edges = [
        (0, 0, 0, 0, 0, 0),
        (
            state_grids.b.size - 1,
            state_grids.d.size - 1,
            state_grids.lam.size - 1,
            state_grids.ze.size - 1,
            shock_grids.n.size - 1,
            shock_grids.q.size - 1,
        ),
    ]

    for idx in edges:
        res_ref = solve_saddle_single_state_ref(
            V,
            state_grids,
            shock_grids,
            params_n,
            idx,
            validate_ev=False,
        )
        res_np = solve_saddle_single_state_numpy(
            V,
            state_grids,
            shock_grids,
            params_n,
            idx,
            precomp,
        )

        assert np.isfinite(res_ref.value_total)
        assert np.isfinite(res_np.value_total)
        assert np.isclose(res_ref.value_total, res_np.value_total, atol=1e-12)
        assert res_ref.ibprime == res_np.ibprime
        assert res_ref.isig2 == res_np.isig2
        assert res_ref.idprime == res_np.idprime
        assert res_ref.ilamprime == res_np.ilamprime
