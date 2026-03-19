import numpy as np
import pytest

from dpsaddlen.gridsn.stategridsn import build_state_grids
from dpsaddlen.gridsn.shocksn import build_shock_grids
from dpsaddlen.modeln.paramsn import ParamsN
from dpsaddlen.numericsn.precomputeinterpn import build_ze_precompute
from dpsaddlen.solversn.saddlerefn import solve_saddle_single_state_ref

numba = pytest.importorskip("numba")

from dpsaddlen.solversn.saddlenumban import solve_saddle_single_state_numba


def test_numba_solver_matches_reference():
    params_n = ParamsN(b_size=5, d_size=5, lam_size=5, ze_size=3, n_size=2, q_size=2, sig2_size=3)
    state_grids = build_state_grids(params_n)
    shock_grids = build_shock_grids(params_n)
    precomp = build_ze_precompute(state_grids, shock_grids, params_n)

    rng = np.random.default_rng(12)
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

    res_nb = solve_saddle_single_state_numba(
        V,
        state_grids,
        shock_grids,
        params_n,
        state_idx,
        precomp,
    )

    assert np.isclose(res_ref.value_total, res_nb.value_total, atol=1e-12)
    assert res_ref.ibprime == res_nb.ibprime
    assert res_ref.isig2 == res_nb.isig2
    assert res_ref.idprime == res_nb.idprime
    assert res_ref.ilamprime == res_nb.ilamprime
