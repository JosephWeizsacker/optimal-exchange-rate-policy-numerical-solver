import numpy as np

from legacy.dp_saddle.grids.grids import build_grids
from legacy.dp_saddle.model.parameters import Params
from legacy.dp_saddle.numerics.saddle_solver import solve_saddle_single_state

from dpsaddlen.gridsn.stategridsn import build_state_grids
from dpsaddlen.gridsn.shocksn import build_shock_grids
from dpsaddlen.modeln.paramsn import ParamsN
from dpsaddlen.solversn.saddlerefn import solve_saddle_single_state_ref


def test_reference_saddle_matches_legacy():
    params_n = ParamsN(b_size=5, d_size=5, lam_size=5, ze_size=3, n_size=2, q_size=2, sig2_size=3)
    params = Params(
        b_size=params_n.b_size,
        d_size=params_n.d_size,
        lam_size=params_n.lam_size,
        ze_size=params_n.ze_size,
        n_size=params_n.n_size,
        q_size=params_n.q_size,
        sig2_size=params_n.sig2_size,
    )

    state_grids = build_state_grids(params_n)
    shock_grids = build_shock_grids(params_n)

    legacy_grids = build_grids(params)
    grids_dict = {
        "b": legacy_grids.b,
        "d": legacy_grids.d,
        "lam": legacy_grids.lam,
        "ze": legacy_grids.ze,
        "n": legacy_grids.n,
        "q": legacy_grids.q,
    }

    rng = np.random.default_rng(0)
    V = rng.normal(size=(
        state_grids.b.size,
        state_grids.d.size,
        state_grids.lam.size,
        state_grids.ze.size,
        shock_grids.n.size,
        shock_grids.q.size,
    )).astype(np.float64)

    ib, idd, ilam, ize, i_n, i_q = 2, 1, 3, 1, 0, 1
    shock_idx = i_n * shock_grids.q.size + i_q

    res_new = solve_saddle_single_state_ref(
        V,
        state_grids,
        shock_grids,
        params_n,
        (ib, idd, ilam, ize, i_n, i_q),
        validate_ev=False,
    )

    res_legacy, _ = solve_saddle_single_state(
        V,
        grids_dict,
        shock_grids.Pjoint,
        params,
        (ib, idd, ilam, ize),
        shock_idx,
        validate_ev=False,
    )

    assert np.isclose(res_new.value_total, res_legacy.value_total, atol=1e-12)
    assert res_new.ibprime == res_legacy.ibprime
    assert res_new.isig2 == res_legacy.isig2
    assert res_new.idprime == res_legacy.idprime
    assert res_new.ilamprime == res_legacy.ilamprime
