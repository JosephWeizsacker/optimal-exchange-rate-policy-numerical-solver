import time

import numpy as np

from dpsaddlen.gridsn.stategridsn import build_state_grids
from dpsaddlen.gridsn.shocksn import build_shock_grids
from dpsaddlen.modeln.paramsn import ParamsN
from dpsaddlen.numericsn.precomputeinterpn import build_ze_precompute
from dpsaddlen.solversn.saddlenumpyn import solve_saddle_single_state_numpy
from dpsaddlen.solversn.saddlenumpyrefn import solve_saddle_single_state_numpy_ref


def _timed(fn, repeat: int = 3) -> float:
    times = []
    for _ in range(repeat):
        start = time.perf_counter()
        fn()
        times.append(time.perf_counter() - start)
    return min(times)


def test_numpy_solver_speed_and_accuracy():
    params_n = ParamsN(b_size=5, d_size=5, lam_size=5, ze_size=3, n_size=2, q_size=2, sig2_size=3)
    state_grids = build_state_grids(params_n)
    shock_grids = build_shock_grids(params_n)
    precomp = build_ze_precompute(state_grids, shock_grids, params_n)

    rng = np.random.default_rng(11)
    V = rng.normal(size=(
        state_grids.b.size,
        state_grids.d.size,
        state_grids.lam.size,
        state_grids.ze.size,
        shock_grids.n.size,
        shock_grids.q.size,
    )).astype(np.float64)

    idx = (2, 1, 1, 1, 0, 1)

    res_ref = solve_saddle_single_state_numpy_ref(
        V,
        state_grids,
        shock_grids,
        params_n,
        idx,
        precomp,
    )

    res_new = solve_saddle_single_state_numpy(
        V,
        state_grids,
        shock_grids,
        params_n,
        idx,
        precomp,
    )

    assert np.isclose(res_ref.value_total, res_new.value_total, atol=1e-12)
    assert res_ref.ibprime == res_new.ibprime
    assert res_ref.isig2 == res_new.isig2
    assert res_ref.idprime == res_new.idprime
    assert res_ref.ilamprime == res_new.ilamprime

    def run_ref():
        solve_saddle_single_state_numpy_ref(V, state_grids, shock_grids, params_n, idx, precomp)

    def run_new():
        solve_saddle_single_state_numpy(V, state_grids, shock_grids, params_n, idx, precomp)

    t_ref = _timed(run_ref)
    t_new = _timed(run_new)

    assert t_new <= t_ref * 2.0
