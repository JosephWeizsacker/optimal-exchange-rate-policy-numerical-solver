import numpy as np
import pytest

from dpsaddlen.gridsn.stategridsn import build_state_grids
from dpsaddlen.gridsn.shocksn import build_shock_grids
from dpsaddlen.modeln.paramsn import ParamsN
from dpsaddlen.numericsn.precomputeinterpn import build_ze_precompute
from dpsaddlen.solversn.policy_evaln import policy_eval_step_numba, policy_eval_step_numpy
from dpsaddlen.solversn.vfi_n_policy_arrays import vfi_n_policy_arrays

pytest.importorskip("numba")


def test_phase4_eval_numba_matches_numpy():
    params = ParamsN(b_size=4, d_size=4, lam_size=4, ze_size=3, n_size=2, q_size=2, sig2_size=3)
    state_grids = build_state_grids(params)
    shock_grids = build_shock_grids(params)
    precomp = build_ze_precompute(state_grids, shock_grids, params)

    rng = np.random.default_rng(909)
    V0 = rng.normal(size=(
        state_grids.b.size,
        state_grids.d.size,
        state_grids.lam.size,
        state_grids.ze.size,
        shock_grids.n.size,
        shock_grids.q.size,
    )).astype(np.float64)

    _, policies_idx = vfi_n_policy_arrays(
        V0,
        state_grids,
        shock_grids,
        params,
        max_iter=1,
        tol=0.0,
        verbose=False,
        solver="numpy",
        precomp=precomp,
    )

    V_np = policy_eval_step_numpy(
        V0,
        state_grids,
        shock_grids,
        params,
        policies_idx,
        precomp,
    )

    V_nb = policy_eval_step_numba(
        V0,
        state_grids,
        shock_grids,
        params,
        policies_idx,
        precomp,
    )

    assert np.allclose(V_np, V_nb, atol=1e-12)
