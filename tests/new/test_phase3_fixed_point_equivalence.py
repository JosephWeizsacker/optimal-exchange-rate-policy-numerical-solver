import numpy as np

from dpsaddlen.gridsn.stategridsn import build_state_grids
from dpsaddlen.gridsn.shocksn import build_shock_grids
from dpsaddlen.modeln.paramsn import ParamsN
from dpsaddlen.numericsn.precomputeinterpn import build_ze_precompute
from dpsaddlen.solversn.policy_evaln import policy_eval_step_numpy
from dpsaddlen.solversn.vfi_n_howard import vfi_n_howard


def test_phase3_fixed_point_equivalence():
    params = ParamsN(b_size=4, d_size=4, lam_size=4, ze_size=3, n_size=2, q_size=2, sig2_size=3)
    state_grids = build_state_grids(params)
    shock_grids = build_shock_grids(params)
    precomp = build_ze_precompute(state_grids, shock_grids, params)

    rng = np.random.default_rng(77)
    V0 = rng.normal(size=(
        state_grids.b.size,
        state_grids.d.size,
        state_grids.lam.size,
        state_grids.ze.size,
        shock_grids.n.size,
        shock_grids.q.size,
    )).astype(np.float64)

    V_howard, policies = vfi_n_howard(
        V0,
        state_grids,
        shock_grids,
        params,
        max_iter=120,
        tol=1e-9,
        verbose=False,
        solver="numpy",
        precomp=precomp,
        howard_steps=10,
    )
    V_eval = policy_eval_step_numpy(
        V_howard,
        state_grids,
        shock_grids,
        params,
        policies,
        precomp,
    )
    max_diff = float(np.max(np.abs(V_eval - V_howard)))
    assert max_diff < 1e-6
