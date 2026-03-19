import numpy as np

from dpsaddlen.gridsn.stategridsn import build_state_grids
from dpsaddlen.gridsn.shocksn import build_shock_grids
from dpsaddlen.modeln.paramsn import ParamsN
from dpsaddlen.numericsn.precomputeinterpn import build_ze_precompute
from dpsaddlen.solversn.vfi_n_policy_arrays import vfi_n_policy_arrays
from dpsaddlen.solversn.vfi_n_howard import vfi_n_howard


def test_phase3_howard_zero_steps_equivalence():
    params = ParamsN(b_size=4, d_size=4, lam_size=4, ze_size=3, n_size=2, q_size=2, sig2_size=3)
    state_grids = build_state_grids(params)
    shock_grids = build_shock_grids(params)
    precomp = build_ze_precompute(state_grids, shock_grids, params)

    rng = np.random.default_rng(33)
    V0 = rng.normal(size=(
        state_grids.b.size,
        state_grids.d.size,
        state_grids.lam.size,
        state_grids.ze.size,
        shock_grids.n.size,
        shock_grids.q.size,
    )).astype(np.float64)

    V_phase1, pol_phase1 = vfi_n_policy_arrays(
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

    V_howard, pol_howard = vfi_n_howard(
        V0,
        state_grids,
        shock_grids,
        params,
        max_iter=1,
        tol=0.0,
        verbose=False,
        solver="numpy",
        precomp=precomp,
        howard_steps=0,
    )

    assert np.allclose(V_phase1, V_howard, atol=1e-12)
    assert np.array_equal(pol_phase1.ibp, pol_howard.ibp)
    assert np.array_equal(pol_phase1.isig2, pol_howard.isig2)
    assert np.array_equal(pol_phase1.idp, pol_howard.idp)
    assert np.array_equal(pol_phase1.ilp, pol_howard.ilp)
