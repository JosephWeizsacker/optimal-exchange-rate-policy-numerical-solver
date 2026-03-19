import numpy as np
import pytest

from dpsaddlen.gridsn.stategridsn import build_state_grids
from dpsaddlen.gridsn.shocksn import build_shock_grids
from dpsaddlen.modeln.paramsn import ParamsN
from dpsaddlen.numericsn.precomputeinterpn import build_ze_precompute
from dpsaddlen.solversn.policiesn import policy_dict_to_idx
from dpsaddlen.solversn.vfin import vfi_n
from dpsaddlen.solversn.vfi_n_policy_arrays import vfi_n_policy_arrays

pytest.importorskip("numba")


def test_phase1_policy_arrays_equivalence():
    params_n = ParamsN(b_size=4, d_size=4, lam_size=4, ze_size=3, n_size=2, q_size=2, sig2_size=3)
    state_grids = build_state_grids(params_n)
    shock_grids = build_shock_grids(params_n)
    precomp = build_ze_precompute(state_grids, shock_grids, params_n)

    rng = np.random.default_rng(123)
    V0 = rng.normal(size=(
        state_grids.b.size,
        state_grids.d.size,
        state_grids.lam.size,
        state_grids.ze.size,
        shock_grids.n.size,
        shock_grids.q.size,
    )).astype(np.float64)

    V_dict, policies_dict = vfi_n(
        V0,
        state_grids,
        shock_grids,
        params_n,
        max_iter=1,
        tol=0.0,
        verbose=False,
        solver="numba",
        precomp=precomp,
    )

    V_arr, policies_arr = vfi_n_policy_arrays(
        V0,
        state_grids,
        shock_grids,
        params_n,
        max_iter=1,
        tol=0.0,
        verbose=False,
        solver="numba",
        precomp=precomp,
    )

    assert np.allclose(V_dict, V_arr, atol=1e-12)

    policies_from_dict = policy_dict_to_idx(
        policies_dict, state_grids, V_dict.shape
    )

    assert np.array_equal(policies_from_dict.ibp, policies_arr.ibp)
    assert np.array_equal(policies_from_dict.isig2, policies_arr.isig2)
    assert np.array_equal(policies_from_dict.idp, policies_arr.idp)
    assert np.array_equal(policies_from_dict.ilp, policies_arr.ilp)
