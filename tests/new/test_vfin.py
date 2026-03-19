import numpy as np

from legacy.dp_saddle.model.parameters import Params as LegacyParams
from legacy.dp_saddle.grids.grids import build_grids
from legacy.dp_saddle.model.transitions import tauchen_fixed_grid, build_joint_transition
from legacy.dp_saddle.solvers.vfi import vfi as legacy_vfi

from dpsaddlen.gridsn.stategridsn import build_state_grids
from dpsaddlen.gridsn.shocksn import build_shock_grids
from dpsaddlen.modeln.paramsn import ParamsN
from dpsaddlen.numericsn.precomputeinterpn import build_ze_precompute
from dpsaddlen.solversn.vfin import vfi_n


def test_vfi_numpy_matches_ref_one_iter():
    params_n = ParamsN(b_size=4, d_size=4, lam_size=4, ze_size=3, n_size=2, q_size=2, sig2_size=3)
    state_grids = build_state_grids(params_n)
    shock_grids = build_shock_grids(params_n)
    precomp = build_ze_precompute(state_grids, shock_grids, params_n)

    rng = np.random.default_rng(3)
    V0 = rng.normal(size=(
        state_grids.b.size,
        state_grids.d.size,
        state_grids.lam.size,
        state_grids.ze.size,
        shock_grids.n.size,
        shock_grids.q.size,
    )).astype(np.float64)

    V_ref, pol_ref = vfi_n(
        V0,
        state_grids,
        shock_grids,
        params_n,
        max_iter=1,
        tol=0.0,
        verbose=False,
        solver="ref",
    )

    V_np, pol_np = vfi_n(
        V0,
        state_grids,
        shock_grids,
        params_n,
        max_iter=1,
        tol=0.0,
        verbose=False,
        solver="numpy",
        precomp=precomp,
    )

    assert np.allclose(V_ref, V_np, atol=1e-12)
    assert pol_ref.keys() == pol_np.keys()
    for key in pol_ref:
        assert pol_ref[key] == pol_np[key]


def test_vfi_ref_matches_legacy_one_iter():
    params_n = ParamsN(b_size=4, d_size=4, lam_size=4, ze_size=3, n_size=2, q_size=2, sig2_size=3)
    params_legacy = LegacyParams(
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

    grids_legacy = build_grids(params_legacy)
    grids_dict = {
        "b": grids_legacy.b,
        "d": grids_legacy.d,
        "lam": grids_legacy.lam,
        "ze": grids_legacy.ze,
        "n": grids_legacy.n,
        "q": grids_legacy.q,
    }

    Pn = tauchen_fixed_grid(grids_legacy.n, rho=params_legacy.rho_n, sigma_eps=params_legacy.sigma_n)
    Pq = tauchen_fixed_grid(grids_legacy.q, rho=params_legacy.rho_q, sigma_eps=params_legacy.sigma_q)
    P_joint = build_joint_transition(Pn, Pq)

    rng = np.random.default_rng(4)
    V0 = rng.normal(size=(
        state_grids.b.size,
        state_grids.d.size,
        state_grids.lam.size,
        state_grids.ze.size,
        shock_grids.n.size,
        shock_grids.q.size,
    )).astype(np.float64)

    V_ref, pol_ref = vfi_n(
        V0,
        state_grids,
        shock_grids,
        params_n,
        max_iter=1,
        tol=0.0,
        verbose=False,
        solver="ref",
    )

    V_leg, pol_leg = legacy_vfi(
        V0,
        grids_dict,
        P_joint,
        params_legacy,
        max_iter=1,
        tol=0.0,
        verbose=False,
        return_history=False,
        fast_path=False,
    )

    assert np.allclose(V_ref, V_leg, atol=1e-12)
    assert pol_ref.keys() == pol_leg.keys()
    for key in pol_ref:
        assert pol_ref[key] == pol_leg[key]
