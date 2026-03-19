import numpy as np

from dpsaddlen.gridsn.stategridsn import build_state_grids
from dpsaddlen.gridsn.shocksn import build_shock_grids
from dpsaddlen.modeln.paramsn import ParamsN
from dpsaddlen.numericsn.expectationsn import ev_zeprimetable_weights
from dpsaddlen.numericsn.precomputeinterpn import build_ze_precompute
from dpsaddlen.solversn.policy_evaln import policy_eval_step_numpy
from dpsaddlen.solversn.vfi_n_policy_arrays import vfi_n_policy_arrays


def _manual_value_at_state(V, state_grids, shock_grids, params, precomp, policies_idx, state_idx):
    ib, idd, ilam, ize, i_n, i_q = state_idx

    ibp = int(policies_idx.ibp[state_idx])
    isig2 = int(policies_idx.isig2[state_idx])
    idp = int(policies_idx.idp[state_idx])
    ilp = int(policies_idx.ilp[state_idx])

    b = float(state_grids.b[ib])
    d = float(state_grids.d[idd])
    lam = float(state_grids.lam[ilam])
    ze = float(state_grids.ze[ize])
    n_val = float(shock_grids.n[i_n])
    q = float(shock_grids.q[i_q])

    bprime = float(state_grids.b[ibp])
    sig2 = float(state_grids.sig2[isig2])
    dprime = float(state_grids.d[idp])
    lamprime = float(state_grids.lam[ilp])

    beta = float(params.beta)
    gamma = float(params.gamma)
    kappa = float(params.kappa)

    frac = d / (1.0 + d)
    outside = (1.0 - gamma) * frac * (ze * ze)

    x = b - beta * bprime
    y = x - q
    const = (
        gamma * (x * x)
        + (1.0 - gamma) * frac * (y * y)
        - ((2.0 * (1.0 - gamma) * frac * ze) + lam) * x
    )

    ze_p = (b - beta * bprime) + params.omega * sig2 * (n_val - bprime)
    ilo, w = precomp.lookup(ib, i_n, ibp, isig2)

    shock_idx = i_n * shock_grids.q.size + i_q
    P_row = np.asarray(shock_grids.Pjoint[shock_idx, :], dtype=np.float64)
    weights = P_row.reshape(shock_grids.n.size, shock_grids.q.size)

    EV_table = ev_zeprimetable_weights(V, weights, ibp, int(ilo), float(w))
    ev = float(EV_table[idp, ilp])

    t3 = -beta * (1.0 - gamma) * dprime * sig2 - (kappa * 0.5) * (
        lamprime * lamprime + dprime * dprime - sig2 * sig2
    )
    t4 = beta * lamprime * ze_p

    inside = const + t3 + t4 + beta * ev
    return outside + inside


def test_phase2_policy_eval_matches_manual():
    params = ParamsN(b_size=4, d_size=4, lam_size=4, ze_size=3, n_size=2, q_size=2, sig2_size=3)
    state_grids = build_state_grids(params)
    shock_grids = build_shock_grids(params)
    precomp = build_ze_precompute(state_grids, shock_grids, params)

    rng = np.random.default_rng(7)
    V0 = rng.normal(size=(
        state_grids.b.size,
        state_grids.d.size,
        state_grids.lam.size,
        state_grids.ze.size,
        shock_grids.n.size,
        shock_grids.q.size,
    )).astype(np.float64)

    V_next, policies_idx = vfi_n_policy_arrays(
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

    V_eval = policy_eval_step_numpy(
        V0,
        state_grids,
        shock_grids,
        params,
        policies_idx,
        precomp,
    )

    state_idx = (1, 2, 1, 1, 0, 1)
    manual_val = _manual_value_at_state(
        V0,
        state_grids,
        shock_grids,
        params,
        precomp,
        policies_idx,
        state_idx,
    )

    assert np.allclose(V_eval[state_idx], manual_val, atol=1e-12)
    assert np.isfinite(V_eval[state_idx])
    assert np.isfinite(V_next[state_idx])


def test_phase2_policy_eval_responds_to_policy_change():
    params = ParamsN(b_size=4, d_size=4, lam_size=4, ze_size=3, n_size=2, q_size=2, sig2_size=3)
    state_grids = build_state_grids(params)
    shock_grids = build_shock_grids(params)
    precomp = build_ze_precompute(state_grids, shock_grids, params)

    V = np.arange(
        state_grids.b.size
        * state_grids.d.size
        * state_grids.lam.size
        * state_grids.ze.size
        * shock_grids.n.size
        * shock_grids.q.size,
        dtype=np.float64,
    ).reshape(
        state_grids.b.size,
        state_grids.d.size,
        state_grids.lam.size,
        state_grids.ze.size,
        shock_grids.n.size,
        shock_grids.q.size,
    )

    _, policies_idx = vfi_n_policy_arrays(
        V,
        state_grids,
        shock_grids,
        params,
        max_iter=1,
        tol=0.0,
        verbose=False,
        solver="numpy",
        precomp=precomp,
    )

    V_eval = policy_eval_step_numpy(
        V,
        state_grids,
        shock_grids,
        params,
        policies_idx,
        precomp,
    )

    state_idx = (1, 1, 1, 1, 0, 0)
    original_val = V_eval[state_idx]

    policies_mut = policies_idx
    ibp_old = int(policies_mut.ibp[state_idx])
    policies_mut.ibp[state_idx] = (ibp_old + 1) % state_grids.b.size

    V_eval_mut = policy_eval_step_numpy(
        V,
        state_grids,
        shock_grids,
        params,
        policies_mut,
        precomp,
    )

    assert not np.isclose(original_val, V_eval_mut[state_idx])
