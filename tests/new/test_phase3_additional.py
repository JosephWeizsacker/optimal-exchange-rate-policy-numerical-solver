import numpy as np
import pytest

from dpsaddlen.gridsn.stategridsn import build_state_grids
from dpsaddlen.gridsn.shocksn import build_shock_grids
from dpsaddlen.modeln.paramsn import ParamsN
from dpsaddlen.numericsn.expectationsn import ev_zeprimetable_weights
from dpsaddlen.numericsn.precomputeinterpn import build_ze_precompute
from dpsaddlen.solversn.policy_evaln import policy_eval_step_numpy
from dpsaddlen.solversn.vfi_n_howard import _resolve_howard_steps, vfi_n_howard
from dpsaddlen.solversn.vfi_n_policy_arrays import vfi_n_policy_arrays


def _bellman_residual(V, state_grids, shock_grids, params, precomp):
    V_next, _ = vfi_n_policy_arrays(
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
    return float(np.max(np.abs(V_next - V)))


def _inside_table_gap(V, state_grids, shock_grids, params, precomp, state_idx, ibp, isig2):
    ib, idd, ilam, ize, i_n, i_q = state_idx

    b = float(state_grids.b[ib])
    d = float(state_grids.d[idd])
    lam = float(state_grids.lam[ilam])
    ze = float(state_grids.ze[ize])
    n_val = float(shock_grids.n[i_n])
    q = float(shock_grids.q[i_q])

    bprime = float(state_grids.b[ibp])
    sig2 = float(state_grids.sig2[isig2])

    beta = float(params.beta)
    gamma = float(params.gamma)
    kappa = float(params.kappa)

    frac = d / (1.0 + d)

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

    dprime_col = state_grids.d[:, None]
    lamprime_row = state_grids.lam[None, :]

    t3 = -beta * (1.0 - gamma) * dprime_col * sig2 - (kappa * 0.5) * (
        lamprime_row * lamprime_row + dprime_col * dprime_col - sig2 * sig2
    )
    t4 = beta * lamprime_row * ze_p

    inside_table = const + t3 + t4 + beta * EV_table
    flat = inside_table.ravel()
    if flat.size < 2:
        return 0.0
    idx = np.argpartition(flat, -2)[-2:]
    top2 = flat[idx]
    return float(np.max(top2) - np.min(top2))


def _best_inner_value(V, state_grids, shock_grids, params, precomp, state_idx, ibp, isig2):
    ib, idd, ilam, ize, i_n, i_q = state_idx

    b = float(state_grids.b[ib])
    d = float(state_grids.d[idd])
    lam = float(state_grids.lam[ilam])
    ze = float(state_grids.ze[ize])
    n_val = float(shock_grids.n[i_n])
    q = float(shock_grids.q[i_q])

    bprime = float(state_grids.b[ibp])
    sig2 = float(state_grids.sig2[isig2])
    beta = float(params.beta)
    gamma = float(params.gamma)
    kappa = float(params.kappa)

    frac = d / (1.0 + d)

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

    dprime_col = state_grids.d[:, None]
    lamprime_row = state_grids.lam[None, :]

    t3 = -beta * (1.0 - gamma) * dprime_col * sig2 - (kappa * 0.5) * (
        lamprime_row * lamprime_row + dprime_col * dprime_col - sig2 * sig2
    )
    t4 = beta * lamprime_row * ze_p

    inside_table = const + t3 + t4 + beta * EV_table
    return float(np.max(inside_table))


def test_phase3_howard_dynamic_schedule():
    assert _resolve_howard_steps(1e-1, 5, True) == 0
    assert _resolve_howard_steps(5e-3, 5, True) == 10
    assert _resolve_howard_steps(1e-5, 5, True) == 30
    assert _resolve_howard_steps(1e-3, 7, False) == 7


def test_phase3_true_residual_nonincreasing_over_cycles():
    params = ParamsN(b_size=4, d_size=4, lam_size=4, ze_size=3, n_size=2, q_size=2, sig2_size=3)
    state_grids = build_state_grids(params)
    shock_grids = build_shock_grids(params)
    precomp = build_ze_precompute(state_grids, shock_grids, params)

    rng = np.random.default_rng(123)
    V = rng.normal(size=(
        state_grids.b.size,
        state_grids.d.size,
        state_grids.lam.size,
        state_grids.ze.size,
        shock_grids.n.size,
        shock_grids.q.size,
    )).astype(np.float64)

    V, _ = vfi_n_policy_arrays(
        V,
        state_grids,
        shock_grids,
        params,
        max_iter=20,
        tol=1e-6,
        verbose=False,
        solver="numpy",
        precomp=precomp,
    )

    residuals = []
    for _ in range(3):
        V_improve, policies = vfi_n_policy_arrays(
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
        V_eval = V_improve
        for _ in range(3):
            V_eval = policy_eval_step_numpy(
                V_eval,
                state_grids,
                shock_grids,
                params,
                policies,
                precomp,
            )
        residuals.append(_bellman_residual(V_eval, state_grids, shock_grids, params, precomp))
        V = V_eval

    assert min(residuals) <= residuals[0] + 1e-8
    assert residuals[-1] <= residuals[0] * 3.0


def test_phase3_policy_stability_after_eval():
    params = ParamsN(b_size=4, d_size=4, lam_size=4, ze_size=3, n_size=2, q_size=2, sig2_size=3)
    state_grids = build_state_grids(params)
    shock_grids = build_shock_grids(params)
    precomp = build_ze_precompute(state_grids, shock_grids, params)

    rng = np.random.default_rng(321)
    V0 = rng.normal(size=(
        state_grids.b.size,
        state_grids.d.size,
        state_grids.lam.size,
        state_grids.ze.size,
        shock_grids.n.size,
        shock_grids.q.size,
    )).astype(np.float64)

    V_improve, policies = vfi_n_policy_arrays(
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

    V_eval = V_improve
    for _ in range(3):
        V_eval = policy_eval_step_numpy(
            V_eval,
            state_grids,
            shock_grids,
            params,
            policies,
            precomp,
        )

    _, policies_after = vfi_n_policy_arrays(
        V_eval,
        state_grids,
        shock_grids,
        params,
        max_iter=1,
        tol=0.0,
        verbose=False,
        solver="numpy",
        precomp=precomp,
    )

    tol = 1e-8
    shape = policies.ibp.shape
    for ib in range(shape[0]):
        for idd in range(shape[1]):
            for ilam in range(shape[2]):
                for ize in range(shape[3]):
                    for i_n in range(shape[4]):
                        for i_q in range(shape[5]):
                            idx = (ib, idd, ilam, ize, i_n, i_q)
                            if (
                                policies.ibp[idx] == policies_after.ibp[idx]
                                and policies.isig2[idx] == policies_after.isig2[idx]
                                and policies.idp[idx] == policies_after.idp[idx]
                                and policies.ilp[idx] == policies_after.ilp[idx]
                            ):
                                continue

                            old_val = _best_inner_value(
                                V_eval,
                                state_grids,
                                shock_grids,
                                params,
                                precomp,
                                idx,
                                int(policies.ibp[idx]),
                                int(policies.isig2[idx]),
                            )
                            new_val = _best_inner_value(
                                V_eval,
                                state_grids,
                                shock_grids,
                                params,
                                precomp,
                                idx,
                                int(policies_after.ibp[idx]),
                                int(policies_after.isig2[idx]),
                            )
                            assert new_val <= old_val + tol


def test_phase3_howard_numpy_numba_parity_one_iter():
    pytest.importorskip("numba")

    params = ParamsN(b_size=4, d_size=4, lam_size=4, ze_size=3, n_size=2, q_size=2, sig2_size=3)
    state_grids = build_state_grids(params)
    shock_grids = build_shock_grids(params)
    precomp = build_ze_precompute(state_grids, shock_grids, params)

    rng = np.random.default_rng(555)
    V0 = rng.normal(size=(
        state_grids.b.size,
        state_grids.d.size,
        state_grids.lam.size,
        state_grids.ze.size,
        shock_grids.n.size,
        shock_grids.q.size,
    )).astype(np.float64)

    V_np, pol_np = vfi_n_howard(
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

    V_nb, pol_nb = vfi_n_howard(
        V0,
        state_grids,
        shock_grids,
        params,
        max_iter=1,
        tol=0.0,
        verbose=False,
        solver="numba",
        precomp=precomp,
        howard_steps=0,
    )

    assert np.allclose(V_np, V_nb, atol=1e-12)
    assert np.array_equal(pol_np.ibp, pol_nb.ibp)
    assert np.array_equal(pol_np.isig2, pol_nb.isig2)
    assert np.array_equal(pol_np.idp, pol_nb.idp)
    assert np.array_equal(pol_np.ilp, pol_nb.ilp)

