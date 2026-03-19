import time

import numpy as np

from dpsaddlen.gridsn.stategridsn import build_state_grids
from dpsaddlen.gridsn.shocksn import build_shock_grids
from dpsaddlen.modeln.paramsn import ParamsN
from dpsaddlen.numericsn.precomputeinterpn import build_ze_precompute
from dpsaddlen.solversn.policy_evaln import policy_eval_step_numpy
from dpsaddlen.solversn.vfi_n_howard import vfi_n_howard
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


def test_phase3_howard_bellman_residual_not_worse():
    params = ParamsN(b_size=4, d_size=4, lam_size=4, ze_size=3, n_size=2, q_size=2, sig2_size=3)
    state_grids = build_state_grids(params)
    shock_grids = build_shock_grids(params)
    precomp = build_ze_precompute(state_grids, shock_grids, params)

    rng = np.random.default_rng(101)
    V0 = rng.normal(size=(
        state_grids.b.size,
        state_grids.d.size,
        state_grids.lam.size,
        state_grids.ze.size,
        shock_grids.n.size,
        shock_grids.q.size,
    )).astype(np.float64)

    V_base, _ = vfi_n_policy_arrays(
        V0,
        state_grids,
        shock_grids,
        params,
        max_iter=80,
        tol=1e-8,
        verbose=False,
        solver="numpy",
        precomp=precomp,
    )

    V_howard, _ = vfi_n_howard(
        V0,
        state_grids,
        shock_grids,
        params,
        max_iter=80,
        tol=1e-8,
        verbose=False,
        solver="numpy",
        precomp=precomp,
        howard_steps=8,
    )

    res_base = _bellman_residual(V_base, state_grids, shock_grids, params, precomp)
    res_howard = _bellman_residual(V_howard, state_grids, shock_grids, params, precomp)

    print(f"\nBellman residuals: base={res_base:.3e}, howard={res_howard:.3e}")
    assert res_howard <= res_base + 1e-8


def test_phase3_policy_eval_contracts():
    params = ParamsN(b_size=4, d_size=4, lam_size=4, ze_size=3, n_size=2, q_size=2, sig2_size=3)
    state_grids = build_state_grids(params)
    shock_grids = build_shock_grids(params)
    precomp = build_ze_precompute(state_grids, shock_grids, params)

    rng = np.random.default_rng(202)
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

    V1 = policy_eval_step_numpy(V0, state_grids, shock_grids, params, policies_idx, precomp)
    V2 = policy_eval_step_numpy(V1, state_grids, shock_grids, params, policies_idx, precomp)

    diff1 = float(np.max(np.abs(V1 - V0)))
    diff2 = float(np.max(np.abs(V2 - V1)))

    print(f"\nPolicy eval contraction: diff1={diff1:.3e}, diff2={diff2:.3e}")
    assert diff2 <= diff1 + 1e-10


def test_phase3_howard_true_bellman_residual_after_cycle():
    params = ParamsN(b_size=4, d_size=4, lam_size=4, ze_size=3, n_size=2, q_size=2, sig2_size=3)
    state_grids = build_state_grids(params)
    shock_grids = build_shock_grids(params)
    precomp = build_ze_precompute(state_grids, shock_grids, params)

    rng = np.random.default_rng(303)
    V_init = rng.normal(size=(
        state_grids.b.size,
        state_grids.d.size,
        state_grids.lam.size,
        state_grids.ze.size,
        shock_grids.n.size,
        shock_grids.q.size,
    )).astype(np.float64)

    V0, _ = vfi_n_policy_arrays(
        V_init,
        state_grids,
        shock_grids,
        params,
        max_iter=30,
        tol=1e-6,
        verbose=False,
        solver="numpy",
        precomp=precomp,
    )

    V_improve, policies_idx = vfi_n_policy_arrays(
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
    for _ in range(4):
        V_eval = policy_eval_step_numpy(
            V_eval,
            state_grids,
            shock_grids,
            params,
            policies_idx,
            precomp,
        )

    res_base = _bellman_residual(V_improve, state_grids, shock_grids, params, precomp)
    res_howard = _bellman_residual(V_eval, state_grids, shock_grids, params, precomp)

    print(f"\nTrue Bellman residuals: base={res_base:.3e}, after_howard={res_howard:.3e}")
    assert res_howard <= res_base + 1e-8


def test_phase3_howard_performance_regression():
    params = ParamsN(b_size=4, d_size=4, lam_size=4, ze_size=3, n_size=2, q_size=2, sig2_size=3)
    state_grids = build_state_grids(params)
    shock_grids = build_shock_grids(params)
    precomp = build_ze_precompute(state_grids, shock_grids, params)

    rng = np.random.default_rng(777)
    V0 = rng.normal(size=(
        state_grids.b.size,
        state_grids.d.size,
        state_grids.lam.size,
        state_grids.ze.size,
        shock_grids.n.size,
        shock_grids.q.size,
    )).astype(np.float64)

    start = time.perf_counter()
    vfi_n_policy_arrays(
        V0,
        state_grids,
        shock_grids,
        params,
        max_iter=2,
        tol=0.0,
        verbose=False,
        solver="numpy",
        precomp=precomp,
    )
    base_time = time.perf_counter() - start

    start = time.perf_counter()
    vfi_n_howard(
        V0,
        state_grids,
        shock_grids,
        params,
        max_iter=2,
        tol=0.0,
        verbose=False,
        solver="numpy",
        precomp=precomp,
        howard_steps=2,
    )
    howard_time = time.perf_counter() - start

    print(f"\nPerformance regression: base={base_time:.3f}s, howard={howard_time:.3f}s")
    assert howard_time <= base_time * 1.5 + 0.02
