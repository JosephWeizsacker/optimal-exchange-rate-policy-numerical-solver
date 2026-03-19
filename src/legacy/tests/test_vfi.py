import numpy as np
import pytest

from legacy.dp_saddle.grids.grids import build_grids
from legacy.dp_saddle.model.parameters import Params
from legacy.dp_saddle.model.transitions import build_joint_transition
from legacy.dp_saddle.solvers import vfi as vfi_module
from legacy.dp_saddle.solvers.vfi import vfi


def _tiny_setup(b_size=2, d_size=2, lam_size=2, ze_size=2, n_size=2, q_size=2):
    params = Params(
        b_size=b_size,
        d_size=d_size,
        lam_size=lam_size,
        ze_size=ze_size,
        n_size=n_size,
        q_size=q_size,
    )
    grids = build_grids(params)
    grids_dict = {
        "b": grids.b,
        "d": grids.d,
        "lam": grids.lam,
        "ze": grids.ze,
        "n": grids.n,
        "q": grids.q,
    }
    P_n = np.eye(grids.n.size)
    P_q = np.eye(grids.q.size)
    P_joint = build_joint_transition(P_n, P_q)
    V0 = np.zeros((grids.b.size, grids.d.size, grids.lam.size, grids.ze.size, grids.n.size, grids.q.size))
    return params, grids_dict, P_joint, V0


def test_vfi_rejects_non_6d_V0():
    params, grids, P_joint, V0 = _tiny_setup()
    V_bad = np.zeros((2, 2, 2, 2))
    with pytest.raises(ValueError):
        vfi(V_bad, grids, P_joint, params, max_iter=1, verbose=False)


def test_vfi_rejects_missing_grids_key():
    params, grids, P_joint, V0 = _tiny_setup()
    grids_missing = dict(grids)
    grids_missing.pop("q")
    with pytest.raises(KeyError):
        vfi(V0, grids_missing, P_joint, params, max_iter=1, verbose=False)


def test_vfi_rejects_bad_P_joint_shape():
    params, grids, P_joint, V0 = _tiny_setup()
    P_bad = np.zeros((P_joint.shape[0], P_joint.shape[1] + 1))
    with pytest.raises(ValueError):
        vfi(V0, grids, P_bad, params, max_iter=1, verbose=False)


def test_vfi_rejects_nonstochastic_P_joint_row():
    params, grids, P_joint, V0 = _tiny_setup()
    P_bad = np.array(P_joint, dtype=np.float64, copy=True)
    P_bad[0, 0] = 1.2
    P_bad[0, 1] = -0.2
    with pytest.raises(ValueError):
        vfi(V0, grids, P_bad, params, max_iter=1, verbose=False)


def test_vfi_runs_one_iter_and_shapes_match():
    params, grids, P_joint, V0 = _tiny_setup()
    V_final, policies = vfi(V0, grids, P_joint, params, max_iter=1, verbose=False)
    assert V_final.shape == V0.shape
    assert len(policies) > 0

    # Check one policy entry keys
    any_policy = next(iter(policies.values()))
    assert "bprime" in any_policy
    assert "sig2" in any_policy
    assert "dprime" in any_policy
    assert "lamprime" in any_policy


def test_vfi_deterministic_given_same_inputs():
    params, grids, P_joint, V0 = _tiny_setup()
    V1, pol1 = vfi(V0, grids, P_joint, params, max_iter=1, verbose=False)
    V2, pol2 = vfi(V0, grids, P_joint, params, max_iter=1, verbose=False)
    assert np.allclose(V1, V2)
    assert pol1 == pol2


def test_vfi_converges_immediately_with_zero_solver(monkeypatch):
    params, grids, P_joint, V0 = _tiny_setup()

    class _Res:
        value_total = 0.0
        bprime = 0.0
        sig2 = 0.0
        dprime = 0.0
        lamprime = 0.0

    def _solver(*args, **kwargs):
        return _Res(), None

    monkeypatch.setattr(vfi_module, "solve_saddle_single_state", _solver)

    V_final, policies, history = vfi(V0, grids, P_joint, params, max_iter=5, tol=1e-12,
                                     verbose=False, return_history=True, fast_path=False)

    assert np.allclose(V_final, 0.0)
    assert history[0] == 0.0
    assert len(history) == 1
    assert len(policies) > 0


def test_vfi_converges_in_two_iters_with_constant_solver(monkeypatch):
    params, grids, P_joint, V0 = _tiny_setup()

    class _Res:
        value_total = 1.0
        bprime = 0.0
        sig2 = 0.0
        dprime = 0.0
        lamprime = 0.0

    def _solver(*args, **kwargs):
        return _Res(), None

    monkeypatch.setattr(vfi_module, "solve_saddle_single_state", _solver)

    V_final, _, history = vfi(V0, grids, P_joint, params, max_iter=5, tol=1e-12,
                              verbose=False, return_history=True, fast_path=False)

    assert np.allclose(V_final, 1.0)
    assert len(history) == 2
    assert history[0] == pytest.approx(1.0)
    assert history[1] == pytest.approx(0.0)
