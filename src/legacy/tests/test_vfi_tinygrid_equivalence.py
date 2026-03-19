"""
VFI tiny-grid equivalence: verify that the fast-path VFI produces the
same V and policies as the reference (slow) path.
"""

import numpy as np
import pytest

from legacy.dp_saddle.grids.grids import build_grids
from legacy.dp_saddle.model.parameters import Params
from legacy.dp_saddle.model.transitions import build_joint_transition
from legacy.dp_saddle.solvers.vfi import vfi


def _tiny_setup():
    params = Params(
        b_size=3,
        d_size=2,
        lam_size=2,
        ze_size=3,
        n_size=2,
        q_size=2,
    )
    grids = build_grids(params)
    grids_dict = {
        "b": np.asarray(grids.b, dtype=np.float64),
        "d": np.asarray(grids.d, dtype=np.float64),
        "lam": np.asarray(grids.lam, dtype=np.float64),
        "ze": np.asarray(grids.ze, dtype=np.float64),
        "n": np.asarray(grids.n, dtype=np.float64),
        "q": np.asarray(grids.q, dtype=np.float64),
    }
    P_n = np.eye(grids.n.size, dtype=np.float64)
    P_q = np.eye(grids.q.size, dtype=np.float64)
    P_joint = build_joint_transition(P_n, P_q)
    shape = (grids.b.size, grids.d.size, grids.lam.size,
             grids.ze.size, grids.n.size, grids.q.size)
    V0 = np.zeros(shape, dtype=np.float64)
    return params, grids_dict, P_joint, V0


class TestVFITinyGridEquivalence:
    def test_one_iteration_V_matches(self):
        """After 1 VFI iteration, fast and slow V arrays must be identical."""
        params, grids, P_joint, V0 = _tiny_setup()

        V_slow, pol_slow = vfi(
            V0, grids, P_joint, params,
            max_iter=1, verbose=False, fast_path=False,
        )
        V_fast, pol_fast = vfi(
            V0, grids, P_joint, params,
            max_iter=1, verbose=False, fast_path=True,
        )

        max_diff = np.max(np.abs(V_fast - V_slow))
        assert max_diff < 1e-12, f"V max diff after 1 iter = {max_diff}"

    def test_two_iterations_V_matches(self):
        """After 2 VFI iterations, fast and slow V arrays must be identical."""
        params, grids, P_joint, V0 = _tiny_setup()

        V_slow, pol_slow, hist_slow = vfi(
            V0, grids, P_joint, params,
            max_iter=2, verbose=False, return_history=True, fast_path=False,
        )
        V_fast, pol_fast, hist_fast = vfi(
            V0, grids, P_joint, params,
            max_iter=2, verbose=False, return_history=True, fast_path=True,
        )

        max_diff = np.max(np.abs(V_fast - V_slow))
        assert max_diff < 1e-10, f"V max diff after 2 iters = {max_diff}"

        # History sup-norm diffs should also match
        assert len(hist_fast) == len(hist_slow)
        for i, (hf, hs) in enumerate(zip(hist_fast, hist_slow)):
            assert hf == pytest.approx(hs, abs=1e-12), (
                f"history[{i}] mismatch: fast={hf}, slow={hs}"
            )

    def test_policies_match(self):
        """After 1 iteration, policies from fast and slow must agree."""
        params, grids, P_joint, V0 = _tiny_setup()

        _, pol_slow = vfi(
            V0, grids, P_joint, params,
            max_iter=1, verbose=False, fast_path=False,
        )
        _, pol_fast = vfi(
            V0, grids, P_joint, params,
            max_iter=1, verbose=False, fast_path=True,
        )

        assert set(pol_slow.keys()) == set(pol_fast.keys())

        for key in pol_slow:
            for ctrl in ("bprime", "sig2", "dprime", "lamprime"):
                assert pol_fast[key][ctrl] == pytest.approx(
                    pol_slow[key][ctrl], abs=1e-14
                ), f"Policy mismatch at {key}, control={ctrl}"

    def test_fast_path_shapes_correct(self):
        """Shapes and dtypes from fast path match expectations."""
        params, grids, P_joint, V0 = _tiny_setup()

        V_final, policies = vfi(
            V0, grids, P_joint, params,
            max_iter=1, verbose=False, fast_path=True,
        )

        assert V_final.shape == V0.shape
        assert V_final.dtype == np.float64
        assert len(policies) > 0
        any_pol = next(iter(policies.values()))
        assert set(any_pol.keys()) == {"bprime", "sig2", "dprime", "lamprime"}
