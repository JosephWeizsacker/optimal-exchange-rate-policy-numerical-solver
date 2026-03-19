"""
Phase-3 tests: verify precomputed interpolation weights produce identical
results to the reference interp_1d_scalar path, and that the full VFI
produces identical output with the precomputed path wired in.
"""

import numpy as np
import pytest

from legacy.dp_saddle.grids.grids import build_grids
from legacy.dp_saddle.model.parameters import Params
from legacy.dp_saddle.model.transitions import build_joint_transition
from legacy.dp_saddle.numerics.interpolation import interp_1d_scalar
from legacy.dp_saddle.numerics.interp_precompute import ze_interp_weights
from legacy.dp_saddle.numerics.expectations import EV_zeprime_fast, EV_zeprime_preinterp
from legacy.dp_saddle.solvers.vfi import vfi


# ── Helpers ───────────────────────────────────────────────────────────────

def _tiny_grids():
    return {
        "b": np.array([-1.0, 0.0, 1.0], dtype=np.float64),
        "d": np.array([0.0, 0.5], dtype=np.float64),
        "lam": np.array([-0.5, 0.0, 0.5], dtype=np.float64),
        "ze": np.array([-0.2, 0.0, 0.2], dtype=np.float64),
        "n": np.array([-0.1, 0.1], dtype=np.float64),
        "q": np.array([-0.1, 0.1], dtype=np.float64),
    }


def _identity_joint(Nn, Nq):
    return build_joint_transition(np.eye(Nn), np.eye(Nq))


def _random_V(grids, rng):
    shape = tuple(grids[k].size for k in ("b", "d", "lam", "ze", "n", "q"))
    return rng.standard_normal(shape).astype(np.float64)


# ── ze_interp_weights correctness ────────────────────────────────────────

class TestZeInterpWeights:
    """Verify (ilo, w) produce the same result as interp_1d_scalar."""

    @pytest.mark.parametrize("x", [-0.5, -0.2, -0.15, -0.1, 0.0, 0.05, 0.1, 0.2, 0.3])
    def test_matches_interp_1d_scalar_on_various_x(self, x):
        ze_grid = np.array([-0.2, 0.0, 0.2], dtype=np.float64)
        yvals = np.array([1.0, 0.5, 2.0], dtype=np.float64)

        ref = interp_1d_scalar(ze_grid, yvals, x)

        ilo, w = ze_interp_weights(ze_grid, x)
        fast = (1.0 - w) * yvals[ilo] + w * yvals[ilo + 1]

        assert fast == pytest.approx(ref, abs=1e-15), (
            f"x={x}: ref={ref}, fast={fast}, ilo={ilo}, w={w}"
        )

    def test_matches_on_random_data(self):
        rng = np.random.default_rng(42)
        ze_grid = np.sort(rng.uniform(-1, 1, size=10)).astype(np.float64)
        yvals = rng.standard_normal(10).astype(np.float64)

        for x in rng.uniform(-1.5, 1.5, size=100):
            x = float(x)
            ref = interp_1d_scalar(ze_grid, yvals, x)
            ilo, w = ze_interp_weights(ze_grid, x)
            fast = (1.0 - w) * yvals[ilo] + w * yvals[ilo + 1]
            assert fast == pytest.approx(ref, abs=1e-14), (
                f"x={x}: ref={ref}, fast={fast}"
            )

    def test_clamp_left(self):
        ze_grid = np.array([-0.2, 0.0, 0.2], dtype=np.float64)
        ilo, w = ze_interp_weights(ze_grid, -999.0)
        assert ilo == 0
        assert w == 0.0

    def test_clamp_right(self):
        ze_grid = np.array([-0.2, 0.0, 0.2], dtype=np.float64)
        ilo, w = ze_interp_weights(ze_grid, 999.0)
        assert ilo == ze_grid.size - 2
        assert w == 1.0

    def test_exact_knot(self):
        ze_grid = np.array([-0.2, 0.0, 0.2], dtype=np.float64)
        yvals = np.array([1.0, 0.5, 2.0], dtype=np.float64)
        ilo, w = ze_interp_weights(ze_grid, 0.0)
        val = (1.0 - w) * yvals[ilo] + w * yvals[ilo + 1]
        assert val == pytest.approx(0.5, abs=1e-15)

    def test_ilo_w_bounds(self):
        """ilo in [0, N-2], w in [0, 1] for any input."""
        ze_grid = np.linspace(-0.2, 0.2, 5, dtype=np.float64)
        N = ze_grid.size
        for x in np.linspace(-1.0, 1.0, 200):
            ilo, w = ze_interp_weights(ze_grid, float(x))
            assert 0 <= ilo <= N - 2
            assert 0.0 <= w <= 1.0


# ── EV_zeprime_preinterp vs EV_zeprime_fast ──────────────────────────────

class TestEVZeprimePreinterp:
    def test_matches_EV_zeprime_fast_on_all_states(self):
        """
        For every (ib, idd, ilam, shock_idx, ze_prime_val) combo on a tiny
        grid, preinterp and fast must return the same value.
        """
        grids = _tiny_grids()
        Nn, Nq = grids["n"].size, grids["q"].size
        P_joint = _identity_joint(Nn, Nq)
        rng = np.random.default_rng(99)
        V = _random_V(grids, rng)
        ze_grid = grids["ze"]

        for ib in range(grids["b"].size):
            for idd in range(grids["d"].size):
                for ilam in range(grids["lam"].size):
                    for shock_idx in range(Nn * Nq):
                        P_row = np.asarray(P_joint[shock_idx, :], dtype=np.float64).copy()
                        if np.any(P_row < 0.0):
                            np.clip(P_row, 0.0, None, out=P_row)
                            s = P_row.sum()
                            if s > 0.0:
                                P_row /= s

                        for ze_p in [-0.5, -0.2, -0.1, 0.0, 0.1, 0.2, 0.5]:
                            ref = EV_zeprime_fast(
                                V, ze_grid, P_row, ib, idd, ilam,
                                ze_p, Nn, Nq,
                            )

                            ilo, w = ze_interp_weights(ze_grid, ze_p)
                            fast = EV_zeprime_preinterp(
                                V, P_row, ib, idd, ilam,
                                ilo, w, Nn, Nq,
                            )

                            assert fast == pytest.approx(ref, abs=1e-14), (
                                f"Mismatch at ib={ib}, idd={idd}, ilam={ilam}, "
                                f"shock={shock_idx}, ze_p={ze_p}: "
                                f"ref={ref}, fast={fast}"
                            )


# ── Full VFI integration test ────────────────────────────────────────────

class TestVFIPhase3Integration:
    @staticmethod
    def _vfi_setup():
        params = Params(
            b_size=3, d_size=2, lam_size=2, ze_size=3, n_size=2, q_size=2,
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
        P_joint = build_joint_transition(
            np.eye(grids.n.size, dtype=np.float64),
            np.eye(grids.q.size, dtype=np.float64),
        )
        shape = (grids.b.size, grids.d.size, grids.lam.size,
                 grids.ze.size, grids.n.size, grids.q.size)
        V0 = np.zeros(shape, dtype=np.float64)
        return params, grids_dict, P_joint, V0

    def test_one_iteration_fast_vs_slow(self):
        params, grids, P_joint, V0 = self._vfi_setup()

        V_slow, _ = vfi(V0, grids, P_joint, params,
                        max_iter=1, verbose=False, fast_path=False)
        V_fast, _ = vfi(V0, grids, P_joint, params,
                        max_iter=1, verbose=False, fast_path=True)

        max_diff = np.max(np.abs(V_fast - V_slow))
        assert max_diff < 1e-12, f"V max diff after 1 iter = {max_diff}"

    def test_two_iterations_fast_vs_slow(self):
        params, grids, P_joint, V0 = self._vfi_setup()

        V_slow, _, hist_slow = vfi(V0, grids, P_joint, params,
                                   max_iter=2, verbose=False,
                                   return_history=True, fast_path=False)
        V_fast, _, hist_fast = vfi(V0, grids, P_joint, params,
                                   max_iter=2, verbose=False,
                                   return_history=True, fast_path=True)

        max_diff = np.max(np.abs(V_fast - V_slow))
        assert max_diff < 1e-10, f"V max diff after 2 iters = {max_diff}"

        assert len(hist_fast) == len(hist_slow)
        for i, (hf, hs) in enumerate(zip(hist_fast, hist_slow)):
            assert hf == pytest.approx(hs, abs=1e-12), (
                f"history[{i}] mismatch: fast={hf}, slow={hs}"
            )

    def test_policies_match(self):
        params, grids, P_joint, V0 = self._vfi_setup()

        _, pol_slow = vfi(V0, grids, P_joint, params,
                          max_iter=1, verbose=False, fast_path=False)
        _, pol_fast = vfi(V0, grids, P_joint, params,
                          max_iter=1, verbose=False, fast_path=True)

        assert set(pol_slow.keys()) == set(pol_fast.keys())
        for key in pol_slow:
            for ctrl in ("bprime", "sig2", "dprime", "lamprime"):
                assert pol_fast[key][ctrl] == pytest.approx(
                    pol_slow[key][ctrl], abs=1e-14
                ), f"Policy mismatch at {key}, control={ctrl}"
