"""
Tests verifying that current-period shocks (n,q) are correctly used in the Bellman operator.

These tests verify the fix for the second correctness bug: (n,q) are stochastic Markov
shocks with transition matrix P_joint, not constants. The Bellman operator must use
the CURRENT shock (n_t, q_t) for flow payoffs and state transitions, and sum over
future shocks (n_{t+1}, q_{t+1}) using P_joint[shock_idx, :].

Tests will FAIL under old buggy code that used grids["n"][0], grids["q"][0] and
PASS under correct code that uses grids["n"][i_n_cur], grids["q"][i_q_cur].
"""

import numpy as np
import pytest

from legacy.dp_saddle.model.parameters import Params
from legacy.dp_saddle.model.transitions import build_joint_transition
from legacy.dp_saddle.numerics.saddle_solver import (
    solve_saddle_single_state,
    solve_saddle_single_state_fast,
    build_precomputed,
)
from legacy.dp_saddle.numerics.expectations import EV_zeprime_preinterp
from legacy.dp_saddle.numerics.interp_precompute import ze_interp_weights


def _identity_joint(Nn, Nq):
    """Create identity transition matrix for shocks."""
    Pn = np.eye(Nn, dtype=np.float64)
    Pq = np.eye(Nq, dtype=np.float64)
    return build_joint_transition(Pn, Pq)


class TestCurrentNAffectsPolicy:
    """Test 1: Current n affects ze' and therefore policy."""

    def test_different_n_gives_different_policy(self):
        """
        With Nn=2, different shock_idx (0 vs 1) should give different policies
        because ze' = (b - beta*b') + omega*sig2*(n - b') depends on current n.

        Under old buggy code: n=grids["n"][0] always → policies identical
        Under correct code: n varies with shock_idx → policies differ
        """
        # Setup grids with VERY different n values
        grids = {
            "b": np.linspace(-1.0, 1.0, 3, dtype=np.float64),
            "d": np.linspace(0.0, 0.3, 2, dtype=np.float64),
            "lam": np.linspace(-0.5, 0.5, 2, dtype=np.float64),
            "ze": np.linspace(-0.2, 0.2, 4, dtype=np.float64),
            "n": np.array([0.0, 10.0], dtype=np.float64),  # Very different!
            "q": np.array([0.0], dtype=np.float64),
        }

        # Construct V so higher ze' → higher continuation value
        # V[ib, id, ilam, ize, in_, iq] = 100 * ze_grid[ize]
        V = np.zeros((3, 2, 2, 4, 2, 1), dtype=np.float64)
        for ize in range(4):
            V[:, :, :, ize, :, :] = 100.0 * grids["ze"][ize]

        P_joint = _identity_joint(2, 1)

        # Parameters with omega>0 so n matters for ze'
        params = Params(beta=0.95, gamma=0.3, omega=2.0, kappa=1e-4,
                        sig2_min=0.0, sig2_max=0.05, sig2_size=3)

        state_idx = (1, 0, 0, 2)  # Same state for both

        # Solve with shock_idx=0 → n=0.0
        res0, _ = solve_saddle_single_state_fast(
            V, grids, P_joint, params, state_idx, shock_idx=0
        )

        # Solve with shock_idx=1 → n=10.0
        res1, _ = solve_saddle_single_state_fast(
            V, grids, P_joint, params, state_idx, shock_idx=1
        )

        # Policies MUST differ because n enters ze' formula
        # At minimum, sig2 or bprime should differ
        policies_differ = (
            abs(res0.bprime - res1.bprime) > 1e-10 or
            abs(res0.sig2 - res1.sig2) > 1e-10
        )

        assert policies_differ, (
            f"Policies should differ across n shocks.\n"
            f"shock_idx=0 (n=0.0): bprime={res0.bprime:.6f}, sig2={res0.sig2:.6f}\n"
            f"shock_idx=1 (n=10.0): bprime={res1.bprime:.6f}, sig2={res1.sig2:.6f}\n"
            f"If identical, bug is NOT fixed (still using grids['n'][0])."
        )

    def test_slow_solver_also_respects_current_n(self):
        """Verify slow solver also uses current n (not just fast solver)."""
        grids = {
            "b": np.linspace(-1.0, 1.0, 3, dtype=np.float64),
            "d": np.linspace(0.0, 0.3, 2, dtype=np.float64),
            "lam": np.linspace(-0.5, 0.5, 2, dtype=np.float64),
            "ze": np.linspace(-0.2, 0.2, 4, dtype=np.float64),
            "n": np.array([0.0, 5.0], dtype=np.float64),
            "q": np.array([0.0], dtype=np.float64),
        }

        # V increasing in ze to make continuation matter
        V = np.zeros((3, 2, 2, 4, 2, 1), dtype=np.float64)
        for ize in range(4):
            V[:, :, :, ize, :, :] = 50.0 * grids["ze"][ize]

        P_joint = _identity_joint(2, 1)
        params = Params(beta=0.95, gamma=0.3, omega=3.0, kappa=1e-4,
                        sig2_min=0.0, sig2_max=0.05, sig2_size=3)

        state_idx = (1, 0, 0, 2)

        res0, _ = solve_saddle_single_state(
            V, grids, P_joint, params, state_idx, shock_idx=0, validate_ev=False
        )
        res1, _ = solve_saddle_single_state(
            V, grids, P_joint, params, state_idx, shock_idx=1, validate_ev=False
        )

        policies_differ = (
            abs(res0.bprime - res1.bprime) > 1e-10 or
            abs(res0.sig2 - res1.sig2) > 1e-10
        )

        assert policies_differ, (
            f"Slow solver should also respect current n.\n"
            f"shock_idx=0: bprime={res0.bprime:.6f}, sig2={res0.sig2:.6f}\n"
            f"shock_idx=1: bprime={res1.bprime:.6f}, sig2={res1.sig2:.6f}"
        )


class TestCurrentQAffectsPolicy:
    """Test 2: Current q affects flow payoff and therefore policy."""

    def test_different_q_gives_different_policy(self):
        """
        With Nq=2, different shock_idx should give different policies
        because flow payoff contains y = x - q where x = b - beta*b'.

        Under old buggy code: q=grids["q"][0] always → policies identical
        Under correct code: q varies with shock_idx → policies differ
        """
        # Setup grids with VERY different q values
        grids = {
            "b": np.linspace(-0.5, 0.5, 3, dtype=np.float64),
            "d": np.linspace(0.0, 0.2, 2, dtype=np.float64),
            "lam": np.linspace(-0.3, 0.3, 2, dtype=np.float64),
            "ze": np.linspace(-0.1, 0.1, 4, dtype=np.float64),
            "n": np.array([0.0], dtype=np.float64),
            "q": np.array([-5.0, 5.0], dtype=np.float64),  # Symmetric around zero
        }

        # V that rewards higher ze' (so continuation matters and optimizer is active)
        rng = np.random.default_rng(999)
        V = rng.standard_normal((3, 2, 2, 4, 1, 2)) * 0.5
        for ize in range(4):
            V[:, :, :, ize, :, :] += 20.0 * grids["ze"][ize]

        P_joint = _identity_joint(1, 2)
        params = Params(beta=0.95, gamma=0.5, omega=1.5, kappa=5e-5,
                        sig2_min=0.0, sig2_max=0.03, sig2_size=4)

        state_idx = (1, 0, 0, 2)

        # shock_idx=0 → i_q=0 → q=-5.0
        res0, _ = solve_saddle_single_state_fast(
            V, grids, P_joint, params, state_idx, shock_idx=0
        )

        # shock_idx=1 → i_q=1 → q=5.0
        res1, _ = solve_saddle_single_state_fast(
            V, grids, P_joint, params, state_idx, shock_idx=1
        )

        # Values MUST differ because q enters y = (b - beta*b') - q in flow payoff
        value_differs = abs(res0.value_total - res1.value_total) > 1e-6

        assert value_differs, (
            f"Values should differ across q shocks.\n"
            f"shock_idx=0 (q=-5.0): value={res0.value_total:.8f}\n"
            f"shock_idx=1 (q=5.0): value={res1.value_total:.8f}\n"
            f"Difference: {abs(res0.value_total - res1.value_total):.8e}\n"
            f"If identical, bug is NOT fixed (still using grids['q'][0])."
        )


class TestSlowFastAgreeWithVaryingNQ:
    """Test 3: Slow and fast solvers agree with varying (n,q)."""

    @pytest.mark.parametrize("shock_idx", [0, 1, 2, 3])
    def test_slow_fast_agree_all_shocks(self, shock_idx):
        """
        On a small grid with Nn=2, Nq=2 (4 shock states), verify slow and fast
        solvers produce identical results for each shock_idx.
        """
        grids = {
            "b": np.linspace(-0.5, 0.5, 3, dtype=np.float64),
            "d": np.linspace(0.0, 0.2, 2, dtype=np.float64),
            "lam": np.linspace(-0.3, 0.3, 2, dtype=np.float64),
            "ze": np.linspace(-0.1, 0.1, 5, dtype=np.float64),
            "n": np.array([-0.1, 0.1], dtype=np.float64),
            "q": np.array([-0.05, 0.05], dtype=np.float64),
        }

        rng = np.random.default_rng(42)
        V = rng.standard_normal((3, 2, 2, 5, 2, 2)).astype(np.float64)

        # Random but valid P_joint
        P_joint = rng.uniform(0.0, 1.0, (4, 4))
        P_joint = P_joint / P_joint.sum(axis=1, keepdims=True)

        params = Params(beta=0.9, gamma=0.4, omega=2.0, kappa=1e-4)
        state_idx = (1, 1, 0, 2)

        ref, _ = solve_saddle_single_state(
            V, grids, P_joint, params, state_idx, shock_idx, validate_ev=False
        )

        fast, _ = solve_saddle_single_state_fast(
            V, grids, P_joint, params, state_idx, shock_idx
        )

        assert fast.value_total == pytest.approx(ref.value_total, abs=1e-10), (
            f"Value mismatch at shock_idx={shock_idx}"
        )
        assert fast.ibprime == ref.ibprime
        assert fast.idprime == ref.idprime
        assert fast.ilamprime == ref.ilamprime
        assert fast.isig2 == ref.isig2


class TestEVUsesCorrectPRow:
    """Test 4: EV uses correct row of P_joint (current shock)."""

    def test_ev_with_identity_transition_selects_current_shock(self):
        """
        With identity P_joint, EV should select exactly the future shock equal
        to current shock. Construct V with strong dependence on (in, iq) to verify.
        """
        grids = {
            "b": np.array([-0.5, 0.0, 0.5], dtype=np.float64),
            "d": np.array([0.0, 0.2], dtype=np.float64),
            "lam": np.array([-0.3, 0.3], dtype=np.float64),
            "ze": np.linspace(-0.1, 0.1, 4, dtype=np.float64),
            "n": np.array([0.0, 1.0], dtype=np.float64),
            "q": np.array([0.0, 10.0], dtype=np.float64),
        }

        # V depends ONLY on (in, iq): V[..., in_, iq] = 100*in_ + iq
        V = np.zeros((3, 2, 2, 4, 2, 2), dtype=np.float64)
        for in_ in range(2):
            for iq in range(2):
                V[:, :, :, :, in_, iq] = 100 * in_ + iq

        P_joint = _identity_joint(2, 2)  # 4x4 identity
        ze_grid = grids["ze"]

        # Test each shock_idx
        for shock_idx in range(4):
            i_n_cur = shock_idx // 2
            i_q_cur = shock_idx % 2
            expected_val = 100 * i_n_cur + i_q_cur

            # Compute EV using preinterp (hot path)
            P_row = P_joint[shock_idx, :].copy()
            ze_p = 0.0
            ilo, w_interp = ze_interp_weights(ze_grid, ze_p)

            # Pick arbitrary next-state indices (ibp, idp, ilp)
            ev = EV_zeprime_preinterp(V, P_row, 1, 1, 1, ilo, w_interp, 2, 2)

            assert ev == pytest.approx(expected_val, abs=1e-10), (
                f"At shock_idx={shock_idx} (in={i_n_cur}, iq={i_q_cur}), "
                f"expected EV={expected_val}, got {ev:.6f}. "
                f"EV should match current shock under identity transition."
            )


class TestRegressionGuardNoMoreGridsZero:
    """Test 5: Regression guard - no more grids['n'][0]/grids['q'][0] in hot path."""

    def test_solver_results_vary_with_nq_grid_values(self):
        """
        This is a meta-test: if the buggy grids["n"][0] code were reintroduced,
        results would be identical across shock_idx. This test complements Test 1-2.
        """
        grids = {
            "b": np.linspace(-1.0, 1.0, 3, dtype=np.float64),
            "d": np.linspace(0.0, 0.3, 2, dtype=np.float64),
            "lam": np.linspace(-0.5, 0.5, 2, dtype=np.float64),
            "ze": np.linspace(-0.2, 0.2, 4, dtype=np.float64),
            "n": np.array([0.0, 20.0], dtype=np.float64),  # Extreme values
            "q": np.array([0.0, 30.0], dtype=np.float64),
        }

        V = np.random.default_rng(123).standard_normal((3, 2, 2, 4, 2, 2))
        P_joint = _identity_joint(2, 2)
        params = Params(beta=0.9, gamma=0.3, omega=3.0, kappa=1e-3)

        state_idx = (1, 0, 1, 2)

        results = []
        for shock_idx in range(4):
            res, _ = solve_saddle_single_state_fast(
                V, grids, P_joint, params, state_idx, shock_idx
            )
            results.append((res.bprime, res.sig2, res.dprime, res.lamprime))

        # At least SOME shock pairs must give different policies
        unique_policies = len(set(results))
        assert unique_policies > 1, (
            f"All {len(results)} shock states gave identical policies:\n{results}\n"
            f"This suggests bug NOT fixed: grids['n'][0]/grids['q'][0] still used."
        )

    def test_precomputed_path_also_varies_with_nq(self):
        """Verify precomputed path also respects varying (n,q)."""
        grids = {
            "b": np.linspace(-0.5, 0.5, 3, dtype=np.float64),
            "d": np.linspace(0.0, 0.2, 2, dtype=np.float64),
            "lam": np.linspace(-0.3, 0.3, 2, dtype=np.float64),
            "ze": np.linspace(-0.1, 0.1, 4, dtype=np.float64),
            "n": np.array([0.0, 10.0], dtype=np.float64),
            "q": np.array([0.0, 15.0], dtype=np.float64),
        }

        V = np.random.default_rng(456).standard_normal((3, 2, 2, 4, 2, 2))
        P_joint = _identity_joint(2, 2)
        params = Params(beta=0.9, gamma=0.3, omega=2.5, kappa=1e-3)

        pc = build_precomputed(grids, P_joint, params)

        state_idx = (1, 1, 0, 2)

        results = []
        for shock_idx in range(4):
            res, _ = solve_saddle_single_state_fast(
                V, grids, P_joint, params, state_idx, shock_idx, _precomputed=pc
            )
            results.append((res.bprime, res.sig2, res.value_total))

        # Policies should vary across shocks
        unique_policies = len(set(results))
        assert unique_policies > 1, (
            f"Precomputed path: all shock states gave identical results.\n{results}\n"
            f"Bug in precomputed path: n0/q0 may still be cached incorrectly."
        )
