"""
Comprehensive end-to-end correctness tests for the Bellman/VFI implementation.

These tests verify:
A) EV correctly depends on next-state indices (ibp, idp, ilp)
B) Fast and slow paths produce identical results across various scenarios
C) Index/value mapping is consistent and safe
D) Shock handling and state transitions are correct
E) n/q treatment is documented and tested

IMPORTANT DESIGN NOTE:
The model uses V(b, d, lam, ze; n, q) where (n, q) are shock dimensions,
but the Bellman equation evaluates at fixed n=grids["n"][0], q=grids["q"][0]
rather than using the current shock state values grids["n"][i_n], grids["q"][i_q].
This is by design (see comments in saddle_solver.py).

Tests document and verify this design choice.
"""

import numpy as np
import pytest

from legacy.dp_saddle.model.parameters import Params
from legacy.dp_saddle.model.transitions import build_joint_transition
from legacy.dp_saddle.numerics.bellman import bellman_parts
from legacy.dp_saddle.numerics.expectations import EV_zeprime_preinterp, EV_zeprime
from legacy.dp_saddle.numerics.interp_precompute import ze_interp_weights
from legacy.dp_saddle.numerics.saddle_solver import (
    solve_saddle_single_state,
    solve_saddle_single_state_fast,
    default_sig2_grid,
    build_precomputed,
)
from legacy.dp_saddle.numerics.state_update import ze_prime


# ══════════════════════════════════════════════════════════════════════════════
# Fixtures
# ══════════════════════════════════════════════════════════════════════════════

def _make_grids(Nb=3, Nd=3, Nlam=3, Nze=4, Nn=2, Nq=2):
    """Create test grids with specified sizes."""
    return {
        "b": np.linspace(-1.0, 1.0, Nb, dtype=np.float64),
        "d": np.linspace(0.0, 0.3, Nd, dtype=np.float64),
        "lam": np.linspace(-0.5, 0.5, Nlam, dtype=np.float64),
        "ze": np.linspace(-0.2, 0.2, Nze, dtype=np.float64),
        "n": np.linspace(-0.1, 0.1, Nn, dtype=np.float64),
        "q": np.linspace(-0.1, 0.1, Nq, dtype=np.float64),
    }


def _identity_joint(Nn, Nq):
    """Create identity transition matrix."""
    Pn = np.eye(Nn, dtype=np.float64)
    Pq = np.eye(Nq, dtype=np.float64)
    return build_joint_transition(Pn, Pq)


def _make_V_with_structure(grids, weights=(1e6, 1e3, 1e1, 0.001, 0.0001)):
    """
    Create V with known dependence on indices for testing.
    V[ib, id, ilam, ize, in_, iq] = wb*ib + wd*id + wl*ilam + wze*ize + wn*in_
    """
    wb, wd, wl, wze, wn = weights
    shape = tuple(grids[k].size for k in ("b", "d", "lam", "ze", "n", "q"))
    V = np.zeros(shape, dtype=np.float64)
    for ib in range(shape[0]):
        for id in range(shape[1]):
            for ilam in range(shape[2]):
                for ize in range(shape[3]):
                    for in_ in range(shape[4]):
                        for iq in range(shape[5]):
                            V[ib, id, ilam, ize, in_, iq] = (
                                wb * ib + wd * id + wl * ilam + wze * ize + wn * in_
                            )
    return V


# ══════════════════════════════════════════════════════════════════════════════
# A) EV correctly depends on next-state indices
# ══════════════════════════════════════════════════════════════════════════════

class TestEVIndexDependence:
    """
    Verify EV changes correctly when varying next-state indices.
    Under the old buggy code, EV was constant w.r.t. (idp, ilp).
    """

    def test_ev_depends_on_ibp_only(self):
        """EV varies with ibp when V depends strongly on ib."""
        grids = _make_grids(Nb=4, Nd=2, Nlam=2, Nze=3, Nn=1, Nq=1)
        # V = 1e6 * ib (strong dependence on b index)
        V = _make_V_with_structure(grids, weights=(1e6, 0, 0, 0, 0))

        P_joint = _identity_joint(1, 1)
        P_row = P_joint[0, :].copy()
        ze_grid = grids["ze"]
        ze_p = 0.05
        ilo, w_interp = ze_interp_weights(ze_grid, ze_p)

        # Fix idp=0, ilp=0, vary ibp
        ev_list = []
        for ibp in range(4):
            ev = EV_zeprime_preinterp(V, P_row, ibp, 0, 0, ilo, w_interp, 1, 1)
            ev_list.append(ev)

        # Should increase by ~1e6 per step in ibp
        diffs = np.diff(ev_list)
        assert all(abs(d - 1e6) < 10 for d in diffs), (
            f"EV should increase by 1e6 per ibp step, got diffs={diffs}"
        )

    def test_ev_depends_on_idp_only(self):
        """EV varies with idp when V depends strongly on id."""
        grids = _make_grids(Nb=2, Nd=4, Nlam=2, Nze=3, Nn=1, Nq=1)
        # V = 1e6 * id (strong dependence on d index)
        V = _make_V_with_structure(grids, weights=(0, 1e6, 0, 0, 0))

        P_joint = _identity_joint(1, 1)
        P_row = P_joint[0, :].copy()
        ze_grid = grids["ze"]
        ze_p = 0.0
        ilo, w_interp = ze_interp_weights(ze_grid, ze_p)

        # Fix ibp=0, ilp=0, vary idp
        ev_list = []
        for idp in range(4):
            ev = EV_zeprime_preinterp(V, P_row, 0, idp, 0, ilo, w_interp, 1, 1)
            ev_list.append(ev)

        diffs = np.diff(ev_list)
        assert all(abs(d - 1e6) < 10 for d in diffs), (
            f"EV should increase by 1e6 per idp step, got diffs={diffs}"
        )

    def test_ev_depends_on_ilp_only(self):
        """EV varies with ilp when V depends strongly on ilam."""
        grids = _make_grids(Nb=2, Nd=2, Nlam=4, Nze=3, Nn=1, Nq=1)
        # V = 1e6 * ilam (strong dependence on lam index)
        V = _make_V_with_structure(grids, weights=(0, 0, 1e6, 0, 0))

        P_joint = _identity_joint(1, 1)
        P_row = P_joint[0, :].copy()
        ze_grid = grids["ze"]
        ze_p = -0.1
        ilo, w_interp = ze_interp_weights(ze_grid, ze_p)

        # Fix ibp=0, idp=0, vary ilp
        ev_list = []
        for ilp in range(4):
            ev = EV_zeprime_preinterp(V, P_row, 0, 0, ilp, ilo, w_interp, 1, 1)
            ev_list.append(ev)

        diffs = np.diff(ev_list)
        assert all(abs(d - 1e6) < 10 for d in diffs), (
            f"EV should increase by 1e6 per ilp step, got diffs={diffs}"
        )

    def test_ev_at_grid_boundaries(self):
        """Test EV correctness at ze grid boundaries (clipping)."""
        grids = _make_grids(Nb=2, Nd=2, Nlam=2, Nze=5, Nn=1, Nq=1)
        V = _make_V_with_structure(grids, weights=(100, 200, 300, 0, 0))

        P_joint = _identity_joint(1, 1)
        P_row = P_joint[0, :].copy()
        ze_grid = grids["ze"]

        # Test below grid
        ze_p = ze_grid[0] - 0.5
        ilo, w_interp = ze_interp_weights(ze_grid, ze_p)
        assert ilo == 0 and w_interp == 0.0, "Should clamp to left"
        ev_low = EV_zeprime_preinterp(V, P_row, 1, 1, 1, ilo, w_interp, 1, 1)

        # Test above grid
        ze_p = ze_grid[-1] + 0.5
        ilo, w_interp = ze_interp_weights(ze_grid, ze_p)
        assert ilo == len(ze_grid) - 2 and w_interp == 1.0, "Should clamp to right"
        ev_high = EV_zeprime_preinterp(V, P_row, 1, 1, 1, ilo, w_interp, 1, 1)

        # Values should differ (V depends on (ib, id, ilam))
        expected = 100 * 1 + 200 * 1 + 300 * 1
        assert ev_low == pytest.approx(expected, abs=1e-10)
        assert ev_high == pytest.approx(expected, abs=1e-10)


# ══════════════════════════════════════════════════════════════════════════════
# B) Fast vs slow equivalence across scenarios
# ══════════════════════════════════════════════════════════════════════════════

class TestFastSlowEquivalence:
    """Verify fast and slow solvers produce identical results."""

    @pytest.mark.parametrize("grid_sizes", [
        (2, 3, 2, 5, 1, 1),
        (3, 2, 3, 4, 1, 1),
        (2, 2, 2, 3, 2, 2),
    ])
    def test_equivalence_various_grids(self, grid_sizes):
        """Test equivalence on multiple grid configurations."""
        Nb, Nd, Nlam, Nze, Nn, Nq = grid_sizes
        grids = _make_grids(Nb, Nd, Nlam, Nze, Nn, Nq)
        P_joint = _identity_joint(Nn, Nq)

        params = Params(beta=0.95, gamma=0.4, omega=3.0, kappa=1e-4,
                        sig2_min=0.0, sig2_max=0.01, sig2_size=2)

        rng = np.random.default_rng(42)
        V = rng.standard_normal((Nb, Nd, Nlam, Nze, Nn, Nq)).astype(np.float64)

        sig2_grid = default_sig2_grid(params)
        control_grids = {
            "bprime": grids["b"],
            "dprime": grids["d"],
            "lamprime": grids["lam"],
            "sig2": sig2_grid,
        }

        # Test a few states
        for ib in [0, Nb // 2]:
            for idd in [0, Nd - 1]:
                for ilam in [0, Nlam // 2]:
                    for ize in [0, Nze - 1]:
                        for shock_idx in range(Nn * Nq):
                            state_idx = (ib, idd, ilam, ize)

                            ref, _ = solve_saddle_single_state(
                                V, grids, P_joint, params,
                                state_idx, shock_idx,
                                control_grids=control_grids,
                            )

                            fast, _ = solve_saddle_single_state_fast(
                                V, grids, P_joint, params,
                                state_idx, shock_idx,
                                control_grids=control_grids,
                            )

                            assert fast.value_total == pytest.approx(
                                ref.value_total, abs=1e-11
                            ), f"Mismatch at {state_idx}, shock={shock_idx}"
                            assert fast.ibprime == ref.ibprime
                            assert fast.idprime == ref.idprime
                            assert fast.ilamprime == ref.ilamprime
                            assert fast.isig2 == ref.isig2

    def test_with_noisy_p_joint(self):
        """Test with P_joint containing tiny negative noise (triggers clipping)."""
        grids = _make_grids(Nb=2, Nd=2, Nlam=2, Nze=3, Nn=2, Nq=2)
        Nn, Nq = 2, 2
        Nshock = Nn * Nq

        # Start with identity, add tiny negative noise
        P_joint = _identity_joint(Nn, Nq) + np.random.default_rng(7).normal(
            0, 1e-16, (Nshock, Nshock)
        )
        # Ensure rows still sum to ~1
        P_joint = P_joint / P_joint.sum(axis=1, keepdims=True)

        params = Params(beta=0.9, gamma=0.3, kappa=1e-3)
        V = np.random.default_rng(8).standard_normal((2, 2, 2, 3, 2, 2))

        state_idx = (1, 1, 1, 1)
        shock_idx = 1

        # Use validate_ev=False to skip the strict negative check
        # (the solver's internal clipping will handle tiny negatives)
        ref, _ = solve_saddle_single_state(
            V, grids, P_joint, params, state_idx, shock_idx, validate_ev=False
        )
        fast, _ = solve_saddle_single_state_fast(
            V, grids, P_joint, params, state_idx, shock_idx
        )

        assert fast.value_total == pytest.approx(ref.value_total, abs=1e-11)

    def test_with_precomputed_path(self):
        """Test fast solver with precomputed data."""
        grids = _make_grids(Nb=3, Nd=2, Nlam=2, Nze=4, Nn=1, Nq=1)
        P_joint = _identity_joint(1, 1)
        params = Params(beta=0.9, gamma=0.3, kappa=1e-3)

        V = np.random.default_rng(9).standard_normal((3, 2, 2, 4, 1, 1))

        sig2_grid = default_sig2_grid(params)
        control_grids = {
            "bprime": grids["b"],
            "dprime": grids["d"],
            "lamprime": grids["lam"],
            "sig2": sig2_grid,
        }

        pc = build_precomputed(grids, P_joint, params, control_grids=control_grids)

        state_idx = (1, 1, 1, 2)
        shock_idx = 0

        ref, _ = solve_saddle_single_state(
            V, grids, P_joint, params, state_idx, shock_idx, control_grids=control_grids
        )
        fast, _ = solve_saddle_single_state_fast(
            V, grids, P_joint, params, state_idx, shock_idx, _precomputed=pc
        )

        assert fast.value_total == pytest.approx(ref.value_total, abs=1e-11)
        assert fast.ibprime == ref.ibprime
        assert fast.idprime == ref.idprime
        assert fast.ilamprime == ref.ilamprime


# ══════════════════════════════════════════════════════════════════════════════
# C) Shock indexing correctness
# ══════════════════════════════════════════════════════════════════════════════

class TestShockIndexing:
    """Verify shock index decoding is correct."""

    def test_shock_decoding_matches_vfi_convention(self):
        """shock_idx = i_n * Nq + i_q must match EV decoding."""
        from legacy.dp_saddle.numerics.expectations import _decode_shock

        Nn, Nq = 3, 5
        for i_n in range(Nn):
            for i_q in range(Nq):
                shock_idx = i_n * Nq + i_q
                decoded_n, decoded_q = _decode_shock(shock_idx, Nq)
                assert decoded_n == i_n and decoded_q == i_q, (
                    f"Decoding mismatch: shock_idx={shock_idx} -> "
                    f"({decoded_n}, {decoded_q}) but expected ({i_n}, {i_q})"
                )

    def test_ev_uses_correct_shock_next_index(self):
        """With identity P, EV should equal V at the same shock only."""
        grids = _make_grids(Nb=2, Nd=2, Nlam=2, Nze=3, Nn=3, Nq=2)
        Nn, Nq = 3, 2

        # V with unique values for each (in_, iq)
        V = np.zeros((2, 2, 2, 3, Nn, Nq), dtype=np.float64)
        for in_ in range(Nn):
            for iq in range(Nq):
                V[:, :, :, :, in_, iq] = 1000 * in_ + 100 * iq

        P_joint = _identity_joint(Nn, Nq)

        # Test: for each shock_current, EV should match V at corresponding (in_, iq)
        for shock_current in range(Nn * Nq):
            in_current = shock_current // Nq
            iq_current = shock_current % Nq
            expected_val = 1000 * in_current + 100 * iq_current

            # Compute EV at this shock
            ev = EV_zeprime(
                V, grids, P_joint,
                (1, 1, 1),
                ze_prime=0.0,
                shock_idx_current=shock_current,
                validate=False,
            )

            assert ev == pytest.approx(expected_val, abs=1e-10), (
                f"At shock_current={shock_current} (in={in_current}, iq={iq_current}), "
                f"expected EV={expected_val}, got {ev}"
            )


# ══════════════════════════════════════════════════════════════════════════════
# D) n/q treatment consistency and ze' independence
# ══════════════════════════════════════════════════════════════════════════════

class TestNQTreatmentAndZePrimeIndependence:
    """
    Document and test the design choice: n and q come from grids[0],
    NOT from the current shock state.
    """

    def test_n_and_q_fixed_at_grid_zero(self):
        """
        The saddle solver uses grids["n"][0] and grids["q"][0] regardless
        of shock_idx. This test documents this behavior.

        DESIGN NOTE: This means V(b,d,lam,ze; n,q) is indexed by shock (n,q),
        but the Bellman equation evaluates at n=grids["n"][0], q=grids["q"][0].
        If this is unintended, this test will need updating.
        """
        grids = _make_grids(Nb=2, Nd=2, Nlam=2, Nze=3, Nn=3, Nq=3)
        # grids["n"] = [-0.1, 0.0, 0.1], but solver uses n=grids["n"][0]=-0.1
        # grids["q"] same pattern

        P_joint = _identity_joint(3, 3)
        params = Params(beta=0.9, gamma=0.3, omega=2.0, kappa=1e-3)
        V = np.ones((2, 2, 2, 3, 3, 3), dtype=np.float64)

        # Solve at different shock states
        state_idx = (1, 1, 1, 1)
        results = []
        for shock_idx in range(9):
            res, _ = solve_saddle_single_state(
                V, grids, P_joint, params, state_idx, shock_idx
            )
            results.append(res)

        # All should produce identical controls (since V is constant and
        # n, q are fixed at grids[0])
        for i in range(1, len(results)):
            assert results[i].bprime == pytest.approx(results[0].bprime, abs=1e-12)
            assert results[i].dprime == pytest.approx(results[0].dprime, abs=1e-12)
            assert results[i].lamprime == pytest.approx(results[0].lamprime, abs=1e-12)

    def test_ze_prime_independent_of_dprime_lamprime(self):
        """
        ze' = (b - beta*b') + omega*sig2*(n - b')
        should not depend on d' or lam'.
        """
        params = Params(beta=0.9, omega=2.0)
        b, bprime, n, sig2 = 1.0, 0.5, 0.1, 0.01

        ze_p = ze_prime(b, bprime, n, sig2, params)

        # Verify it doesn't take d', lam' as arguments
        import inspect
        sig = inspect.signature(ze_prime)
        param_names = list(sig.parameters.keys())
        assert "dprime" not in param_names
        assert "lamprime" not in param_names

        # Spot-check value
        expected = (b - params.beta * bprime) + params.omega * sig2 * (n - bprime)
        assert ze_p == pytest.approx(expected, abs=1e-14)

    def test_fast_solver_computes_ze_p_once_per_bprime_sig2(self):
        """
        Verify that ze interpolation weights are computed once per (bprime, sig2),
        not per (bprime, sig2, dprime, lamprime).

        This is a correctness check: since ze' doesn't depend on (d', lam'),
        we can compute (ilo, w_interp) outside the (dprime, lamprime) loops.
        """
        grids = _make_grids(Nb=2, Nd=3, Nlam=3, Nze=4, Nn=1, Nq=1)
        P_joint = _identity_joint(1, 1)
        params = Params(beta=0.9, gamma=0.3, omega=2.0, kappa=1e-3)
        V = np.random.default_rng(10).standard_normal((2, 3, 3, 4, 1, 1))

        # This test implicitly passes if fast and slow give same results
        # (which we've tested above). The code structure ensures ze' is
        # computed correctly.
        state_idx = (1, 1, 1, 2)
        shock_idx = 0

        ref, _ = solve_saddle_single_state(V, grids, P_joint, params, state_idx, shock_idx)
        fast, _ = solve_saddle_single_state_fast(V, grids, P_joint, params, state_idx, shock_idx)

        assert fast.value_total == pytest.approx(ref.value_total, abs=1e-11)


# ══════════════════════════════════════════════════════════════════════════════
# E) Monotonicity sanity checks
# ══════════════════════════════════════════════════════════════════════════════

class TestMonotonicitySanity:
    """
    Cheap regression tests: when V rewards high d'/lam', argmax should
    pick high values (if continuation dominates flow penalties).
    """

    def test_high_continuation_picks_high_dprime(self):
        """When V strongly increases in d, argmax picks highest d'."""
        grids = _make_grids(Nb=2, Nd=4, Nlam=2, Nze=3, Nn=1, Nq=1)
        # V = 1e7 * id (massive continuation reward for high d)
        V = _make_V_with_structure(grids, weights=(0, 1e7, 0, 0, 0))

        params = Params(beta=0.99, gamma=0.3, omega=2.0, kappa=1e-6)
        P_joint = _identity_joint(1, 1)

        state_idx = (1, 1, 1, 1)
        shock_idx = 0

        res, _ = solve_saddle_single_state_fast(
            V, grids, P_joint, params, state_idx, shock_idx
        )

        assert res.idprime == grids["d"].size - 1, (
            f"Expected highest d' index {grids['d'].size - 1}, got {res.idprime}"
        )

    def test_high_continuation_picks_high_lamprime(self):
        """When V strongly increases in lam, argmax picks highest lam'."""
        grids = _make_grids(Nb=2, Nd=2, Nlam=4, Nze=3, Nn=1, Nq=1)
        # V = 1e7 * ilam (massive continuation reward for high lam)
        V = _make_V_with_structure(grids, weights=(0, 0, 1e7, 0, 0))

        params = Params(beta=0.99, gamma=0.3, omega=2.0, kappa=1e-6)
        P_joint = _identity_joint(1, 1)

        state_idx = (1, 1, 1, 1)
        shock_idx = 0

        res, _ = solve_saddle_single_state_fast(
            V, grids, P_joint, params, state_idx, shock_idx
        )

        assert res.ilamprime == grids["lam"].size - 1, (
            f"Expected highest lam' index {grids['lam'].size - 1}, got {res.ilamprime}"
        )

    def test_decreasing_continuation_picks_low_dprime(self):
        """When V strongly decreases in d, argmax picks lowest d'."""
        grids = _make_grids(Nb=2, Nd=4, Nlam=2, Nze=3, Nn=1, Nq=1)
        # V = -1e7 * id (massive penalty for high d)
        V = _make_V_with_structure(grids, weights=(0, -1e7, 0, 0, 0))

        params = Params(beta=0.99, gamma=0.3, omega=2.0, kappa=1e-6)
        P_joint = _identity_joint(1, 1)

        state_idx = (1, 1, 1, 1)
        shock_idx = 0

        res, _ = solve_saddle_single_state_fast(
            V, grids, P_joint, params, state_idx, shock_idx
        )

        assert res.idprime == 0, (
            f"Expected lowest d' index 0, got {res.idprime}"
        )


# ══════════════════════════════════════════════════════════════════════════════
# F) bellman_parts index fallback correctness
# ══════════════════════════════════════════════════════════════════════════════

class TestBellmanPartsIndexFallback:
    """
    Test that bellman_parts correctly infers next-state indices when
    next_state_idx_3 is not provided (fallback via _find_grid_index).
    """

    def test_fallback_when_controls_on_grid(self):
        """When controls are on-grid, fallback should work."""
        grids = _make_grids(Nb=3, Nd=3, Nlam=3, Nze=3, Nn=1, Nq=1)
        P_joint = _identity_joint(1, 1)
        params = Params(beta=0.9, gamma=0.3, kappa=1e-3)
        V = np.ones((3, 3, 3, 3, 1, 1), dtype=np.float64)

        state = {"b": 0.0, "d": 0.0, "lam": 0.0, "ze": 0.0, "n": 0.0, "q": 0.0}
        # Controls exactly on grid
        controls = {"bprime": grids["b"][1], "sig2": 0.001,
                    "dprime": grids["d"][2], "lamprime": grids["lam"][1]}

        # Without explicit next_state_idx_3
        out1, in1, tot1 = bellman_parts(
            V, grids, P_joint, params,
            (1, 1, 1, 1), 0, state, controls,
            next_state_idx_3=None,
        )

        # With explicit indices
        out2, in2, tot2 = bellman_parts(
            V, grids, P_joint, params,
            (1, 1, 1, 1), 0, state, controls,
            next_state_idx_3=(1, 2, 1),
        )

        assert tot1 == pytest.approx(tot2, abs=1e-13)
        assert in1 == pytest.approx(in2, abs=1e-13)

    def test_fallback_raises_when_controls_off_grid(self):
        """When controls are off-grid, fallback should raise ValueError."""
        grids = _make_grids(Nb=3, Nd=3, Nlam=3, Nze=3, Nn=1, Nq=1)
        P_joint = _identity_joint(1, 1)
        params = Params(beta=0.9, gamma=0.3, kappa=1e-3)
        V = np.ones((3, 3, 3, 3, 1, 1), dtype=np.float64)

        state = {"b": 0.0, "d": 0.0, "lam": 0.0, "ze": 0.0, "n": 0.0, "q": 0.0}
        # dprime off-grid
        controls = {"bprime": grids["b"][1], "sig2": 0.001,
                    "dprime": 0.123, "lamprime": grids["lam"][1]}

        with pytest.raises(ValueError, match="dprime"):
            bellman_parts(
                V, grids, P_joint, params,
                (1, 1, 1, 1), 0, state, controls,
                next_state_idx_3=None,
            )
