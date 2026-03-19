"""
Tests verifying that the Bellman operator correctly evaluates the
continuation value at next-state indices (b', d', lambda') rather than
current-state indices (b, d, lambda).

These tests were added alongside the fix for the EV index bug where both
the reference and fast saddle solvers used current-state indices
(i_b, i_d, i_lam) for the expected continuation value lookup instead of
the next-state indices (ibp, idp, ilp) corresponding to the chosen
controls (b', d', lambda').

Each test is designed to FAIL under the old buggy code and PASS after the
fix, unless otherwise noted.
"""

import numpy as np
import pytest

from legacy.dp_saddle.model.parameters import Params
from legacy.dp_saddle.model.transitions import build_joint_transition
from legacy.dp_saddle.numerics.expectations import EV_zeprime_preinterp
from legacy.dp_saddle.numerics.interp_precompute import ze_interp_weights
from legacy.dp_saddle.numerics.saddle_solver import (
    solve_saddle_single_state,
    solve_saddle_single_state_fast,
    default_sig2_grid,
    build_precomputed,
    _assert_control_grid_matches_state,
    _validate_sig2_nonneg,
)


# ── Shared helpers ────────────────────────────────────────────────────────

def _tiny_grids():
    """Small grids for fast tests."""
    return {
        "b": np.array([-1.0, 0.0, 1.0], dtype=np.float64),
        "d": np.array([0.0, 0.15, 0.3], dtype=np.float64),
        "lam": np.array([-0.5, 0.0, 0.5], dtype=np.float64),
        "ze": np.array([-0.2, -0.1, 0.0, 0.1], dtype=np.float64),
        "n": np.array([0.0], dtype=np.float64),
        "q": np.array([0.0], dtype=np.float64),
    }


def _identity_joint(Nn, Nq):
    Pn = np.eye(Nn, dtype=np.float64)
    Pq = np.eye(Nq, dtype=np.float64)
    return build_joint_transition(Pn, Pq)


# ── Test A: EV depends on d'/lam' ────────────────────────────────────────

class TestEVDependsOnNextState:
    """
    Construct a fake V that strongly depends on d and lam.
    For fixed (b', sig2), evaluate EV_next for different (idp, ilp).
    They must differ.  Under the old buggy code they would be identical
    (EV was constant w.r.t. d'/lam').
    """

    def test_ev_varies_with_idp_ilp(self):
        grids = _tiny_grids()
        Nb = grids["b"].size
        Nd = grids["d"].size
        Nlam = grids["lam"].size
        Nze = grids["ze"].size
        Nn = grids["n"].size
        Nq = grids["q"].size

        # V with strong dependence on d (dim 1) and lam (dim 2)
        V = np.zeros((Nb, Nd, Nlam, Nze, Nn, Nq), dtype=np.float64)
        for ib in range(Nb):
            for idd in range(Nd):
                for ilam in range(Nlam):
                    for ize in range(Nze):
                        for inn in range(Nn):
                            for iq in range(Nq):
                                V[ib, idd, ilam, ize, inn, iq] = (
                                    1000.0 * idd + 10.0 * ilam + 0.001 * ib
                                )

        P_joint = _identity_joint(Nn, Nq)
        P_row = P_joint[0, :].copy()
        ze_grid = grids["ze"]

        # Pick a ze_p that hits a mid-point for interpolation
        ze_p = 0.05  # between ze[2]=0.0 and ze[3]=0.1
        ilo, w_interp = ze_interp_weights(ze_grid, ze_p)

        ibp = 1  # fixed b' index

        # Evaluate EV for two different (idp, ilp) pairs
        ev_00 = EV_zeprime_preinterp(V, P_row, ibp, 0, 0, ilo, w_interp, Nn, Nq)
        ev_10 = EV_zeprime_preinterp(V, P_row, ibp, 1, 0, ilo, w_interp, Nn, Nq)
        ev_01 = EV_zeprime_preinterp(V, P_row, ibp, 0, 1, ilo, w_interp, Nn, Nq)
        ev_21 = EV_zeprime_preinterp(V, P_row, ibp, 2, 1, ilo, w_interp, Nn, Nq)

        # These must all be different
        assert ev_00 != pytest.approx(ev_10, abs=1e-6), (
            "EV should differ when idp changes (d-dependence in V)"
        )
        assert ev_00 != pytest.approx(ev_01, abs=1e-6), (
            "EV should differ when ilp changes (lam-dependence in V)"
        )

        # Check expected magnitudes: V = 1000*id + 10*ilam + ...
        # Changing id by 1 should change EV by ~1000
        assert ev_10 - ev_00 == pytest.approx(1000.0, abs=1.0)
        # Changing ilam by 1 should change EV by ~10
        assert ev_01 - ev_00 == pytest.approx(10.0, abs=1.0)
        # Combined
        assert ev_21 - ev_00 == pytest.approx(2000.0 + 10.0, abs=2.0)


# ── Test B: Fast solver matches reference solver ─────────────────────────

class TestFastMatchesReference:
    """
    Run both solvers on every state of a tiny grid with a structured
    (non-constant) V and verify identical results.

    Under the old code both solvers had the same bug, so this test gave
    a false positive.  After fixing bellman_parts to also use next-state
    indices, the two solvers truly agree on the correct Bellman operator.
    """

    def test_matches_on_all_states_random_v(self):
        params = Params(
            beta=0.9, gamma=0.3, omega=2.0, kappa=0.5,
            sig2_min=0.0, sig2_max=0.1, sig2_size=2,
        )
        grids = _tiny_grids()
        Nn, Nq = grids["n"].size, grids["q"].size
        P_joint = _identity_joint(Nn, Nq)

        rng = np.random.default_rng(42)
        V = rng.standard_normal(
            (grids["b"].size, grids["d"].size, grids["lam"].size,
             grids["ze"].size, Nn, Nq)
        ).astype(np.float64)

        sig2_grid = default_sig2_grid(params)
        control_grids = {
            "bprime": grids["b"],
            "dprime": grids["d"],
            "lamprime": grids["lam"],
            "sig2": sig2_grid,
        }

        for ib in range(grids["b"].size):
            for idd in range(grids["d"].size):
                for ilam in range(grids["lam"].size):
                    for ize in range(grids["ze"].size):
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
                                ref.value_total, abs=1e-12
                            ), (
                                f"value_total mismatch at {state_idx}, "
                                f"shock={shock_idx}: ref={ref.value_total}, "
                                f"fast={fast.value_total}"
                            )
                            assert fast.ibprime == ref.ibprime, (
                                f"ibprime mismatch at {state_idx}"
                            )
                            assert fast.isig2 == ref.isig2
                            assert fast.idprime == ref.idprime, (
                                f"idprime mismatch at {state_idx}"
                            )
                            assert fast.ilamprime == ref.ilamprime, (
                                f"ilamprime mismatch at {state_idx}"
                            )

    def test_matches_with_precomputed(self):
        """Same as above but using the precomputed path."""
        params = Params(
            beta=0.9, gamma=0.3, omega=2.0, kappa=0.5,
            sig2_min=0.0, sig2_max=0.1, sig2_size=2,
        )
        grids = _tiny_grids()
        Nn, Nq = grids["n"].size, grids["q"].size
        P_joint = _identity_joint(Nn, Nq)

        rng = np.random.default_rng(7)
        V = rng.standard_normal(
            (grids["b"].size, grids["d"].size, grids["lam"].size,
             grids["ze"].size, Nn, Nq)
        ).astype(np.float64)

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
            V, grids, P_joint, params,
            state_idx, shock_idx,
            control_grids=control_grids,
        )
        fast, _ = solve_saddle_single_state_fast(
            V, grids, P_joint, params,
            state_idx, shock_idx,
            _precomputed=pc,
        )

        assert fast.value_total == pytest.approx(ref.value_total, abs=1e-12)
        assert fast.ibprime == ref.ibprime
        assert fast.idprime == ref.idprime
        assert fast.ilamprime == ref.ilamprime


# ── Test C: Changing d' changes argmax when V rewards d' ─────────────────

class TestArgmaxRespondsToNextState:
    """
    Construct V so the value is strongly increasing in d (the state
    dimension corresponding to d').  With beta large enough and kappa
    small enough, the inner maximiser over d' should select the
    largest d'.

    Under the old buggy code EV was constant w.r.t. d', so the argmax
    would be driven only by the flow terms (which penalise d' due to
    kappa).  After the fix, the large reward in V dominates and the
    maximiser selects the highest d'.
    """

    def test_inner_max_picks_highest_dprime(self):
        grids = _tiny_grids()
        Nb = grids["b"].size
        Nd = grids["d"].size
        Nlam = grids["lam"].size
        Nze = grids["ze"].size
        Nn = grids["n"].size
        Nq = grids["q"].size

        # V strongly increasing in d: V = 1e6 * d_grid[id]
        V = np.zeros((Nb, Nd, Nlam, Nze, Nn, Nq), dtype=np.float64)
        for idd in range(Nd):
            V[:, idd, :, :, :, :] = 1e6 * grids["d"][idd]

        # kappa very small so penalty doesn't overwhelm EV reward;
        # beta close to 1 so continuation value dominates flow payoff.
        params = Params(
            beta=0.99, gamma=0.3, omega=2.0, kappa=1e-6,
            sig2_min=0.0, sig2_max=0.001, sig2_size=2,
        )
        P_joint = _identity_joint(Nn, Nq)

        sig2_grid = default_sig2_grid(params)
        control_grids = {
            "bprime": grids["b"],
            "dprime": grids["d"],
            "lamprime": grids["lam"],
            "sig2": sig2_grid,
        }

        # Test several states — the maximiser should always pick
        # idprime = Nd - 1 (largest d')
        for ib in range(Nb):
            for idd in range(Nd):
                state_idx = (ib, idd, 1, 1)  # fix lam and ze indices
                res, _ = solve_saddle_single_state_fast(
                    V, grids, P_joint, params,
                    state_idx, 0,
                    control_grids=control_grids,
                )
                assert res.idprime == Nd - 1, (
                    f"Inner maximiser should pick highest d' (idprime={Nd - 1}) "
                    f"but got idprime={res.idprime} at state_idx={state_idx}. "
                    f"This suggests EV is not sensitive to d'."
                )

    def test_inner_max_picks_highest_lamprime(self):
        """Same logic but for lambda'."""
        grids = _tiny_grids()
        Nb = grids["b"].size
        Nd = grids["d"].size
        Nlam = grids["lam"].size
        Nze = grids["ze"].size
        Nn = grids["n"].size
        Nq = grids["q"].size

        # V strongly increasing in lam: V = 1e6 * lam_grid[ilam]
        V = np.zeros((Nb, Nd, Nlam, Nze, Nn, Nq), dtype=np.float64)
        for ilam in range(Nlam):
            V[:, :, ilam, :, :, :] = 1e6 * grids["lam"][ilam]

        params = Params(
            beta=0.99, gamma=0.3, omega=2.0, kappa=1e-6,
            sig2_min=0.0, sig2_max=0.001, sig2_size=2,
        )
        P_joint = _identity_joint(Nn, Nq)

        sig2_grid = default_sig2_grid(params)
        control_grids = {
            "bprime": grids["b"],
            "dprime": grids["d"],
            "lamprime": grids["lam"],
            "sig2": sig2_grid,
        }

        state_idx = (1, 1, 1, 1)
        res, _ = solve_saddle_single_state_fast(
            V, grids, P_joint, params,
            state_idx, 0,
            control_grids=control_grids,
        )
        assert res.ilamprime == Nlam - 1, (
            f"Inner maximiser should pick highest lam' (ilamprime={Nlam - 1}) "
            f"but got ilamprime={res.ilamprime}. "
            f"This suggests EV is not sensitive to lam'."
        )


# ── Test D: Control grid != state grid raises ValueError ─────────────────

class TestControlGridMismatchRaises:
    """
    If control grids are not identical to state grids, the solver must
    raise a clear error rather than silently producing wrong answers.
    """

    def _make_args(self):
        grids = _tiny_grids()
        params = Params(
            beta=0.9, gamma=0.3, omega=2.0, kappa=0.5,
            sig2_min=0.0, sig2_max=0.1, sig2_size=2,
        )
        Nn, Nq = grids["n"].size, grids["q"].size
        P_joint = _identity_joint(Nn, Nq)
        V = np.zeros(
            (grids["b"].size, grids["d"].size, grids["lam"].size,
             grids["ze"].size, Nn, Nq),
            dtype=np.float64,
        )
        return V, grids, P_joint, params

    def test_bprime_grid_mismatch_raises(self):
        V, grids, P_joint, params = self._make_args()
        bad_bprime = np.array([-0.5, 0.0, 0.5], dtype=np.float64)
        control_grids = {
            "bprime": bad_bprime,
            "dprime": grids["d"],
            "lamprime": grids["lam"],
            "sig2": default_sig2_grid(params),
        }
        with pytest.raises(ValueError, match="bprime"):
            solve_saddle_single_state(
                V, grids, P_joint, params,
                (1, 1, 1, 1), 0,
                control_grids=control_grids,
            )

    def test_dprime_grid_mismatch_raises_fast(self):
        V, grids, P_joint, params = self._make_args()
        bad_dprime = np.array([0.0, 0.1], dtype=np.float64)
        control_grids = {
            "bprime": grids["b"],
            "dprime": bad_dprime,
            "lamprime": grids["lam"],
            "sig2": default_sig2_grid(params),
        }
        with pytest.raises(ValueError, match="dprime"):
            solve_saddle_single_state_fast(
                V, grids, P_joint, params,
                (1, 1, 1, 1), 0,
                control_grids=control_grids,
            )

    def test_lamprime_grid_mismatch_raises_build_precomputed(self):
        _, grids, P_joint, params = self._make_args()
        bad_lamprime = np.array([-0.25, 0.25], dtype=np.float64)
        control_grids = {
            "bprime": grids["b"],
            "dprime": grids["d"],
            "lamprime": bad_lamprime,
            "sig2": default_sig2_grid(params),
        }
        with pytest.raises(ValueError, match="lamprime"):
            build_precomputed(
                grids, P_joint, params,
                control_grids=control_grids,
            )


# ── Test E: sigma^2 non-negativity ───────────────────────────────────────

class TestSig2NonNegativity:
    """
    sigma^2 must be non-negative.  If the sig2 grid contains negative
    values the solver must raise a clear error.
    """

    def test_negative_sig2_grid_raises_slow(self):
        grids = _tiny_grids()
        params = Params(
            beta=0.9, gamma=0.3, omega=2.0, kappa=0.5,
            sig2_min=0.0, sig2_max=0.1, sig2_size=2,
        )
        Nn, Nq = grids["n"].size, grids["q"].size
        P_joint = _identity_joint(Nn, Nq)
        V = np.zeros(
            (grids["b"].size, grids["d"].size, grids["lam"].size,
             grids["ze"].size, Nn, Nq),
            dtype=np.float64,
        )
        bad_sig2 = np.array([-0.01, 0.01], dtype=np.float64)
        control_grids = {
            "bprime": grids["b"],
            "dprime": grids["d"],
            "lamprime": grids["lam"],
            "sig2": bad_sig2,
        }
        with pytest.raises(ValueError, match="sigma.*2.*negative|sig2.*negative"):
            solve_saddle_single_state(
                V, grids, P_joint, params,
                (1, 1, 1, 1), 0,
                control_grids=control_grids,
            )

    def test_negative_sig2_grid_raises_fast(self):
        grids = _tiny_grids()
        params = Params(
            beta=0.9, gamma=0.3, omega=2.0, kappa=0.5,
            sig2_min=0.0, sig2_max=0.1, sig2_size=2,
        )
        Nn, Nq = grids["n"].size, grids["q"].size
        P_joint = _identity_joint(Nn, Nq)
        V = np.zeros(
            (grids["b"].size, grids["d"].size, grids["lam"].size,
             grids["ze"].size, Nn, Nq),
            dtype=np.float64,
        )
        bad_sig2 = np.array([-0.05, 0.0], dtype=np.float64)
        control_grids = {
            "bprime": grids["b"],
            "dprime": grids["d"],
            "lamprime": grids["lam"],
            "sig2": bad_sig2,
        }
        with pytest.raises(ValueError, match="sig2"):
            solve_saddle_single_state_fast(
                V, grids, P_joint, params,
                (1, 1, 1, 1), 0,
                control_grids=control_grids,
            )

    def test_nonneg_sig2_grid_passes(self):
        """Sanity check: a valid sig2 grid (all >= 0) should not raise."""
        grids = _tiny_grids()
        params = Params(
            beta=0.9, gamma=0.3, omega=2.0, kappa=0.5,
            sig2_min=0.0, sig2_max=0.1, sig2_size=2,
        )
        good_sig2 = np.array([0.0, 0.1], dtype=np.float64)
        _validate_sig2_nonneg(good_sig2)  # should not raise

    def test_negative_sig2_in_build_precomputed(self):
        grids = _tiny_grids()
        params = Params(
            beta=0.9, gamma=0.3, omega=2.0, kappa=0.5,
            sig2_min=0.0, sig2_max=0.1, sig2_size=2,
        )
        Nn, Nq = grids["n"].size, grids["q"].size
        P_joint = _identity_joint(Nn, Nq)
        bad_sig2 = np.array([-0.01, 0.01], dtype=np.float64)
        control_grids = {
            "bprime": grids["b"],
            "dprime": grids["d"],
            "lamprime": grids["lam"],
            "sig2": bad_sig2,
        }
        with pytest.raises(ValueError, match="sig2"):
            build_precomputed(
                grids, P_joint, params,
                control_grids=control_grids,
            )
