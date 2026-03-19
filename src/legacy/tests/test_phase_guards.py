"""
Guard tests that verify Phase 1 and Phase 2 refactors remain in effect.

Phase 1: bellman_total_scalar must never call np.asarray or ndarray.reshape.
Phase 2: EV_zeprime(validate=False) must never call _row_checks/_validate_*.
"""

import numpy as np
import pytest

import legacy.dp_saddle.numerics.expectations as expectations_mod
from legacy.dp_saddle.numerics.bellman import bellman_total_scalar
from legacy.dp_saddle.numerics.expectations import EV_zeprime, EV_zeprime_fast
from legacy.dp_saddle.model.parameters import Params
from legacy.dp_saddle.model.transitions import build_joint_transition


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


# ── Phase 1 guards ───────────────────────────────────────────────────────

class TestPhase1NoCoercions:
    def test_bellman_total_scalar_never_calls_np_asarray(self, monkeypatch):
        """bellman_total_scalar must not touch np.asarray."""
        _original = np.asarray
        calls = []

        def _spy(*a, **kw):
            calls.append(1)
            return _original(*a, **kw)

        monkeypatch.setattr(np, "asarray", _spy)

        bellman_total_scalar(
            0.5, 0.1, 0.0, 0.05, 0.0,
            0.0, 0.001, 0.1, 0.0,
            0.05, 1.0,
            0.99, 0.3, 1e-3,
        )

        assert len(calls) == 0, (
            f"np.asarray was called {len(calls)} times inside bellman_total_scalar"
        )

    def test_bellman_total_scalar_never_calls_reshape(self):
        """bellman_total_scalar source must not contain reshape calls.

        ndarray.reshape is a C-level slot and cannot be monkeypatched, so we
        verify statically by inspecting the bytecode constants of the function.
        """
        import dis
        import io

        buf = io.StringIO()
        dis.dis(bellman_total_scalar, file=buf)
        bytecode = buf.getvalue()

        assert "reshape" not in bytecode, (
            "bellman_total_scalar bytecode references 'reshape'"
        )


# ── Phase 2 guards ───────────────────────────────────────────────────────

class TestPhase2ValidationGating:
    def test_EV_zeprime_validate_false_skips_row_checks(self, monkeypatch):
        """_row_checks must NOT be called when validate=False."""
        grids = _tiny_grids()
        Nn, Nq = grids["n"].size, grids["q"].size
        P_joint = _identity_joint(Nn, Nq)
        rng = np.random.default_rng(0)
        V = _random_V(grids, rng)

        def _bomb(*a, **kw):
            raise AssertionError("_row_checks was called on the hot path!")

        monkeypatch.setattr(expectations_mod, "_row_checks", _bomb)

        # Must NOT raise — _row_checks should be skipped
        EV_zeprime(
            V, grids, P_joint,
            (0, 0, 0),
            ze_prime=0.0,
            shock_idx_current=0,
            validate=False,
        )

    def test_EV_zeprime_validate_false_skips_validate_grids(self, monkeypatch):
        """_validate_grids must NOT be called when validate=False."""
        grids = _tiny_grids()
        Nn, Nq = grids["n"].size, grids["q"].size
        P_joint = _identity_joint(Nn, Nq)
        rng = np.random.default_rng(0)
        V = _random_V(grids, rng)

        def _bomb(*a, **kw):
            raise AssertionError("_validate_grids was called on the hot path!")

        monkeypatch.setattr(expectations_mod, "_validate_grids", _bomb)

        EV_zeprime(
            V, grids, P_joint,
            (0, 0, 0),
            ze_prime=0.0,
            shock_idx_current=0,
            validate=False,
        )

    def test_EV_zeprime_validate_false_skips_validate_p_joint(self, monkeypatch):
        """_validate_p_joint must NOT be called when validate=False."""
        grids = _tiny_grids()
        Nn, Nq = grids["n"].size, grids["q"].size
        P_joint = _identity_joint(Nn, Nq)
        rng = np.random.default_rng(0)
        V = _random_V(grids, rng)

        def _bomb(*a, **kw):
            raise AssertionError("_validate_p_joint was called on the hot path!")

        monkeypatch.setattr(expectations_mod, "_validate_p_joint", _bomb)

        EV_zeprime(
            V, grids, P_joint,
            (0, 0, 0),
            ze_prime=0.0,
            shock_idx_current=0,
            validate=False,
        )

    def test_EV_zeprime_validate_true_does_call_row_checks(self, monkeypatch):
        """Smoke-test that validate=True still exercises _row_checks."""
        grids = _tiny_grids()
        Nn, Nq = grids["n"].size, grids["q"].size
        P_joint = _identity_joint(Nn, Nq)
        rng = np.random.default_rng(0)
        V = _random_V(grids, rng)

        calls = []
        _original = expectations_mod._row_checks

        def _spy(*a, **kw):
            calls.append(1)
            return _original(*a, **kw)

        monkeypatch.setattr(expectations_mod, "_row_checks", _spy)

        EV_zeprime(
            V, grids, P_joint,
            (0, 0, 0),
            ze_prime=0.0,
            shock_idx_current=0,
            validate=True,
            check_stochastic=True,
        )

        assert len(calls) > 0, "_row_checks should be called when validate=True"
