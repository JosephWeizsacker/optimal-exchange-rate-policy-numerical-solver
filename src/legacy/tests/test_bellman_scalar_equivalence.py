"""
Equivalence tests: verify that the hot-path scalar functions produce
identical results to the original reference implementations.
"""

import numpy as np
import pytest

from legacy.dp_saddle.model.parameters import Params
from legacy.dp_saddle.model.transitions import build_joint_transition
from legacy.dp_saddle.numerics.bellman import (
    bellman_parts,
    bellman_total_scalar,
)
from legacy.dp_saddle.numerics.expectations import EV_zeprime, EV_zeprime_fast
from legacy.dp_saddle.numerics.interpolation import interp_1d, interp_1d_scalar
from legacy.dp_saddle.numerics.state_update import ze_prime
from legacy.dp_saddle.numerics.saddle_solver import (
    solve_saddle_single_state,
    solve_saddle_single_state_fast,
    default_sig2_grid,
)


# ── Fixtures ──────────────────────────────────────────────────────────────

def _tiny_grids():
    return {
        "b": np.array([-1.0, 0.0, 1.0], dtype=np.float64),
        "d": np.array([0.0, 0.5], dtype=np.float64),
        "lam": np.array([-0.5, 0.0, 0.5], dtype=np.float64),
        "ze": np.array([-0.2, 0.0, 0.2], dtype=np.float64),
        "n": np.array([-0.1, 0.0, 0.1], dtype=np.float64),
        "q": np.array([-0.1, 0.0, 0.1], dtype=np.float64),
    }


def _identity_joint(Nn, Nq):
    Pn = np.eye(Nn, dtype=np.float64)
    Pq = np.eye(Nq, dtype=np.float64)
    return build_joint_transition(Pn, Pq)


def _random_V(grids, rng):
    Nb = grids["b"].size
    Nd = grids["d"].size
    Nlam = grids["lam"].size
    Nze = grids["ze"].size
    Nn = grids["n"].size
    Nq = grids["q"].size
    return rng.standard_normal((Nb, Nd, Nlam, Nze, Nn, Nq)).astype(np.float64)


# ── interp_1d_scalar vs interp_1d ────────────────────────────────────────

class TestInterp1dScalar:
    @pytest.mark.parametrize("x", [-0.5, -0.2, -0.1, 0.0, 0.05, 0.2, 0.3])
    def test_matches_reference_on_various_x(self, x):
        xgrid = np.array([-0.2, 0.0, 0.2], dtype=np.float64)
        yvals = np.array([1.0, 0.5, 2.0], dtype=np.float64)
        ref = interp_1d(xgrid, yvals, x)
        fast = interp_1d_scalar(xgrid, yvals, x)
        assert fast == pytest.approx(ref, abs=1e-15)

    def test_matches_on_random_data(self):
        rng = np.random.default_rng(42)
        xgrid = np.sort(rng.uniform(-1, 1, size=10)).astype(np.float64)
        yvals = rng.standard_normal(10).astype(np.float64)
        for x in rng.uniform(-1.5, 1.5, size=50):
            ref = interp_1d(xgrid, yvals, float(x))
            fast = interp_1d_scalar(xgrid, yvals, float(x))
            assert fast == pytest.approx(ref, abs=1e-14)


# ── EV_zeprime_fast vs EV_zeprime ────────────────────────────────────────

class TestEVZeprimeFast:
    def test_matches_reference_on_identity_shocks(self):
        params = Params(beta=0.9, gamma=0.3, omega=2.0, kappa=0.5)
        grids = _tiny_grids()
        Nn, Nq = grids["n"].size, grids["q"].size
        P_joint = _identity_joint(Nn, Nq)
        rng = np.random.default_rng(123)
        V = _random_V(grids, rng)

        ze_grid = grids["ze"]
        for ib in range(grids["b"].size):
            for idd in range(grids["d"].size):
                for ilam in range(grids["lam"].size):
                    for shock_idx in range(Nn * Nq):
                        ze_p = float(rng.uniform(-0.3, 0.3))

                        ref = EV_zeprime(
                            V, grids, P_joint,
                            (ib, idd, ilam),
                            ze_prime=ze_p,
                            shock_idx_current=shock_idx,
                            check_stochastic=True,
                            validate=True,
                        )

                        # Prepare P_row same way as fast solver does
                        P_row = np.asarray(P_joint[shock_idx, :], dtype=np.float64).copy()
                        if np.any(P_row < 0.0):
                            np.clip(P_row, 0.0, None, out=P_row)
                            s = P_row.sum()
                            if s > 0.0:
                                P_row /= s

                        fast = EV_zeprime_fast(
                            V, ze_grid, P_row, ib, idd, ilam, ze_p, Nn, Nq,
                        )

                        assert fast == pytest.approx(ref, abs=1e-14), (
                            f"Mismatch at ib={ib}, idd={idd}, ilam={ilam}, "
                            f"shock={shock_idx}, ze_p={ze_p}"
                        )


# ── bellman_total_scalar vs bellman_parts ─────────────────────────────────

class TestBellmanTotalScalar:
    @pytest.mark.parametrize("seed", [0, 1, 2])
    def test_matches_reference_for_random_inputs(self, seed):
        rng = np.random.default_rng(seed)
        params = Params(beta=0.9, gamma=0.3, omega=2.0, kappa=0.5)

        b = float(rng.uniform(-1, 1))
        d = float(rng.uniform(0.01, 0.5))  # d > -1
        lam = float(rng.uniform(-0.5, 0.5))
        ze = float(rng.uniform(-0.2, 0.2))
        q = float(rng.uniform(-0.1, 0.1))

        bprime = float(rng.uniform(-1, 1))
        sig2 = float(rng.uniform(0, 0.005))  # sig2 >= 0
        dprime = float(rng.uniform(0, 0.3))
        lamprime = float(rng.uniform(-0.5, 0.5))

        ze_p = ze_prime(b, bprime, 0.0, sig2, params)
        EV_next = float(rng.uniform(-5, 5))

        # Reference via dict-based API
        from legacy.dp_saddle.numerics.bellman import bellman_outside, bellman_inside_from_EV
        state = {"b": b, "d": d, "lam": lam, "ze": ze, "n": 0.0, "q": q}
        controls = {"bprime": bprime, "sig2": sig2, "dprime": dprime, "lamprime": lamprime}
        ref_outside = bellman_outside(state, params)
        ref_inside = bellman_inside_from_EV(
            state, controls, params, ze_prime_val=ze_p, EV_next=EV_next,
        )
        ref_total = ref_outside + ref_inside

        # Fast path
        fast_out, fast_in, fast_tot = bellman_total_scalar(
            b, d, lam, ze, q,
            bprime, sig2, dprime, lamprime,
            ze_p, EV_next,
            params.beta, params.gamma, params.kappa,
        )

        assert fast_out == pytest.approx(ref_outside, abs=1e-14)
        assert fast_in == pytest.approx(ref_inside, abs=1e-14)
        assert fast_tot == pytest.approx(ref_total, abs=1e-14)

    def test_output_types_are_float(self):
        out, ins, tot = bellman_total_scalar(
            0.5, 0.1, 0.0, 0.0, 0.0,
            0.0, 0.001, 0.1, 0.0,
            0.05, 1.0,
            0.99, 0.3, 1e-3,
        )
        assert isinstance(out, float)
        assert isinstance(ins, float)
        assert isinstance(tot, float)


# ── solve_saddle_single_state_fast vs solve_saddle_single_state ──────────

class TestSaddleFast:
    def test_matches_reference_on_all_states(self):
        """
        Run both solvers on every state of a tiny grid with a random V
        and assert they produce the same SaddleResult.
        """
        params = Params(beta=0.9, gamma=0.3, omega=2.0, kappa=0.5)
        grids = _tiny_grids()
        Nn, Nq = grids["n"].size, grids["q"].size
        P_joint = _identity_joint(Nn, Nq)
        rng = np.random.default_rng(7)
        V = _random_V(grids, rng)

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
                                f"value_total mismatch at state_idx={state_idx}, "
                                f"shock={shock_idx}: ref={ref.value_total}, "
                                f"fast={fast.value_total}"
                            )
                            assert fast.bprime == pytest.approx(ref.bprime, abs=1e-14)
                            assert fast.sig2 == pytest.approx(ref.sig2, abs=1e-14)
                            assert fast.dprime == pytest.approx(ref.dprime, abs=1e-14)
                            assert fast.lamprime == pytest.approx(ref.lamprime, abs=1e-14)
                            assert fast.ibprime == ref.ibprime
                            assert fast.isig2 == ref.isig2
                            assert fast.idprime == ref.idprime
                            assert fast.ilamprime == ref.ilamprime
