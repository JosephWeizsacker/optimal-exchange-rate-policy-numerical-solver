"""Validation tests for Numba VFI before production runs."""

from __future__ import annotations
from dataclasses import replace

import numpy as np
import pytest

from dpsaddlen.gridsn.stategridsn import build_state_grids
from dpsaddlen.gridsn.shocksn import build_shock_grids
from dpsaddlen.modeln.paramsn import ParamsN
from dpsaddlen.numericsn.precomputeinterpn import build_ze_precompute
from dpsaddlen.solversn.vfin import vfi_n
from dpsaddlen.solversn.saddlenumban import solve_saddle_single_state_numba
from dpsaddlen.solversn.saddlenumpyn import solve_saddle_single_state_numpy

pytest.importorskip("numba")


def test_medium_grid_one_iteration_equivalence():
    """Run one Bellman update on medium grid and assert <1e-12 value diff and zero policy mismatches."""
    params = ParamsN(
        b_size=7,
        d_size=7,
        lam_size=7,
        ze_size=4,
        n_size=3,
        q_size=3,
        sig2_size=4,
    )
    state_grids = build_state_grids(params)
    shock_grids = build_shock_grids(params)
    precomp = build_ze_precompute(state_grids, shock_grids, params)

    rng = np.random.default_rng(100)
    V0 = rng.normal(
        size=(
            state_grids.b.size,
            state_grids.d.size,
            state_grids.lam.size,
            state_grids.ze.size,
            shock_grids.n.size,
            shock_grids.q.size,
        )
    ).astype(np.float64)

    V_np, pol_np = vfi_n(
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

    V_nb, pol_nb = vfi_n(
        V0,
        state_grids,
        shock_grids,
        params,
        max_iter=1,
        tol=0.0,
        verbose=False,
        solver="numba",
        precomp=precomp,
    )

    max_diff = float(np.max(np.abs(V_np - V_nb)))
    mismatches = sum(1 for k in pol_np if pol_np[k] != pol_nb.get(k))

    print(f"\nMedium grid validation: max |V_numpy - V_numba| = {max_diff:.3e}")
    print(f"Policy mismatches: {mismatches}")

    assert max_diff < 1e-12, f"Value difference {max_diff:.3e} exceeds 1e-12"
    assert mismatches == 0, f"Found {mismatches} policy mismatches"


def test_numba_determinism():
    """Call solve_saddle_single_state_numba twice for the same state and assert identical outputs."""
    params = ParamsN(
        b_size=5,
        d_size=5,
        lam_size=5,
        ze_size=3,
        n_size=2,
        q_size=2,
        sig2_size=3,
    )
    state_grids = build_state_grids(params)
    shock_grids = build_shock_grids(params)
    precomp = build_ze_precompute(state_grids, shock_grids, params)

    rng = np.random.default_rng(200)
    V = rng.normal(
        size=(
            state_grids.b.size,
            state_grids.d.size,
            state_grids.lam.size,
            state_grids.ze.size,
            shock_grids.n.size,
            shock_grids.q.size,
        )
    ).astype(np.float64)

    state_idx = (2, 2, 2, 1, 0, 1)

    res1 = solve_saddle_single_state_numba(
        V, state_grids, shock_grids, params, state_idx, precomp
    )
    res2 = solve_saddle_single_state_numba(
        V, state_grids, shock_grids, params, state_idx, precomp
    )

    assert res1.value_total == res2.value_total
    assert res1.outside == res2.outside
    assert res1.inside == res2.inside
    assert res1.ibprime == res2.ibprime
    assert res1.isig2 == res2.isig2
    assert res1.idprime == res2.idprime
    assert res1.ilamprime == res2.ilamprime

    print("\nNumba determinism: passed (identical outputs on repeated calls)")


def test_degenerate_transition_single_future_state():
    """Test degenerate transitions: one row of Pjoint has all mass on one future state."""
    params = ParamsN(
        b_size=4,
        d_size=4,
        lam_size=4,
        ze_size=3,
        n_size=2,
        q_size=2,
        sig2_size=3,
    )
    state_grids = build_state_grids(params)
    shock_grids = build_shock_grids(params)

    # Modify Pjoint: set first row to concentrate all mass on state 2
    shock_grids_mod = build_shock_grids(params)
    P_mod = shock_grids_mod.Pjoint.copy()
    P_mod[0, :] = 0.0
    P_mod[0, 2] = 1.0
    shock_grids_mod = replace(shock_grids_mod, Pjoint=P_mod)

    precomp = build_ze_precompute(state_grids, shock_grids_mod, params)

    rng = np.random.default_rng(300)
    V = rng.normal(
        size=(
            state_grids.b.size,
            state_grids.d.size,
            state_grids.lam.size,
            state_grids.ze.size,
            shock_grids_mod.n.size,
            shock_grids_mod.q.size,
        )
    ).astype(np.float64)

    # Choose state_idx corresponding to shock index 0 (degenerate row)
    state_idx = (1, 1, 1, 1, 0, 0)

    res_np = solve_saddle_single_state_numpy(
        V, state_grids, shock_grids_mod, params, state_idx, precomp
    )
    res_nb = solve_saddle_single_state_numba(
        V, state_grids, shock_grids_mod, params, state_idx, precomp
    )

    val_diff = abs(res_np.value_total - res_nb.value_total)
    print(f"\nDegenerate transition: |V_numpy - V_numba| = {val_diff:.3e}")

    assert val_diff < 1e-12, f"Degenerate transition value diff {val_diff:.3e} exceeds 1e-12"
    assert res_np.ibprime == res_nb.ibprime
    assert res_np.isig2 == res_nb.isig2
    assert res_np.idprime == res_nb.idprime
    assert res_np.ilamprime == res_nb.ilamprime


def test_ze_interpolation_boundary_handling():
    """Test ze-interpolation boundaries: force ze_p below and above grid bounds."""
    params = ParamsN(
        b_size=4,
        d_size=4,
        lam_size=4,
        ze_size=3,
        n_size=2,
        q_size=2,
        sig2_size=3,
        # Force extreme omega to push ze_p out of bounds
        omega=1000.0,
    )
    state_grids = build_state_grids(params)
    shock_grids = build_shock_grids(params)
    precomp = build_ze_precompute(state_grids, shock_grids, params)

    rng = np.random.default_rng(400)
    V = rng.normal(
        size=(
            state_grids.b.size,
            state_grids.d.size,
            state_grids.lam.size,
            state_grids.ze.size,
            shock_grids.n.size,
            shock_grids.q.size,
        )
    ).astype(np.float64)

    # Pick extreme state to force out-of-bounds ze_p
    state_idx = (0, 0, 0, 0, 0, 0)

    res_np = solve_saddle_single_state_numpy(
        V, state_grids, shock_grids, params, state_idx, precomp
    )
    res_nb = solve_saddle_single_state_numba(
        V, state_grids, shock_grids, params, state_idx, precomp
    )

    val_diff = abs(res_np.value_total - res_nb.value_total)
    print(f"\nZe boundary handling: |V_numpy - V_numba| = {val_diff:.3e}")

    assert np.isfinite(res_np.value_total), "NumPy returned non-finite value"
    assert np.isfinite(res_nb.value_total), "Numba returned non-finite value"
    assert val_diff < 1e-12, f"Ze boundary value diff {val_diff:.3e} exceeds 1e-12"
    assert res_np.ibprime == res_nb.ibprime
    assert res_np.isig2 == res_nb.isig2
    assert res_np.idprime == res_nb.idprime
    assert res_np.ilamprime == res_nb.ilamprime


def test_all_validation_suite():
    """Run all validation tests and report summary."""
    print("\n" + "=" * 60)
    print("VFI NUMBA VALIDATION SUITE")
    print("=" * 60)

    test_medium_grid_one_iteration_equivalence()
    test_numba_determinism()
    test_degenerate_transition_single_future_state()
    test_ze_interpolation_boundary_handling()

    print("\n" + "=" * 60)
    print("ALL VALIDATION TESTS PASSED")
    print("=" * 60 + "\n")
