"""Shared test fixtures for the refactored solver test suite."""

import numpy as np
import pytest

from dpsaddlen.modeln.paramsn import ParamsN
from dpsaddlen.gridsn.stategridsn import build_state_grids
from dpsaddlen.gridsn.shocksn import build_shock_grids
from dpsaddlen.numericsn.precomputeinterpn import build_ze_precompute


@pytest.fixture
def small_params():
    """Standard small-grid parameters used across most tests."""
    return ParamsN(
        b_size=5, d_size=5, lam_size=5,
        ze_size=3, n_size=2, q_size=2, sig2_size=3,
    )


@pytest.fixture
def tiny_params():
    """Even smaller grid for fast tests."""
    return ParamsN(
        b_size=4, d_size=4, lam_size=4,
        ze_size=3, n_size=2, q_size=2, sig2_size=3,
    )


@pytest.fixture
def small_state_grids(small_params):
    """State grids built from small_params."""
    return build_state_grids(small_params)


@pytest.fixture
def small_shock_grids(small_params):
    """Shock grids built from small_params."""
    return build_shock_grids(small_params)


@pytest.fixture
def small_precomp(small_state_grids, small_shock_grids, small_params):
    """Precomputed interpolation weights for small grids."""
    return build_ze_precompute(small_state_grids, small_shock_grids, small_params)


@pytest.fixture
def small_V(small_state_grids, small_shock_grids):
    """Random 6D value function matching small grid dimensions."""
    rng = np.random.default_rng(42)
    return rng.normal(size=(
        small_state_grids.b.size,
        small_state_grids.d.size,
        small_state_grids.lam.size,
        small_state_grids.ze.size,
        small_shock_grids.n.size,
        small_shock_grids.q.size,
    )).astype(np.float64)
