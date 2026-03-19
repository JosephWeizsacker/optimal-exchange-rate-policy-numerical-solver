"""Shared utilities for profiling and production scripts."""

from __future__ import annotations

import cProfile
import pstats
from pathlib import Path

import numpy as np

from dpsaddlen.gridsn.stategridsn import build_state_grids
from dpsaddlen.gridsn.shocksn import build_shock_grids
from dpsaddlen.modeln.paramsn import ParamsN
from dpsaddlen.numericsn.precomputeinterpn import build_ze_precompute


def ensure_dir(path: Path) -> None:
    """Create directory if it doesn't exist."""
    path.mkdir(parents=True, exist_ok=True)


def profile_run(fn, out_path: Path) -> float:
    """Run *fn()* under cProfile, dump stats to *out_path*, return elapsed seconds."""
    import time
    prof = cProfile.Profile()
    t0 = time.perf_counter()
    prof.enable()
    result = fn()
    prof.disable()
    elapsed = time.perf_counter() - t0
    out_path.parent.mkdir(parents=True, exist_ok=True)
    prof.dump_stats(str(out_path.with_suffix(".prof")))
    with open(out_path, "w") as fh:
        stats = pstats.Stats(prof, stream=fh)
        stats.sort_stats("cumulative")
        stats.print_stats(60)
    return elapsed


def policy_mismatch_count(a: np.ndarray, b: np.ndarray) -> int:
    """Count element-wise mismatches between two integer arrays."""
    return int(np.count_nonzero(a != b))


def build_default_setup(
    *,
    b_size: int = 5,
    d_size: int = 5,
    lam_size: int = 5,
    ze_size: int = 3,
    n_size: int = 2,
    q_size: int = 2,
    sig2_size: int = 3,
    seed: int = 42,
):
    """Build params, grids, precompute, and random V0 for scripts."""
    params = ParamsN(
        b_size=b_size, d_size=d_size, lam_size=lam_size,
        ze_size=ze_size, n_size=n_size, q_size=q_size, sig2_size=sig2_size,
    )
    state_grids = build_state_grids(params)
    shock_grids = build_shock_grids(params)
    precomp = build_ze_precompute(state_grids, shock_grids, params)

    rng = np.random.default_rng(seed)
    V0 = rng.normal(size=(
        state_grids.b.size,
        state_grids.d.size,
        state_grids.lam.size,
        state_grids.ze.size,
        shock_grids.n.size,
        shock_grids.q.size,
    )).astype(np.float64)

    return params, state_grids, shock_grids, precomp, V0
