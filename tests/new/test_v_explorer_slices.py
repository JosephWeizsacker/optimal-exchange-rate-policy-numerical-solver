"""Sanity tests for VFI explorer slice computation."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.utils_load_run import load_run


AXIS_ORDER = ("b", "d", "lam", "ze", "n", "q")


def value_to_index(grid: np.ndarray, v: float) -> int:
    """Find index of grid value closest to v."""
    return int(np.argmin(np.abs(grid - v)))


def compute_slice(
    V: np.ndarray,
    grids: dict,
    axis_name: str,
    values: dict,
) -> np.ndarray:
    """Compute a 1D slice along axis_name with other dims fixed at values."""
    axis_idx = AXIS_ORDER.index(axis_name)
    indices = [value_to_index(grids[name], values[name]) for name in AXIS_ORDER]
    indices[axis_idx] = slice(None)
    return V[tuple(indices)]


def test_slice_lengths() -> None:
    """Test that slice lengths match grid lengths for all axes."""
    run_dir = PROJECT_ROOT / "out" / "production_vfi_howard_strict" / "20260212T063505"
    if not run_dir.exists():
        print(f"Skipping test: {run_dir} not found")
        return

    data = load_run(str(run_dir))
    V = data["V_final"]
    grids = data["grids"]

    mid_values = {name: float(grids[name][grids[name].size // 2]) for name in AXIS_ORDER}

    for axis_name in AXIS_ORDER:
        slice_result = compute_slice(V, grids, axis_name, mid_values)
        expected_len = grids[axis_name].size
        actual_len = slice_result.size
        assert actual_len == expected_len, (
            f"Slice along {axis_name}: expected length {expected_len}, got {actual_len}"
        )
        print(f"✓ {axis_name}: slice length {actual_len} matches grid length {expected_len}")

    print("\n✓ All slice length tests passed")


def test_grid_alignment() -> None:
    """Test that grid lengths match V.shape."""
    run_dir = PROJECT_ROOT / "out" / "production_vfi_howard_strict" / "20260212T063505"
    if not run_dir.exists():
        print(f"Skipping test: {run_dir} not found")
        return

    data = load_run(str(run_dir))
    V = data["V_final"]
    grids = data["grids"]

    for i, name in enumerate(AXIS_ORDER):
        expected = V.shape[i]
        actual = grids[name].size
        assert actual == expected, (
            f"Grid {name}: V.shape[{i}]={expected} but grid size={actual}"
        )
        print(f"✓ {name}: grid size {actual} matches V.shape[{i}]")

    print("\n✓ Grid alignment tests passed")


if __name__ == "__main__":
    test_grid_alignment()
    test_slice_lengths()
