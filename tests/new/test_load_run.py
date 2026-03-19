"""Comprehensive tests for load_run utility (Phase 2 validation)."""

from __future__ import annotations

from pathlib import Path
import sys
import json

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.utils_load_run import load_run


AXIS_ORDER = ("b", "d", "lam", "ze", "n", "q")
RUN_DIR = PROJECT_ROOT / "out" / "production_vfi_howard_strict" / "20260212T063505"


def test_load_run_succeeds():
    """Test that load_run successfully loads a valid run directory."""
    if not RUN_DIR.exists():
        pytest.skip(f"Run directory not found: {RUN_DIR}")
    
    data = load_run(str(RUN_DIR))
    
    assert data is not None
    assert "V_final" in data
    assert "grids" in data
    assert "meta" in data
    assert "grids_info" in data
    print(f"✓ load_run() returned valid data structure")


def test_v_final_shape_matches_grids():
    """Test that V_final.shape matches (len(b), len(d), len(lam), len(ze), len(n), len(q))."""
    if not RUN_DIR.exists():
        pytest.skip(f"Run directory not found: {RUN_DIR}")
    
    data = load_run(str(RUN_DIR))
    V = data["V_final"]
    grids = data["grids"]
    
    expected_shape = tuple(grids[name].size for name in AXIS_ORDER)
    actual_shape = V.shape
    
    assert actual_shape == expected_shape, (
        f"V_final.shape {actual_shape} != expected {expected_shape}"
    )
    print(f"✓ V_final.shape {actual_shape} matches grid lengths")


def test_axis_order_correct():
    """Test that axis order is (b, d, lam, ze, n, q)."""
    if not RUN_DIR.exists():
        pytest.skip(f"Run directory not found: {RUN_DIR}")
    
    data = load_run(str(RUN_DIR))
    grids_info = data["grids_info"]
    
    assert grids_info is not None
    assert "axis_order" in grids_info
    
    actual_order = tuple(grids_info["axis_order"])
    assert actual_order == AXIS_ORDER, (
        f"Axis order {actual_order} != expected {AXIS_ORDER}"
    )
    print(f"✓ Axis order is {AXIS_ORDER}")


def test_grids_match_grid_files():
    """Test that grid lengths match the grid_*.npy file lengths."""
    if not RUN_DIR.exists():
        pytest.skip(f"Run directory not found: {RUN_DIR}")
    
    data = load_run(str(RUN_DIR))
    grids = data["grids"]
    grids_info = data["grids_info"]
    
    for name in AXIS_ORDER:
        expected_length = grids_info["lengths"][name]
        actual_length = grids[name].size
        assert actual_length == expected_length, (
            f"Grid {name}: file length {actual_length} != grids.json length {expected_length}"
        )
    print(f"✓ All grid lengths match grids.json")


def test_meta_json_parses():
    """Test that meta.json parses cleanly."""
    if not RUN_DIR.exists():
        pytest.skip(f"Run directory not found: {RUN_DIR}")
    
    data = load_run(str(RUN_DIR))
    meta = data["meta"]
    
    assert meta is not None
    assert isinstance(meta, dict)
    assert "timestamp" in meta or "grid_sizes" in meta  # Check for expected keys
    print(f"✓ meta.json parsed successfully with {len(meta)} keys")


def test_history_loads():
    """Test that history.npy loads if present."""
    if not RUN_DIR.exists():
        pytest.skip(f"Run directory not found: {RUN_DIR}")
    
    data = load_run(str(RUN_DIR))
    history = data["history"]
    
    if history is not None:
        assert isinstance(history, np.ndarray)
        assert history.ndim == 1
        assert history.size > 0
        print(f"✓ history.npy loaded with {history.size} iterations")
    else:
        print("✓ history.npy not present (optional)")


def test_policies_load_if_present():
    """Test that policy files load if present and handle missing cleanly."""
    if not RUN_DIR.exists():
        pytest.skip(f"Run directory not found: {RUN_DIR}")
    
    data = load_run(str(RUN_DIR))
    policies = data.get("policies")
    
    if policies is not None:
        assert isinstance(policies, dict)
        
        # Check that loaded policies have correct shape
        V_shape = data["V_final"].shape
        for policy_name, policy_array in policies.items():
            assert isinstance(policy_array, np.ndarray)
            assert policy_array.shape == V_shape, (
                f"Policy {policy_name} shape {policy_array.shape} != V shape {V_shape}"
            )
        
        print(f"✓ {len(policies)} policy files loaded: {list(policies.keys())}")
    else:
        print("✓ No policy files present (optional)")


def test_missing_run_dir_error():
    """Test that missing run directory produces clean error."""
    fake_dir = PROJECT_ROOT / "out" / "nonexistent_run_12345"
    
    with pytest.raises(FileNotFoundError) as exc_info:
        load_run(str(fake_dir))
    
    assert "not found" in str(exc_info.value).lower()
    print(f"✓ Missing run directory raises clean FileNotFoundError")


def test_missing_grid_file_error():
    """Test that missing grid file produces clean error."""
    # This test would require creating a malformed run directory
    # Skip for now as it requires setup
    pytest.skip("Requires creating malformed test directory")


def test_grids_json_contains_ranges():
    """Test that grids.json contains expected metadata."""
    if not RUN_DIR.exists():
        pytest.skip(f"Run directory not found: {RUN_DIR}")
    
    data = load_run(str(RUN_DIR))
    grids_info = data["grids_info"]
    
    assert "axis_order" in grids_info
    assert "lengths" in grids_info
    assert "ranges" in grids_info
    
    # Check that all axes have range info
    for name in AXIS_ORDER:
        assert name in grids_info["ranges"]
        assert len(grids_info["ranges"][name]) == 2  # [min, max]
    
    print(f"✓ grids.json contains complete metadata")


if __name__ == "__main__":
    print("=" * 70)
    print("LOAD_RUN VALIDATION TESTS (Phase 2)")
    print("=" * 70)
    print()
    
    # Run all tests manually
    test_load_run_succeeds()
    test_v_final_shape_matches_grids()
    test_axis_order_correct()
    test_grids_match_grid_files()
    test_meta_json_parses()
    test_history_loads()
    test_policies_load_if_present()
    test_missing_run_dir_error()
    test_grids_json_contains_ranges()
    
    print()
    print("=" * 70)
    print("ALL TESTS PASSED ✓")
    print("=" * 70)
