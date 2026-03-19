"""VFI Numba Validation Suite Summary

This test suite validates the Numba VFI implementation before production runs.

## Tests included:

1. **Medium-grid one-iteration equivalence**: 
   - Grid: 7×7×7×4×3×3×4
   - Asserts max |V_numpy - V_numba| < 1e-12
   - Asserts zero policy mismatches

2. **Numba determinism**:
   - Calls solve_saddle_single_state_numba twice for the same state
   - Asserts identical outputs (value and all policy indices)

3. **Degenerate transition (single future state)**:
   - Modifies Pjoint row to concentrate all mass on one state
   - Verifies EV collapses to single interpolated lookup
   - Asserts NumPy/Numba equality

4. **Ze-interpolation boundary handling**:
   - Forces ze_p below/above grid bounds via extreme omega
   - Verifies no out-of-bounds errors
   - Asserts finite outputs and NumPy/Numba equality

## Usage:

Run before any production VFI run:
```
pytest tests/new/test_vfi_numba_validation.py::test_all_validation_suite -v -s
```

Expected output: ALL VALIDATION TESTS PASSED

If any test fails, DO NOT proceed to production runs. Debug the solver first.
