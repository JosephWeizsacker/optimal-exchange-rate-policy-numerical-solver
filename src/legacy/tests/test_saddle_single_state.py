"""Tests for saddle-point solver and VFI."""

import pytest
import numpy as np
from legacy.dp_saddle.numerics.saddle_solver import solve_saddle_single_state
from legacy.dp_saddle.grids.grids import build_grids, grid_size
from legacy.dp_saddle.model.parameters import Params
from legacy.dp_saddle.model.transitions import build_joint_transition
from legacy.dp_saddle.solvers.vfi import vfi


class TestSaddleSolver:
    """Test saddle-point solver at a single state."""
    
    def test_solver_returns_valid_policy(self):
        """Solver should return valid policy dict."""
        params = Params(b_size=3, d_size=3, lam_size=2, ze_size=2, n_size=2, q_size=2)
        grids = build_grids(params)
        
        # Convert grids to dict
        grids_dict = {'b': grids.b, 'd': grids.d, 'lam': grids.lam, 'ze': grids.ze, 'n': grids.n, 'q': grids.q}
        
        P_e = np.eye(grids.ze.size)
        P_n = np.eye(grids.n.size)
        P_joint = build_joint_transition(P_e, P_n)
        
        # Initialize V as 6D: (Nb, Nd, Nlam, Nze, Nn, Nq)
        V_array = np.zeros((grids.b.size, grids.d.size, grids.lam.size, grids.ze.size, grids.n.size, grids.q.size))
        
        state_idx = (0, 0, 0, 0)
        shock_idx = 0
        
        res, _ = solve_saddle_single_state(V_array, grids_dict, P_joint, params, state_idx, shock_idx)
        
        # Check types - res is a SaddleResult object
        assert isinstance(res.value_total, (int, float, np.number)), "Value should be numeric"
        assert hasattr(res, 'bprime') and hasattr(res, 'sig2'), "Result should have bprime and sig2"
    
    def test_solver_bounded_policies(self):
        """Policies should respect grid bounds."""
        params = Params(b_size=4, d_size=3, lam_size=2, ze_size=2, n_size=2, q_size=2,
                       b_min=0.0, b_max=2.0)
        grids = build_grids(params)
        
        # Convert grids to dict
        grids_dict = {'b': grids.b, 'd': grids.d, 'lam': grids.lam, 'ze': grids.ze, 'n': grids.n, 'q': grids.q}
        
        P_e = np.eye(grids.ze.size)
        P_n = np.eye(grids.n.size)
        P_joint = build_joint_transition(P_e, P_n)
        
        V_array = np.zeros((grids.b.size, grids.d.size, grids.lam.size, grids.ze.size, grids.n.size, grids.q.size))
        
        for state_idx in [(0, 0, 0, 0), (1, 1, 0, 1)]:
            res, _ = solve_saddle_single_state(V_array, grids_dict, P_joint, params, state_idx, 0)
            
            # Policy bprime should be in grid bounds (allowing for rounding)
            b_min, b_max = params.b_min, params.b_max
            assert b_min - 0.01 <= res.bprime <= b_max + 0.01, \
                f"Policy bprime={res.bprime} outside bounds [{b_min}, {b_max}]"
    
    def test_solver_consistent_across_calls(self):
        """Same state should give same solution."""
        params = Params(b_size=3, d_size=3, lam_size=2, ze_size=2, n_size=2, q_size=2)
        grids = build_grids(params)
        
        # Convert grids to dict
        grids_dict = {'b': grids.b, 'd': grids.d, 'lam': grids.lam, 'ze': grids.ze, 'n': grids.n, 'q': grids.q}
        
        P_e = np.eye(grids.ze.size)
        P_n = np.eye(grids.n.size)
        P_joint = build_joint_transition(P_e, P_n)
        
        V_array = np.ones((grids.b.size, grids.d.size, grids.lam.size, grids.ze.size, grids.n.size, grids.q.size))
        
        state_idx = (1, 1, 0, 0)
        
        res1, _ = solve_saddle_single_state(V_array, grids_dict, P_joint, params, state_idx, 0)
        res2, _ = solve_saddle_single_state(V_array, grids_dict, P_joint, params, state_idx, 0)
        
        assert np.isclose(res1.value_total, res2.value_total), f"Values differ: {res1.value_total} vs {res2.value_total}"
        assert np.isclose(res1.bprime, res2.bprime), "bprime differs"
        assert np.isclose(res1.sig2, res2.sig2), "sig2 differs"


class TestVFI:
    """Test value function iteration."""
    
    def test_vfi_tiny_grid(self):
        """VFI runs on tiny grid without errors."""
        params = Params(b_size=2, d_size=2, lam_size=2, ze_size=2, n_size=2, q_size=2)
        grids = build_grids(params)
        
        # Convert grids to dict
        grids_dict = {'b': grids.b, 'd': grids.d, 'lam': grids.lam, 'ze': grids.ze, 'n': grids.n, 'q': grids.q}
        
        P_e = np.eye(grids.ze.size)
        P_n = np.eye(grids.n.size)
        P_joint = build_joint_transition(P_e, P_n)
        
        V0 = np.zeros((grids.b.size, grids.d.size, grids.lam.size, grids.ze.size, grids.n.size, grids.q.size))
        
        V_final, policies = vfi(V0, grids_dict, P_joint, params, max_iter=1, verbose=False)
        
        assert V_final.shape == V0.shape
        assert len(policies) > 0
    
    def test_grid_size_calculation(self):
        """grid_size() computes correct total points."""
        params = Params(b_size=3, d_size=4, lam_size=2, ze_size=2, n_size=3, q_size=2)
        grids = build_grids(params)
        
        size = grid_size(grids)
        expected = 3 * 4 * 2 * 2 * 3 * 2 * 7  # b, d, lam, ze, n, q, sig2
        assert size == expected, f"grid_size returned {size}, expected {expected}"

