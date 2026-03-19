"""Value function iteration solver."""

import numpy as np
from typing import Dict, Tuple, List
from legacy.dp_saddle.numerics.expectations import validate_expectations_inputs
from legacy.dp_saddle.numerics.saddle_solver import (
    solve_saddle_single_state,
    solve_saddle_single_state_fast,
    build_precomputed,
)
from legacy.dp_saddle.model.parameters import Params
import warnings

# Show each clipping warning only once (still visible, not spammy)
warnings.filterwarnings("once", category=RuntimeWarning)



def vfi(V0: np.ndarray,
    grids: Dict[str, np.ndarray],
    P_joint: np.ndarray,
    params: Params,
    max_iter: int = 100,
    tol: float = 1e-4,
    verbose: bool = True,
    return_history: bool = False,
    fast_path: bool = True):
    """Value function iteration with saddle-point solver.
    
    Args:
        V0: (n_b, n_d, n_lam, n_ze, n_n, n_q) initial value function (6D)
        grids: Dictionary of grid arrays (must include 'n' and 'q')
        P_joint: Joint shock transition matrix
        params: Model parameters
        max_iter: Maximum iterations
        tol: Convergence tolerance
        verbose: Print progress
        return_history: If True, return convergence history
        fast_path: If True (default), use optimized solver that skips
            per-call validation and dict construction in the inner loop.
            Set to False to use the original reference implementation.
    
    Returns:
        If return_history is False:
            (V_converged, policies_dict)
        If return_history is True:
            (V_converged, policies_dict, history)

        where:
            V_converged: Converged value function
            policies_dict: Optimal policies at each state
    """
    # Basic validation
    if not isinstance(V0, np.ndarray) or V0.ndim != 6:
        raise ValueError("V0 must be a 6D numpy array with shape (Nb, Nd, Nlam, Nze, Nn, Nq)")

    required = ("b", "d", "lam", "ze", "n", "q")
    for k in required:
        if k not in grids:
            raise KeyError(f"grids missing required key '{k}'")

    V_current = V0.copy()
    V_policies = {}

    # Grid dimensions - V0 is now 6D
    n_b, n_d, n_lam, n_ze, n_n, n_q = V0.shape
    n_shock = n_n * n_q  # Total number of combined shocks

    # Validate P_joint shape
    if P_joint.ndim != 2 or P_joint.shape[0] != P_joint.shape[1]:
        raise ValueError("P_joint must be a square 2D array")
    if P_joint.shape[0] != n_shock:
        raise ValueError(
            f"P_joint shape {P_joint.shape} inconsistent with n_n*n_q={n_shock}"
        )

    # One-time EV validation (rows, grids, and V shape) before the loop
    validate_expectations_inputs(
        V_current,
        grids,
        P_joint,
        check_stochastic=True,
    )

    # Select solver
    if fast_path:
        _precomputed = build_precomputed(grids, P_joint, params)
    else:
        _precomputed = None

    history = []

    for iteration in range(max_iter):
        V_next = np.zeros_like(V_current)

        # Loop over all state indices
        for i_b in range(n_b):
            for i_d in range(n_d):
                for i_lam in range(n_lam):
                    for i_ze in range(n_ze):
                        for shock_idx in range(n_shock):
                            # Decode shock index: shock_idx = i_n * n_q + i_q
                            i_n = shock_idx // n_q
                            i_q = shock_idx % n_q

                            state_idx = (i_b, i_d, i_lam, i_ze)

                            # Solve saddle-point problem
                            if fast_path:
                                res, _ = solve_saddle_single_state_fast(
                                    V_current, grids, P_joint, params,
                                    state_idx, shock_idx,
                                    _precomputed=_precomputed,
                                )
                            else:
                                res, _ = solve_saddle_single_state(
                                    V_current, grids, P_joint, params,
                                    state_idx, shock_idx,
                                    validate_ev=False,
                                )
                            
                            # Store in 6D array
                            V_next[i_b, i_d, i_lam, i_ze, i_n, i_q] = res.value_total
                            V_policies[(i_b, i_d, i_lam, i_ze, i_n, i_q)] = {
                                'bprime': res.bprime,
                                'sig2': res.sig2,
                                'dprime': res.dprime,
                                'lamprime': res.lamprime,
                            }
        
        # Check convergence
        diff = np.max(np.abs(V_next - V_current))
        history.append(float(diff))
        
        if verbose:
            print(f"Iteration {iteration + 1}: max diff = {diff:.6e}")
        
        if diff < tol:
            if verbose:
                print(f"Converged in {iteration + 1} iterations")
            if return_history:
                return V_next, V_policies, history
            return V_next, V_policies
        
        V_current = V_next
    
    if verbose:
        print(f"Did not converge after {max_iter} iterations")
    
    if return_history:
        return V_current, V_policies, history
    return V_current, V_policies
