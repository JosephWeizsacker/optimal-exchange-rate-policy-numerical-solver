#!/usr/bin/env python3
"""Run VFI on tiny coarse grid for testing."""

import numpy as np
import sys
from pathlib import Path

from legacy.dp_saddle.model.parameters import Params
from legacy.dp_saddle.grids.grids import build_grids, grid_size
from legacy.dp_saddle.model.transitions import tauchen_fixed_grid, build_joint_transition
from legacy.dp_saddle.solvers.vfi import vfi

# Add src to path
src_path = Path(__file__).parent.parent / "src"
sys.path.insert(0, str(src_path))


def main():
    print("=" * 60)
    print("Coarse Grid VFI Test")
    print("=" * 60)
    
    # Create small parameters for testing
    params = Params(
        b_size=3,
        d_size=3,
        lam_size=2,
        ze_size=2,
        n_size=2,
        q_size=2,
        b_min=0.0,
        b_max=2.0,
        d_min=-1.0,
        d_max=1.0,
        lam_min=0.0,
        lam_max=1.0,
        beta=0.95,
        rho_n=0.8,
        rho_q=0.8,
        sigma_n=0.1,
        sigma_q=0.1,
    )
    
    print("\nParameters:")
    print(f"  Grid sizes: b={params.b_size}, d={params.d_size}, lam={params.lam_size}")
    print(f"             ze={params.ze_size}, n={params.n_size}, q={params.q_size}")
    print(f"  Beta: {params.beta}")
    
    # Build grids
    grids = build_grids(params)
    print(f"\nGrid sizes:")
    for key in ['b', 'd', 'lam', 'ze', 'n', 'q', 'sig2']:
        grid = getattr(grids, key)
        print(f"  {key}: {len(grid)} points from {grid[0]:.3f} to {grid[-1]:.3f}")
    
    print(f"  Total grid points: {grid_size(grids)}")
    
    # Build transition matrices
    P_n = tauchen_fixed_grid(grids.n, rho=params.rho_n, sigma_eps=params.sigma_n)
    P_q = tauchen_fixed_grid(grids.q, rho=params.rho_q, sigma_eps=params.sigma_q)
    P_joint = build_joint_transition(P_n, P_q)
    
    print(f"\nTransition matrices:")
    print(f"  n-shock: {P_n.shape}")
    print(f"  q-shock: {P_q.shape}")
    print(f"  Joint: {P_joint.shape}")
    print(f"  Row sums check (P_n): min={P_n.sum(axis=1).min():.6f}, max={P_n.sum(axis=1).max():.6f}")
    print(f"  Row sums check (P_q): min={P_q.sum(axis=1).min():.6f}, max={P_q.sum(axis=1).max():.6f}")
    
    # Initialize value function
    V0 = np.zeros((grids.b.size, grids.d.size, grids.lam.size, grids.ze.size, grids.n.size, grids.q.size))
    
    print(f"\nValue function shape: {V0.shape}")
    print(f"Initial V: min={V0.min():.3f}, max={V0.max():.3f}, mean={V0.mean():.3f}")
    
    # Run VFI (just 2 iterations)
    print("\n" + "=" * 60)
    print("Running VFI (max 2 iterations)...")
    print("=" * 60)
    
    # Convert grids to dict for VFI (expects Dict[str, np.ndarray])
    grids_dict = {'b': grids.b, 'd': grids.d, 'lam': grids.lam, 'ze': grids.ze, 'n': grids.n, 'q': grids.q, 'sig2': grids.sig2}
    
    V_final, policies = vfi(V0, grids_dict, P_joint, params, max_iter=2, tol=1e-4, verbose=True)
    
    print("\nFinal V statistics:")
    print(f"  min={V_final.min():.6f}, max={V_final.max():.6f}, mean={V_final.mean():.6f}")
    print(f"  Number of policies: {len(policies)}")
    
    # Sample policy
    sample_state = (0, 0, 0, 0, 0)
    if sample_state in policies:
        print(f"\nSample policy at state {sample_state}: {policies[sample_state]}")
    
    print("\n" + "=" * 60)
    print("Test completed successfully!")
    print("=" * 60)


if __name__ == "__main__":
    main()



