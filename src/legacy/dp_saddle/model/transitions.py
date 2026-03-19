from __future__ import annotations

import math
import numpy as np


def _norm_cdf(x: np.ndarray) -> np.ndarray:
    """
    Standard normal CDF using erf (no scipy dependency).
    """
    return 0.5 * (1.0 + np.vectorize(math.erf)(x / math.sqrt(2.0)))


def tauchen_fixed_grid(
    grid: np.ndarray,
    rho: float,
    sigma_eps: float,
    mu: float = 0.0,
) -> np.ndarray:
    """
    Tauchen discretization on a *pre-specified* monotone grid.

    AR(1): x' = mu + rho*(x - mu) + eps, eps ~ N(0, sigma_eps^2)

    Returns P with shape (N, N) where P[i,j] = Prob(x' = grid[j] | x = grid[i]).
    Uses interval probabilities defined by midpoints between grid points.
    """
    grid = np.asarray(grid, dtype=np.float64)
    if grid.ndim != 1 or grid.size < 2:
        raise ValueError("grid must be a 1D array with at least 2 points")
    if not np.all(np.diff(grid) > 0):
        raise ValueError("grid must be strictly increasing")
    if not (-0.999 < rho < 0.999):
        raise ValueError("rho must be in (-1,1)")
    if sigma_eps <= 0:
        raise ValueError("sigma_eps must be > 0")

    N = grid.size
    P = np.zeros((N, N), dtype=np.float64)

    # Interval boundaries (midpoints); extend to -inf/+inf on edges
    mid = 0.5 * (grid[1:] + grid[:-1])
    bounds = np.empty(N + 1, dtype=np.float64)
    bounds[0] = -np.inf
    bounds[1:-1] = mid
    bounds[-1] = np.inf

    # For each current state i, compute distribution of x' and integrate over bins
    for i in range(N):
        mean_next = mu + rho * (grid[i] - mu)
        # standardize bounds
        z = (bounds - mean_next) / sigma_eps
        cdf = _norm_cdf(z)
        P[i, :] = np.diff(cdf)  # length N

    # numerical cleanup
    P = np.clip(P, 0.0, 1.0)
    row_sums = P.sum(axis=1, keepdims=True)
    P = P / row_sums

    return P


def build_joint_transition(Pn: np.ndarray, Pq: np.ndarray) -> np.ndarray:
    """
    Kronecker product for independent shocks:
    P_joint[(n,q)->(n',q')] = Pn[n,n'] * Pq[q,q'].
    """
    Pn = np.asarray(Pn, dtype=np.float64)
    Pq = np.asarray(Pq, dtype=np.float64)
    if Pn.ndim != 2 or Pn.shape[0] != Pn.shape[1]:
        raise ValueError("Pn must be square")
    if Pq.ndim != 2 or Pq.shape[0] != Pq.shape[1]:
        raise ValueError("Pq must be square")
    return np.kron(Pn, Pq)

