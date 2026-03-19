
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np

from legacy.dp_saddle.model.parameters import Params


@dataclass(frozen=True)
class Grids:
    b: np.ndarray
    d: np.ndarray
    lam: np.ndarray
    ze: np.ndarray
    n: np.ndarray
    q: np.ndarray
    sig2: np.ndarray

    def sizes(self) -> Dict[str, int]:
        return {
            "b": self.b.size,
            "d": self.d.size,
            "lam": self.lam.size,
            "ze": self.ze.size,
            "n": self.n.size,
            "q": self.q.size,
            "sig2": self.sig2.size,
        }


def _lingrid(lo: float, hi: float, n: int) -> np.ndarray:
    return np.linspace(lo, hi, n, dtype=np.float64)


def build_grids(params: Params) -> Grids:
    params.validate()

    b = _lingrid(params.b_min, params.b_max, params.b_size)
    d = _lingrid(params.d_min, params.d_max, params.d_size)
    lam = _lingrid(params.lam_min, params.lam_max, params.lam_size)
    ze = _lingrid(params.ze_min, params.ze_max, params.ze_size)

    # Shocks: [-2*sigma, 2*sigma] with 7 points
    n = _lingrid(-2.0 * params.sigma_n, 2.0 * params.sigma_n, params.n_size)
    q = _lingrid(-2.0 * params.sigma_q, 2.0 * params.sigma_q, params.q_size)

    # Control grid for sigma^2
    sig2 = _lingrid(params.sig2_min, params.sig2_max, params.sig2_size)

    return Grids(b=b, d=d, lam=lam, ze=ze, n=n, q=q, sig2=sig2)


def grid_size(grids: Grids | Dict[str, np.ndarray]) -> int:
    """Total number of grid points (product of all dimensions)."""
    if isinstance(grids, Grids):
        grids = grids.sizes()
    
    size = 1
    for length in grids.values():
        size *= length
    return size

