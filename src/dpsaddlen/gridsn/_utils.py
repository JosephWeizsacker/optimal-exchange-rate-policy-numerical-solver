"""Shared grid construction utilities."""

from __future__ import annotations

import numpy as np


def lingrid(lo: float, hi: float, n: int) -> np.ndarray:
    """Create a 1D linear grid as a C-contiguous float64 array."""
    return np.asarray(np.linspace(lo, hi, n, dtype=np.float64), order="C")
