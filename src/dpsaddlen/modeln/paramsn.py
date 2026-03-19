from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ParamsN:
    # Preferences / constants
    beta: float = 0.99
    gamma: float = 0.3
    omega: float = 100.0
    kappa: float = 1e-3

    # Shock scales
    sigma_n: float = 0.05
    sigma_q: float = 0.05
    rho_n: float = 0.0
    rho_q: float = 0.0

    # Grid specifications
    b_min: float = -1.0
    b_max: float = 1.0
    b_size: int = 11

    d_min: float = 0.0
    d_max: float = 0.3
    d_size: int = 11

    lam_min: float = -0.75
    lam_max: float = 0.75
    lam_size: int = 11

    ze_min: float = -0.2
    ze_max: float = 0.2
    ze_size: int = 7

    # n and q grids are defined as [-2*sigma, 2*sigma] with n_size/q_size points
    n_size: int = 7
    q_size: int = 7

    # sigma^2 control grid
    sig2_min: float = 0.0
    sig2_max: float = 0.005
    sig2_size: int = 7

    def validate(self) -> None:
        if not (0.0 < self.beta < 1.0):
            raise ValueError("beta must be in (0,1)")
        if self.kappa <= 0.0:
            raise ValueError("kappa must be > 0")
        if self.omega <= 0.0:
            raise ValueError("omega must be > 0")
        if self.sigma_n <= 0.0 or self.sigma_q <= 0.0:
            raise ValueError("sigmas must be > 0")
        if not (-0.999 < self.rho_n < 0.999):
            raise ValueError("rho_n must be in (-1,1)")
        if not (-0.999 < self.rho_q < 0.999):
            raise ValueError("rho_q must be in (-1,1)")

        for name, lo, hi, n in [
            ("b", self.b_min, self.b_max, self.b_size),
            ("d", self.d_min, self.d_max, self.d_size),
            ("lam", self.lam_min, self.lam_max, self.lam_size),
            ("ze", self.ze_min, self.ze_max, self.ze_size),
        ]:
            if n < 2:
                raise ValueError(f"{name}_size must be >= 2")
            if not (lo < hi):
                raise ValueError(f"{name}_min must be < {name}_max")


@dataclass(frozen=True)
class SolverConfigN:
    max_iter: int = 500
    tol: float = 1e-6
    verbose: bool = True
    return_history: bool = False
