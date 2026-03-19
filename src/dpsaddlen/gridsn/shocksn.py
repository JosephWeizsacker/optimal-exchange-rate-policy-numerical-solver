from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np

from dpsaddlen.gridsn._utils import lingrid as _lingrid
from dpsaddlen.modeln.paramsn import ParamsN
from dpsaddlen.modeln.transitions import tauchen_fixed_grid, build_joint_transition


@dataclass(frozen=True)
class ShockGridsN:
    n: np.ndarray
    q: np.ndarray
    Pn: np.ndarray
    Pq: np.ndarray
    Pjoint: np.ndarray

    def sizes(self) -> Dict[str, int]:
        return {
            "n": self.n.size,
            "q": self.q.size,
        }


def shock_to_joint(i_n: int, i_q: int, Nq: int) -> int:
    return int(i_n) * int(Nq) + int(i_q)


def joint_to_shock(s: int, Nq: int) -> Tuple[int, int]:
    i_n = int(s) // int(Nq)
    i_q = int(s) % int(Nq)
    return i_n, i_q


def build_shock_grids(params: ParamsN) -> ShockGridsN:
    params.validate()

    n = _lingrid(-2.0 * params.sigma_n, 2.0 * params.sigma_n, params.n_size)
    q = _lingrid(-2.0 * params.sigma_q, 2.0 * params.sigma_q, params.q_size)

    Pn = tauchen_fixed_grid(n, params.rho_n, params.sigma_n, mu=0.0)
    Pq = tauchen_fixed_grid(q, params.rho_q, params.sigma_q, mu=0.0)
    Pjoint = build_joint_transition(Pn, Pq)

    return ShockGridsN(n=n, q=q, Pn=Pn, Pq=Pq, Pjoint=Pjoint)
