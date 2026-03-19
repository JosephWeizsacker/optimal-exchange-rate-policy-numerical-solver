from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np

from dpsaddlen.gridsn._utils import lingrid as _lingrid
from dpsaddlen.modeln.paramsn import ParamsN


@dataclass(frozen=True)
class StateGridsN:
    b: np.ndarray
    d: np.ndarray
    lam: np.ndarray
    ze: np.ndarray
    sig2: np.ndarray

    def sizes(self) -> Dict[str, int]:
        return {
            "b": self.b.size,
            "d": self.d.size,
            "lam": self.lam.size,
            "ze": self.ze.size,
            "sig2": self.sig2.size,
        }


def build_state_grids(params: ParamsN) -> StateGridsN:
    params.validate()

    b = _lingrid(params.b_min, params.b_max, params.b_size)
    d = _lingrid(params.d_min, params.d_max, params.d_size)
    lam = _lingrid(params.lam_min, params.lam_max, params.lam_size)
    ze = _lingrid(params.ze_min, params.ze_max, params.ze_size)
    sig2 = _lingrid(params.sig2_min, params.sig2_max, params.sig2_size)

    return StateGridsN(b=b, d=d, lam=lam, ze=ze, sig2=sig2)
