"""Policy index storage helpers for VFI."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np

from dpsaddlen.gridsn.stategridsn import StateGridsN


@dataclass(frozen=True)
class PolicyIdxN:
    ibp: np.ndarray
    isig2: np.ndarray
    idp: np.ndarray
    ilp: np.ndarray


def _index_for_value(grid: np.ndarray, value: float, name: str) -> int:
    matches = np.where(grid == value)[0]
    if matches.size == 1:
        return int(matches[0])
    matches = np.where(np.isclose(grid, value, rtol=0.0, atol=1e-12))[0]
    if matches.size == 1:
        return int(matches[0])
    raise ValueError(f"{name} value {value} not found in grid")


def policy_dict_to_idx(
    policies: Dict[tuple, dict],
    state_grids: StateGridsN,
    shape: Tuple[int, int, int, int, int, int],
) -> PolicyIdxN:
    ibp = np.zeros(shape, dtype=np.int32)
    isig2 = np.zeros(shape, dtype=np.int32)
    idp = np.zeros(shape, dtype=np.int32)
    ilp = np.zeros(shape, dtype=np.int32)

    for idx, pol in policies.items():
        ibp[idx] = _index_for_value(state_grids.b, pol["bprime"], "bprime")
        isig2[idx] = _index_for_value(state_grids.sig2, pol["sig2"], "sig2")
        idp[idx] = _index_for_value(state_grids.d, pol["dprime"], "dprime")
        ilp[idx] = _index_for_value(state_grids.lam, pol["lamprime"], "lamprime")

    return PolicyIdxN(ibp=ibp, isig2=isig2, idp=idp, ilp=ilp)


def policy_idx_to_dict(
    policies: PolicyIdxN,
    state_grids: StateGridsN,
) -> Dict[tuple, dict]:
    shape = policies.ibp.shape
    policies_dict: Dict[tuple, dict] = {}

    for ib in range(shape[0]):
        for idd in range(shape[1]):
            for ilam in range(shape[2]):
                for ize in range(shape[3]):
                    for i_n in range(shape[4]):
                        for i_q in range(shape[5]):
                            idx = (ib, idd, ilam, ize, i_n, i_q)
                            ibp = int(policies.ibp[idx])
                            isig2 = int(policies.isig2[idx])
                            idp = int(policies.idp[idx])
                            ilp = int(policies.ilp[idx])

                            policies_dict[idx] = {
                                "bprime": float(state_grids.b[ibp]),
                                "sig2": float(state_grids.sig2[isig2]),
                                "dprime": float(state_grids.d[idp]),
                                "lamprime": float(state_grids.lam[ilp]),
                            }

    return policies_dict
