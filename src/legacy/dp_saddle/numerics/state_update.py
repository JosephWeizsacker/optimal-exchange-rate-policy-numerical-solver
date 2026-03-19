from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from legacy.dp_saddle.model.parameters import Params


def ze_prime(b: float, bprime: float, n: float, sig2: float, params: Params) -> float:
    """
    Law of motion for expectations state z_e'.

    From the model:
        z = b - beta*b'
        z_e' = z + omega*sig2*(n - b')
             = (b - beta*b') + omega*sig2*(n - b')
    """
    return (b - params.beta * bprime) + params.omega * sig2 * (n - bprime)
