import numpy as np

from legacy.dp_saddle.numerics.interpolation import interp_1d_scalar
from dpsaddlen.numericsn.precomputeinterpn import ze_weights


def test_ze_weights_clips_to_edges():
    grid = np.linspace(-1.0, 1.0, 5)

    ilo, w = ze_weights(grid, -10.0)
    assert ilo == 0
    assert np.isclose(w, 0.0)

    ilo, w = ze_weights(grid, 10.0)
    assert ilo == grid.size - 2
    assert np.isclose(w, 1.0)


def test_ze_weights_matches_interp_1d_scalar_linear():
    grid = np.linspace(-1.0, 1.0, 9)
    y = 3.0 * grid + 2.0

    for ze_prime in [-0.9, -0.1, 0.0, 0.3, 0.95]:
        ilo, w = ze_weights(grid, ze_prime)
        interp = (1.0 - w) * y[ilo] + w * y[ilo + 1]
        legacy = interp_1d_scalar(grid, y, float(ze_prime))
        assert np.isclose(interp, legacy, atol=1e-12)
