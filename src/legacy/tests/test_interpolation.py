import numpy as np

from legacy.dp_saddle.model.parameters import Params
from legacy.dp_saddle.grids.grids import build_grids
from legacy.dp_saddle.numerics.interpolation import interp_1d, V_interp_ze_only


def test_interp_1d_clips_left_and_right():
    x = np.array([-1.0, 0.0, 2.0], dtype=float)
    y = np.array([10.0, 20.0, 30.0], dtype=float)

    # Left extrapolation should clip to left endpoint
    assert interp_1d(x, y, -999.0) == 10.0
    # Right extrapolation should clip to right endpoint
    assert interp_1d(x, y, 999.0) == 30.0


def test_interp_1d_boundary_values_exact():
    x = np.linspace(-1.0, 1.0, 11)
    y = np.sin(x)

    assert interp_1d(x, y, float(x[0])) == float(y[0])
    assert interp_1d(x, y, float(x[-1])) == float(y[-1])


def test_interp_1d_continuity_around_knot():
    # Interpolated function should be continuous at grid points
    x = np.linspace(-1.0, 1.0, 11)
    y = 3.0 * x + 2.0

    # Choose an interior knot
    k = 5
    xk = float(x[k])
    eps = 1e-12

    left = interp_1d(x, y, xk - eps)
    at = interp_1d(x, y, xk)
    right = interp_1d(x, y, xk + eps)

    # All should be extremely close for a linear function
    assert np.isclose(left, at, atol=1e-9)
    assert np.isclose(right, at, atol=1e-9)


def test_interp_1d_monotone_preservation_for_monotone_data():
    x = np.linspace(-1.0, 1.0, 11)
    y = x**3  # strictly increasing on [-1,1]

    # Sample many points; interpolant should be increasing too
    xs = np.linspace(-1.0, 1.0, 200)
    vals = np.array([interp_1d(x, y, float(t)) for t in xs])
    assert np.all(np.diff(vals) >= -1e-12)  # allow tiny numerical slack


def test_V_interp_ze_only_clips_outside_bounds():
    p = Params()
    g = build_grids(p)

    Nb, Nd, Nlam, Nze, Nn, Nq = (
        g.b.size, g.d.size, g.lam.size, g.ze.size, g.n.size, g.q.size
    )
    V = np.zeros((Nb, Nd, Nlam, Nze, Nn, Nq), dtype=np.float64)

    ib, idd, ilam, in_idx, iq_idx = 0, 0, 0, 0, 0

    # Make V strictly increasing in ze: V = ze
    for iz, ze in enumerate(g.ze):
        V[ib, idd, ilam, iz, in_idx, iq_idx] = ze

    # Query way below min -> should return value at min ze
    v_left = V_interp_ze_only(V, g, ib, idd, ilam, ze=-999.0, in_idx=in_idx, iq_idx=iq_idx)
    assert np.isclose(v_left, g.ze[0], atol=1e-12)

    # Query way above max -> should return value at max ze
    v_right = V_interp_ze_only(V, g, ib, idd, ilam, ze=999.0, in_idx=in_idx, iq_idx=iq_idx)
    assert np.isclose(v_right, g.ze[-1], atol=1e-12)

def test_V_interp_ze_only_accepts_grids_dict():
    p = Params()
    g = build_grids(p)

    Nb, Nd, Nlam, Nze, Nn, Nq = (
        g.b.size, g.d.size, g.lam.size, g.ze.size, g.n.size, g.q.size
    )

    rng = np.random.default_rng(0)
    V = rng.normal(size=(Nb, Nd, Nlam, Nze, Nn, Nq)).astype(np.float64)

    grids_dict = {"b": g.b, "d": g.d, "lam": g.lam, "ze": g.ze}
    ib, idd, ilam = 2, 3, 4
    zeq = 0.031

    v1 = V_interp_ze_only(V, grids_dict, ib, idd, ilam, zeq, in_idx=1, iq_idx=2)
    v2 = V_interp_ze_only(V, g, ib, idd, ilam, zeq, in_idx=1, iq_idx=2)

    assert np.isclose(v1, v2, atol=1e-12)
