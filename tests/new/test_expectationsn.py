import numpy as np

from dpsaddlen.gridsn.shocksn import shock_to_joint
from dpsaddlen.numericsn.expectationsn import ev_zeprimetable


def test_ev_zeprimetable_matches_explicit_sum():
    rng = np.random.default_rng(0)
    Nb, Nd, Nlam, Nze, Nn, Nq = 3, 4, 5, 6, 2, 3
    V = rng.normal(size=(Nb, Nd, Nlam, Nze, Nn, Nq)).astype(np.float64)

    P_row = rng.random(size=(Nn * Nq))
    P_row = P_row / P_row.sum()
    Pjoint = np.zeros((Nn * Nq, Nn * Nq), dtype=np.float64)

    i_n, i_q = 1, 2
    shock_idx = shock_to_joint(i_n, i_q, Nq)
    Pjoint[shock_idx, :] = P_row

    ibp = 1
    ilo = 2
    w = 0.35

    ev_table = ev_zeprimetable(V, Pjoint, i_n, i_q, ibp, ilo, w)

    expected = np.zeros((Nd, Nlam), dtype=np.float64)
    for n_next in range(Nn):
        for q_next in range(Nq):
            prob = P_row[n_next * Nq + q_next]
            v_lo = V[ibp, :, :, ilo, n_next, q_next]
            v_hi = V[ibp, :, :, ilo + 1, n_next, q_next]
            expected += prob * ((1.0 - w) * v_lo + w * v_hi)

    assert np.allclose(ev_table, expected, atol=1e-12)
