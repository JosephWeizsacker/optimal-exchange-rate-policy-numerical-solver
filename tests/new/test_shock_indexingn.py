from dpsaddlen.gridsn.shocksn import shock_to_joint, joint_to_shock


def test_shock_index_roundtrip():
    Nq = 5
    for i_n in range(3):
        for i_q in range(Nq):
            s = shock_to_joint(i_n, i_q, Nq)
            back_n, back_q = joint_to_shock(s, Nq)
            assert (back_n, back_q) == (i_n, i_q)
