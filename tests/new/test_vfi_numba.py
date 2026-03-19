import numpy as np
import pytest

from dpsaddlen.gridsn.stategridsn import build_state_grids
from dpsaddlen.gridsn.shocksn import build_shock_grids
from dpsaddlen.modeln.paramsn import ParamsN
from dpsaddlen.numericsn.expectationsn import ev_zeprimetable_weights
from dpsaddlen.numericsn.precomputeinterpn import build_ze_precompute
from dpsaddlen.solversn.vfin import vfi_n

pytest.importorskip("numba")

GAP_TOL = 1e-10


def _index_for_value(grid: np.ndarray, value: float, name: str) -> int:
    matches = np.where(grid == value)[0]
    if matches.size == 1:
        return int(matches[0])
    matches = np.where(np.isclose(grid, value, rtol=0.0, atol=1e-12))[0]
    if matches.size == 1:
        return int(matches[0])
    raise ValueError(f"{name} value {value} not found in grid")


def _inside_table_and_outside(
    V: np.ndarray,
    state_grids,
    shock_grids,
    params: ParamsN,
    precomp,
    state_idx: tuple[int, int, int, int, int, int],
    ibp: int,
    isig2: int,
) -> tuple[np.ndarray, float]:
    ib, idd, ilam, ize, i_n, i_q = state_idx

    b = float(state_grids.b[ib])
    d = float(state_grids.d[idd])
    lam = float(state_grids.lam[ilam])
    ze = float(state_grids.ze[ize])
    n_val = float(shock_grids.n[i_n])
    q = float(shock_grids.q[i_q])

    bprime = float(state_grids.b[ibp])
    sig2 = float(state_grids.sig2[isig2])

    beta = float(params.beta)
    gamma = float(params.gamma)
    kappa = float(params.kappa)

    frac = d / (1.0 + d)
    outside = (1.0 - gamma) * frac * (ze * ze)

    x = b - beta * bprime
    y = x - q

    const = (
        gamma * (x * x)
        + (1.0 - gamma) * frac * (y * y)
        - ((2.0 * (1.0 - gamma) * frac * ze) + lam) * x
    )

    ze_p = (b - beta * bprime) + params.omega * sig2 * (n_val - bprime)
    ilo, w = precomp.lookup(ib, i_n, ibp, isig2)

    shock_idx = i_n * shock_grids.q.size + i_q
    P_row = np.asarray(shock_grids.Pjoint[shock_idx, :], dtype=np.float64)
    weights = P_row.reshape(shock_grids.n.size, shock_grids.q.size)

    EV_table = ev_zeprimetable_weights(V, weights, ibp, int(ilo), float(w))

    dprime_col = state_grids.d[:, None]
    lamprime_row = state_grids.lam[None, :]

    t3 = -beta * (1.0 - gamma) * dprime_col * sig2 - (kappa * 0.5) * (
        lamprime_row * lamprime_row + dprime_col * dprime_col - sig2 * sig2
    )
    t4 = beta * lamprime_row * ze_p

    inside_table = const + t3 + t4 + beta * EV_table
    return inside_table, float(outside)


def _top2_gap(table: np.ndarray) -> float:
    flat = table.ravel()
    if flat.size < 2:
        return 0.0
    idx = np.argpartition(flat, -2)[-2:]
    top2 = flat[idx]
    return float(np.max(top2) - np.min(top2))

def test_vfi_numba_matches_numpy_one_iter():
    params_n = ParamsN(b_size=4, d_size=4, lam_size=4, ze_size=3, n_size=2, q_size=2, sig2_size=3)
    state_grids = build_state_grids(params_n)
    shock_grids = build_shock_grids(params_n)
    precomp = build_ze_precompute(state_grids, shock_grids, params_n)

    rng = np.random.default_rng(22)
    V0 = rng.normal(size=(
        state_grids.b.size,
        state_grids.d.size,
        state_grids.lam.size,
        state_grids.ze.size,
        shock_grids.n.size,
        shock_grids.q.size,
    )).astype(np.float64)

    V_np, pol_np = vfi_n(
        V0,
        state_grids,
        shock_grids,
        params_n,
        max_iter=1,
        tol=0.0,
        verbose=False,
        solver="numpy",
        precomp=precomp,
    )

    V_nb, pol_nb = vfi_n(
        V0,
        state_grids,
        shock_grids,
        params_n,
        max_iter=1,
        tol=0.0,
        verbose=False,
        solver="numba",
        precomp=precomp,
    )

    assert np.allclose(V_np, V_nb, atol=1e-12)
    assert pol_np.keys() == pol_nb.keys()
    for key in pol_np:
        assert pol_np[key] == pol_nb[key]


def test_vfi_numba_matches_numpy_three_iters():
    params_n = ParamsN(b_size=5, d_size=5, lam_size=5, ze_size=3, n_size=2, q_size=2, sig2_size=3)
    state_grids = build_state_grids(params_n)
    shock_grids = build_shock_grids(params_n)
    precomp = build_ze_precompute(state_grids, shock_grids, params_n)

    rng = np.random.default_rng(123)
    V0 = rng.normal(size=(
        state_grids.b.size,
        state_grids.d.size,
        state_grids.lam.size,
        state_grids.ze.size,
        shock_grids.n.size,
        shock_grids.q.size,
    )).astype(np.float64)

    V_np, pol_np = vfi_n(
        V0,
        state_grids,
        shock_grids,
        params_n,
        max_iter=3,
        tol=0.0,
        verbose=False,
        solver="numpy",
        precomp=precomp,
    )

    V_nb, pol_nb = vfi_n(
        V0,
        state_grids,
        shock_grids,
        params_n,
        max_iter=3,
        tol=0.0,
        verbose=False,
        solver="numba",
        precomp=precomp,
    )

    assert np.allclose(V_np, V_nb, atol=1e-12)
    assert pol_np.keys() == pol_nb.keys()
    for key in pol_np:
        assert pol_np[key] == pol_nb[key]


def test_vfi_numba_policy_only_differs_on_ties():
    params_n = ParamsN(b_size=4, d_size=4, lam_size=4, ze_size=3, n_size=2, q_size=2, sig2_size=3)
    state_grids = build_state_grids(params_n)
    shock_grids = build_shock_grids(params_n)
    precomp = build_ze_precompute(state_grids, shock_grids, params_n)

    rng = np.random.default_rng(44)
    V0 = rng.normal(size=(
        state_grids.b.size,
        state_grids.d.size,
        state_grids.lam.size,
        state_grids.ze.size,
        shock_grids.n.size,
        shock_grids.q.size,
    )).astype(np.float64)

    V_np, pol_np = vfi_n(
        V0,
        state_grids,
        shock_grids,
        params_n,
        max_iter=1,
        tol=0.0,
        verbose=False,
        solver="numpy",
        precomp=precomp,
    )

    V_nb, pol_nb = vfi_n(
        V0,
        state_grids,
        shock_grids,
        params_n,
        max_iter=1,
        tol=0.0,
        verbose=False,
        solver="numba",
        precomp=precomp,
    )

    assert np.allclose(V_np, V_nb, atol=1e-12)

    for state_idx in pol_np:
        pol_a = pol_np[state_idx]
        pol_b = pol_nb[state_idx]

        if pol_a == pol_b:
            continue

        ibp_a = _index_for_value(state_grids.b, pol_a["bprime"], "bprime")
        isig2_a = _index_for_value(state_grids.sig2, pol_a["sig2"], "sig2")
        idp_a = _index_for_value(state_grids.d, pol_a["dprime"], "dprime")
        ilp_a = _index_for_value(state_grids.lam, pol_a["lamprime"], "lamprime")

        ibp_b = _index_for_value(state_grids.b, pol_b["bprime"], "bprime")
        isig2_b = _index_for_value(state_grids.sig2, pol_b["sig2"], "sig2")
        idp_b = _index_for_value(state_grids.d, pol_b["dprime"], "dprime")
        ilp_b = _index_for_value(state_grids.lam, pol_b["lamprime"], "lamprime")

        inside_a, outside_a = _inside_table_and_outside(
            V0, state_grids, shock_grids, params_n, precomp, state_idx, ibp_a, isig2_a
        )
        inside_b, outside_b = _inside_table_and_outside(
            V0, state_grids, shock_grids, params_n, precomp, state_idx, ibp_b, isig2_b
        )

        gap_a = _top2_gap(inside_a)
        gap_b = _top2_gap(inside_b)

        if min(gap_a, gap_b) > GAP_TOL:
            raise AssertionError(
                f"Policy mismatch with non-tie gap: gap_a={gap_a:.3e}, gap_b={gap_b:.3e}"
            )

        obj_a = outside_a + float(inside_a[idp_a, ilp_a])
        obj_b = outside_b + float(inside_b[idp_b, ilp_b])
        assert abs(obj_a - obj_b) <= 1e-8
