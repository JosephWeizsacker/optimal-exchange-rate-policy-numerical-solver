"""Diagnostics and targeted tests for value at the origin state."""

from __future__ import annotations

from pathlib import Path
import sys
import json

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.utils_load_run import load_run
from legacy.dp_saddle.model.parameters import Params
from legacy.dp_saddle.grids.grids import build_grids
from legacy.dp_saddle.model.transitions import tauchen_fixed_grid, build_joint_transition
from legacy.dp_saddle.numerics.saddle_solver import solve_saddle_single_state

from dpsaddlen.gridsn.stategridsn import build_state_grids
from dpsaddlen.gridsn.shocksn import build_shock_grids
from dpsaddlen.modeln.paramsn import ParamsN
from dpsaddlen.numericsn.precomputeinterpn import build_ze_precompute
from dpsaddlen.solversn.saddlenumpyn import solve_saddle_single_state_numpy
try:
    from dpsaddlen.solversn.saddlenumban import solve_saddle_single_state_numba
except Exception:  # pragma: no cover - optional dependency
    solve_saddle_single_state_numba = None


AXIS_ORDER = ("b", "d", "lam", "ze", "n", "q")
RUN_DIR = PROJECT_ROOT / "out" / "production_vfi_howard_strict" / "20260212T063505"


def _closest_index(grid: np.ndarray, target: float) -> int:
    return int(np.argmin(np.abs(grid - target)))


def _assert_zero_in_grid(grid: np.ndarray, name: str) -> None:
    if not np.any(np.isclose(grid, 0.0, atol=1e-12)):
        raise AssertionError(
            f"Expected 0.0 to be in grid '{name}', but it was not found. "
            f"Closest value is {grid[_closest_index(grid, 0.0)]:.6f}."
        )


def _build_joint_transition(grids, params: Params) -> np.ndarray:
    Pn = tauchen_fixed_grid(grids.n, rho=params.rho_n, sigma_eps=params.sigma_n)
    Pq = tauchen_fixed_grid(grids.q, rho=params.rho_q, sigma_eps=params.sigma_q)
    return build_joint_transition(Pn, Pq)


def _params_from_run(grids: dict) -> ParamsN:
    meta_path = RUN_DIR / "meta.json"
    params_kwargs = {}
    if meta_path.exists():
        meta = json.loads(meta_path.read_text())
        params_meta = meta.get("parameters", {})
        params_kwargs = {
            "beta": params_meta.get("beta", 0.99),
            "gamma": params_meta.get("gamma", 0.3),
            "omega": params_meta.get("omega", 100.0),
            "kappa": params_meta.get("kappa", 1e-3),
            "sigma_n": params_meta.get("sigma_n", 0.05),
            "sigma_q": params_meta.get("sigma_q", 0.05),
            "rho_n": params_meta.get("rho_n", 0.0),
            "rho_q": params_meta.get("rho_q", 0.0),
            "sig2_min": params_meta.get("sig2_min", 0.0),
            "sig2_max": params_meta.get("sig2_max", 0.005),
            "sig2_size": params_meta.get("sig2_size", 7),
        }

    params_kwargs.update({
        "b_min": float(np.min(grids["b"])),
        "b_max": float(np.max(grids["b"])),
        "b_size": int(grids["b"].size),
        "d_min": float(np.min(grids["d"])),
        "d_max": float(np.max(grids["d"])),
        "d_size": int(grids["d"].size),
        "lam_min": float(np.min(grids["lam"])),
        "lam_max": float(np.max(grids["lam"])),
        "lam_size": int(grids["lam"].size),
        "ze_min": float(np.min(grids["ze"])),
        "ze_max": float(np.max(grids["ze"])),
        "ze_size": int(grids["ze"].size),
        "n_size": int(grids["n"].size),
        "q_size": int(grids["q"].size),
    })

    return ParamsN(**params_kwargs)


def _solve_policy_at_state(
    V: np.ndarray,
    state_grids,
    shock_grids,
    params: ParamsN,
    precomp,
    idx_tuple: tuple,
) -> dict:
    if solve_saddle_single_state_numba is not None:
        res = solve_saddle_single_state_numba(
            V,
            state_grids,
            shock_grids,
            params,
            idx_tuple,
            precomp,
        )
    else:
        res = solve_saddle_single_state_numpy(
            V,
            state_grids,
            shock_grids,
            params,
            idx_tuple,
            precomp,
        )

    return {
        "ibprime": int(res.ibprime),
        "isig2": int(res.isig2),
        "idprime": int(res.idprime),
        "ilamprime": int(res.ilamprime),
    }


def test_origin_diagnostics() -> None:
    """Print origin diagnostics and flag baseline shifts if detected."""
    if not RUN_DIR.exists():
        pytest.skip(f"Run directory not found: {RUN_DIR}")

    data = load_run(str(RUN_DIR))
    V = data["V_final"]
    grids = data["grids"]

    indices = {name: _closest_index(grids[name], 0.0) for name in AXIS_ORDER}
    grid_vals = {name: float(grids[name][indices[name]]) for name in AXIS_ORDER}

    v_at_origin = float(V[
        indices["b"],
        indices["d"],
        indices["lam"],
        indices["ze"],
        indices["n"],
        indices["q"],
    ])

    v_min = float(np.min(V))
    v_max = float(np.max(V))

    print("Origin diagnostics:")
    print(f"  indices: {indices}")
    print(f"  grid values: {grid_vals}")
    print(f"  V(origin): {v_at_origin:.8f}")
    print(f"  V.min: {v_min:.8f}")
    print(f"  V.max: {v_max:.8f}")

    if v_min > 1e-3:
        raise AssertionError(
            "Value function seems shifted / baseline not normalized: "
            f"V.min={v_min:.6f} > 1e-3"
        )


def test_zero_state_representable() -> None:
    """Assert that 0.0 exists in grids where expected and report if not."""
    if not RUN_DIR.exists():
        pytest.skip(f"Run directory not found: {RUN_DIR}")

    data = load_run(str(RUN_DIR))
    grids = data["grids"]

    for name in ("b", "lam", "ze", "n", "q"):
        _assert_zero_in_grid(grids[name], name)

    if not np.any(np.isclose(grids["d"], 0.0, atol=1e-12)):
        nearest = float(grids["d"][_closest_index(grids["d"], 0.0)])
        raise AssertionError(
            f"d-grid does not include 0.0 (closest is {nearest:.6f}). "
            "A nonzero baseline may be expected at the origin."
        )


def test_policy_at_origin_and_next() -> None:
    """Report full policy tuple at origin and at the implied next state."""
    if not RUN_DIR.exists():
        pytest.skip(f"Run directory not found: {RUN_DIR}")

    data = load_run(str(RUN_DIR))
    grids = data["grids"]
    policies = data.get("policies") or {}

    indices = {name: _closest_index(grids[name], 0.0) for name in AXIS_ORDER}
    idx_origin = (
        indices["b"],
        indices["d"],
        indices["lam"],
        indices["ze"],
        indices["n"],
        indices["q"],
    )

    params = _params_from_run(grids)
    state_grids = build_state_grids(params)
    shock_grids = build_shock_grids(params)
    precomp = build_ze_precompute(state_grids, shock_grids, params)

    if policies:
        origin_policy = {
            "ibprime": int(policies["ibprime"][idx_origin]),
            "isig2": int(policies["isig2"][idx_origin]),
            "idprime": int(policies["idprime"][idx_origin]),
            "ilamprime": int(policies["ilamprime"][idx_origin]),
        }
    else:
        origin_policy = _solve_policy_at_state(
            data["V_final"],
            state_grids,
            shock_grids,
            params,
            precomp,
            idx_origin,
        )

    sig2_grid = state_grids.sig2

    origin_policy_values = {
        "bprime": float(state_grids.b[origin_policy["ibprime"]]),
        "sig2": float(sig2_grid[origin_policy["isig2"]]),
        "dprime": float(state_grids.d[origin_policy["idprime"]]),
        "lamprime": float(state_grids.lam[origin_policy["ilamprime"]]),
    }

    print("Origin policy tuple (indices):")
    print(f"  ibprime={origin_policy['ibprime']} isig2={origin_policy['isig2']} "
          f"idprime={origin_policy['idprime']} ilamprime={origin_policy['ilamprime']}")
    print("Origin policy tuple (values):")
    print(f"  bprime={origin_policy_values['bprime']:.6f} "
          f"sig2={origin_policy_values['sig2']:.6f} "
          f"dprime={origin_policy_values['dprime']:.6f} "
          f"lamprime={origin_policy_values['lamprime']:.6f}")

    # One-step-ahead endogenous next state
    b_next = origin_policy_values["bprime"]
    d_next = origin_policy_values["dprime"]
    lam_next = origin_policy_values["lamprime"]
    ze_next = (0.0 - params.beta * b_next) + params.omega * origin_policy_values["sig2"] * (0.0 - b_next)

    ib_next = _closest_index(state_grids.b, b_next)
    id_next = _closest_index(state_grids.d, d_next)
    ilam_next = _closest_index(state_grids.lam, lam_next)
    ize_next = _closest_index(state_grids.ze, ze_next)
    in0 = _closest_index(shock_grids.n, 0.0)
    iq0 = _closest_index(shock_grids.q, 0.0)

    next_idx = (ib_next, id_next, ilam_next, ize_next, in0, iq0)
    print("Next-state grid mapping:")
    print(f"  indices: {next_idx}")
    print("  grid values:")
    print(f"    b={state_grids.b[ib_next]:.6f} d={state_grids.d[id_next]:.6f} "
          f"lam={state_grids.lam[ilam_next]:.6f} ze={state_grids.ze[ize_next]:.6f} "
          f"n={shock_grids.n[in0]:.6f} q={shock_grids.q[iq0]:.6f}")

    if policies:
        next_policy = {
            "ibprime": int(policies["ibprime"][next_idx]),
            "isig2": int(policies["isig2"][next_idx]),
            "idprime": int(policies["idprime"][next_idx]),
            "ilamprime": int(policies["ilamprime"][next_idx]),
        }
    else:
        next_policy = _solve_policy_at_state(
            data["V_final"],
            state_grids,
            shock_grids,
            params,
            precomp,
            next_idx,
        )

    next_policy_values = {
        "bprime": float(state_grids.b[next_policy["ibprime"]]),
        "sig2": float(sig2_grid[next_policy["isig2"]]),
        "dprime": float(state_grids.d[next_policy["idprime"]]),
        "lamprime": float(state_grids.lam[next_policy["ilamprime"]]),
    }

    print("Next-state policy tuple (indices):")
    print(f"  ibprime={next_policy['ibprime']} isig2={next_policy['isig2']} "
          f"idprime={next_policy['idprime']} ilamprime={next_policy['ilamprime']}")
    print("Next-state policy tuple (values):")
    print(f"  bprime={next_policy_values['bprime']:.6f} "
          f"sig2={next_policy_values['sig2']:.6f} "
          f"dprime={next_policy_values['dprime']:.6f} "
          f"lamprime={next_policy_values['lamprime']:.6f}")


def test_sigma2_grid_constraints() -> None:
    """Print sigma2 grid min and whether zero is included."""
    if not RUN_DIR.exists():
        pytest.skip(f"Run directory not found: {RUN_DIR}")

    meta_path = RUN_DIR / "meta.json"
    params_kwargs = {}
    if meta_path.exists():
        meta = json.loads(meta_path.read_text())
        params_meta = meta.get("parameters", {})
        params_kwargs = {
            "beta": params_meta.get("beta", 0.99),
            "gamma": params_meta.get("gamma", 0.3),
            "omega": params_meta.get("omega", 100.0),
            "kappa": params_meta.get("kappa", 1e-3),
            "sigma_n": params_meta.get("sigma_n", 0.05),
            "sigma_q": params_meta.get("sigma_q", 0.05),
            "rho_n": params_meta.get("rho_n", 0.0),
            "rho_q": params_meta.get("rho_q", 0.0),
        }

    params = ParamsN(**params_kwargs)
    state_grids = build_state_grids(params)
    sig2_grid = state_grids.sig2

    sig2_min = float(np.min(sig2_grid))
    has_zero = bool(np.any(np.isclose(sig2_grid, 0.0, atol=1e-12)))

    print("Sigma2 grid diagnostics:")
    print(f"  sig2_min(grid): {sig2_min:.8f}")
    print(f"  zero_in_grid: {has_zero}")

    if meta_path.exists():
        meta = json.loads(meta_path.read_text())
        sig2_min_meta = meta.get("parameters", {}).get("sig2_min", None)
        sig2_max_meta = meta.get("parameters", {}).get("sig2_max", None)
        sig2_size_meta = meta.get("parameters", {}).get("sig2_size", None)
        print(f"  meta.sig2_min: {sig2_min_meta}")
        print(f"  meta.sig2_max: {sig2_max_meta}")
        print(f"  meta.sig2_size: {sig2_size_meta}")


def test_sigma2_floor_off_one_step() -> None:
    """Sigma2 floor off: expect sig2 near 0 and value near 0 at origin."""
    params = Params(
        b_min=-0.1,
        b_max=0.1,
        b_size=3,
        d_min=0.0,
        d_max=0.1,
        d_size=3,
        lam_min=-0.1,
        lam_max=0.1,
        lam_size=3,
        ze_min=-0.1,
        ze_max=0.1,
        ze_size=3,
        n_size=3,
        q_size=3,
        sig2_min=0.0,
        sig2_max=0.01,
        sig2_size=3,
        sigma_n=0.05,
        sigma_q=0.05,
        rho_n=0.0,
        rho_q=0.0,
    )

    grids = build_grids(params)
    P_joint = _build_joint_transition(grids, params)

    V = np.zeros((
        grids.b.size,
        grids.d.size,
        grids.lam.size,
        grids.ze.size,
        grids.n.size,
        grids.q.size,
    ))

    i_b = _closest_index(grids.b, 0.0)
    i_d = _closest_index(grids.d, 0.0)
    i_lam = _closest_index(grids.lam, 0.0)
    i_ze = _closest_index(grids.ze, 0.0)
    i_n = _closest_index(grids.n, 0.0)
    i_q = _closest_index(grids.q, 0.0)
    shock_idx = i_n * grids.q.size + i_q

    result, _ = solve_saddle_single_state(
        V=V,
        grids={
            "b": grids.b,
            "d": grids.d,
            "lam": grids.lam,
            "ze": grids.ze,
            "n": grids.n,
            "q": grids.q,
        },
        P_joint=P_joint,
        params=params,
        state_idx=(i_b, i_d, i_lam, i_ze),
        shock_idx=shock_idx,
        validate_ev=True,
    )

    assert abs(result.sig2) <= 1e-12, f"sig2 not near 0: {result.sig2}"
    assert abs(result.value_total) <= 1e-8, f"value not near 0: {result.value_total}"


def test_sigma2_min_zero_origin_optimal_zero() -> None:
    """If sig2_min==0 and grid includes 0, optimal sig2 at origin should be 0."""
    params = ParamsN(
        b_min=-0.1,
        b_max=0.1,
        b_size=3,
        d_min=0.0,
        d_max=0.1,
        d_size=3,
        lam_min=-0.1,
        lam_max=0.1,
        lam_size=3,
        ze_min=-0.1,
        ze_max=0.1,
        ze_size=3,
        n_size=3,
        q_size=3,
        sig2_min=0.0,
        sig2_max=0.01,
        sig2_size=3,
        sigma_n=0.05,
        sigma_q=0.05,
        rho_n=0.0,
        rho_q=0.0,
    )

    state_grids = build_state_grids(params)
    shock_grids = build_shock_grids(params)
    precomp = build_ze_precompute(state_grids, shock_grids, params)

    sig2_grid = state_grids.sig2
    assert np.any(np.isclose(sig2_grid, 0.0, atol=1e-12)), "sig2 grid missing 0.0"

    V = np.zeros((
        state_grids.b.size,
        state_grids.d.size,
        state_grids.lam.size,
        state_grids.ze.size,
        shock_grids.n.size,
        shock_grids.q.size,
    ))

    i_b = _closest_index(state_grids.b, 0.0)
    i_d = _closest_index(state_grids.d, 0.0)
    i_lam = _closest_index(state_grids.lam, 0.0)
    i_ze = _closest_index(state_grids.ze, 0.0)
    i_n = _closest_index(shock_grids.n, 0.0)
    i_q = _closest_index(shock_grids.q, 0.0)

    res = solve_saddle_single_state_numpy(
        V,
        state_grids,
        shock_grids,
        params,
        (i_b, i_d, i_lam, i_ze, i_n, i_q),
        precomp,
    )

    assert abs(res.sig2) <= 1e-12, f"sig2 not near 0: {res.sig2}"


def test_origin_sigma2_objectives_numba() -> None:
    """Evaluate per-sigma2 objectives at origin using numba solver inputs."""
    if not RUN_DIR.exists():
        pytest.skip(f"Run directory not found: {RUN_DIR}")
    if solve_saddle_single_state_numba is None:
        pytest.skip("numba solver not available")

    data = load_run(str(RUN_DIR))
    V = data["V_final"]
    grids = data["grids"]

    meta_path = RUN_DIR / "meta.json"
    params_kwargs = {}
    if meta_path.exists():
        meta = json.loads(meta_path.read_text())
        params_meta = meta.get("parameters", {})
        params_kwargs = {
            "beta": params_meta.get("beta", 0.99),
            "gamma": params_meta.get("gamma", 0.3),
            "omega": params_meta.get("omega", 100.0),
            "kappa": params_meta.get("kappa", 1e-3),
            "sigma_n": params_meta.get("sigma_n", 0.05),
            "sigma_q": params_meta.get("sigma_q", 0.05),
            "rho_n": params_meta.get("rho_n", 0.0),
            "rho_q": params_meta.get("rho_q", 0.0),
            "b_min": float(np.min(grids["b"])),
            "b_max": float(np.max(grids["b"])),
            "b_size": int(grids["b"].size),
            "d_min": float(np.min(grids["d"])),
            "d_max": float(np.max(grids["d"])),
            "d_size": int(grids["d"].size),
            "lam_min": float(np.min(grids["lam"])),
            "lam_max": float(np.max(grids["lam"])),
            "lam_size": int(grids["lam"].size),
            "ze_min": float(np.min(grids["ze"])),
            "ze_max": float(np.max(grids["ze"])),
            "ze_size": int(grids["ze"].size),
            "n_size": int(grids["n"].size),
            "q_size": int(grids["q"].size),
        }

    params = ParamsN(**params_kwargs)
    state_grids = build_state_grids(params)
    shock_grids = build_shock_grids(params)
    precomp = build_ze_precompute(state_grids, shock_grids, params)

    i_b = _closest_index(state_grids.b, 0.0)
    i_d = _closest_index(state_grids.d, 0.0)
    i_lam = _closest_index(state_grids.lam, 0.0)
    i_ze = _closest_index(state_grids.ze, 0.0)
    i_n = _closest_index(shock_grids.n, 0.0)
    i_q = _closest_index(shock_grids.q, 0.0)

    # Call the exact production solver (numba) to get the chosen policy
    res = solve_saddle_single_state_numba(
        V,
        state_grids,
        shock_grids,
        params,
        (i_b, i_d, i_lam, i_ze, i_n, i_q),
        precomp,
    )

    sig2_grid = np.asarray(state_grids.sig2, dtype=np.float64)

    # Compute per-sigma2 objective (min over bprime of max over dprime, lamprime)
    beta = float(params.beta)
    gamma = float(params.gamma)
    kappa = float(params.kappa)
    omega = float(params.omega)

    b = float(state_grids.b[i_b])
    d = float(state_grids.d[i_d])
    lam = float(state_grids.lam[i_lam])
    ze = float(state_grids.ze[i_ze])
    n_val = float(shock_grids.n[i_n])
    q_val = float(shock_grids.q[i_q])

    frac = d / (1.0 + d)
    outside = (1.0 - gamma) * frac * (ze * ze)

    P_row = np.asarray(shock_grids.Pjoint[i_n * shock_grids.q.size + i_q, :], dtype=np.float64)
    weights = P_row.reshape(shock_grids.n.size, shock_grids.q.size)

    per_sig2 = []

    for isig2, sig2 in enumerate(sig2_grid):
        best_outer = 1e300
        for ibp, bprime in enumerate(state_grids.b):
            x = b - beta * float(bprime)
            y = x - q_val
            const = (
                gamma * (x * x)
                + (1.0 - gamma) * frac * (y * y)
                - ((2.0 * (1.0 - gamma) * frac * ze) + lam) * x
            )

            ze_p = (b - beta * float(bprime)) + omega * float(sig2) * (n_val - float(bprime))
            ilo, w = precomp.lookup(i_b, i_n, ibp, isig2)

            best_inner = -1e300
            for idp, dprime in enumerate(state_grids.d):
                for ilp, lamprime in enumerate(state_grids.lam):
                    ev = 0.0
                    for n_next in range(shock_grids.n.size):
                        for q_next in range(shock_grids.q.size):
                            prob = weights[n_next, q_next]
                            if prob == 0.0:
                                continue
                            v_lo = V[ibp, idp, ilp, ilo, n_next, q_next]
                            v_hi = V[ibp, idp, ilp, ilo + 1, n_next, q_next]
                            v_interp = (1.0 - w) * v_lo + w * v_hi
                            ev += prob * v_interp

                    t3 = -beta * (1.0 - gamma) * float(dprime) * float(sig2) - (kappa * 0.5) * (
                        float(lamprime) * float(lamprime) + float(dprime) * float(dprime) - float(sig2) * float(sig2)
                    )
                    t4 = beta * float(lamprime) * float(ze_p)

                    inside = const + t3 + t4 + beta * ev
                    if not np.isfinite(inside):
                        raise AssertionError(f"Non-finite inside value for sig2={sig2}")
                    if inside > best_inner:
                        best_inner = inside

            if best_inner < best_outer:
                best_outer = best_inner

        total = outside + best_outer
        per_sig2.append(total)

    per_sig2 = np.asarray(per_sig2, dtype=np.float64)
    best_isig2 = int(np.argmin(per_sig2))

    print("Origin sigma2 objective diagnostics:")
    print(f"  sig2_grid[:3]: {sig2_grid[:3].tolist()}")
    print(f"  total(sig2=0): {per_sig2[0]:.8f}")
    if sig2_grid.size > 3:
        mid_idx = sig2_grid.size // 2
        print(f"  total(sig2={sig2_grid[mid_idx]:.6f}): {per_sig2[mid_idx]:.8f}")
    print(f"  chosen_isig2_by_objective: {best_isig2}")
    print(f"  chosen_sig2_by_objective: {sig2_grid[best_isig2]:.8f}")
    print(f"  chosen_isig2_by_solver: {res.isig2}")
    print(f"  chosen_sig2_by_solver: {res.sig2}")

    assert best_isig2 == int(res.isig2), "Objective argmin does not match solver choice"


def test_sigma2_floor_on_one_step() -> None:
    """Sigma2 floor on: value should increase as floor increases."""
    def run_with_floor(sig2_min: float) -> float:
        params = Params(
            b_min=-0.1,
            b_max=0.1,
            b_size=3,
            d_min=0.0,
            d_max=0.1,
            d_size=3,
            lam_min=-0.1,
            lam_max=0.1,
            lam_size=3,
            ze_min=-0.1,
            ze_max=0.1,
            ze_size=3,
            n_size=3,
            q_size=3,
            sig2_min=sig2_min,
            sig2_max=0.01,
            sig2_size=3,
            sigma_n=0.05,
            sigma_q=0.05,
            rho_n=0.0,
            rho_q=0.0,
        )

        grids = build_grids(params)
        P_joint = _build_joint_transition(grids, params)
        V = np.zeros((
            grids.b.size,
            grids.d.size,
            grids.lam.size,
            grids.ze.size,
            grids.n.size,
            grids.q.size,
        ))

        i_b = _closest_index(grids.b, 0.0)
        i_d = _closest_index(grids.d, 0.0)
        i_lam = _closest_index(grids.lam, 0.0)
        i_ze = _closest_index(grids.ze, 0.0)
        i_n = _closest_index(grids.n, 0.0)
        i_q = _closest_index(grids.q, 0.0)
        shock_idx = i_n * grids.q.size + i_q

        result, _ = solve_saddle_single_state(
            V=V,
            grids={
                "b": grids.b,
                "d": grids.d,
                "lam": grids.lam,
                "ze": grids.ze,
                "n": grids.n,
                "q": grids.q,
            },
            P_joint=P_joint,
            params=params,
            state_idx=(i_b, i_d, i_lam, i_ze),
            shock_idx=shock_idx,
            validate_ev=True,
        )
        return float(result.value_total)

    v_floor_1e6 = run_with_floor(1e-6)
    v_floor_1e8 = run_with_floor(1e-8)

    assert v_floor_1e6 >= v_floor_1e8 - 1e-12, (
        "Value did not decrease when lowering sig2_min. "
        f"v(1e-6)={v_floor_1e6}, v(1e-8)={v_floor_1e8}"
    )
    assert v_floor_1e6 > 0.0, f"Expected positive value with sig2_min=1e-6, got {v_floor_1e6}"


def test_slice_matches_manual() -> None:
    """Regression: app slice matches manual numpy slice."""
    if not RUN_DIR.exists():
        pytest.skip(f"Run directory not found: {RUN_DIR}")

    from tools.v_explorer_dash.app import compute_slice

    data = load_run(str(RUN_DIR))
    V = data["V_final"]
    grids = data["grids"]

    rng = np.random.default_rng(1234)
    x_axis = "lam"
    indices = {name: int(rng.integers(0, grids[name].size)) for name in AXIS_ORDER}

    # manual slice
    axis_idx = AXIS_ORDER.index(x_axis)
    slicer = [indices[name] for name in AXIS_ORDER]
    slicer[axis_idx] = slice(None)
    manual = V[tuple(slicer)]

    _, from_helper = compute_slice(V, grids, x_axis, indices)

    assert np.allclose(manual, from_helper), "Slice mismatch between helper and manual indexing"
