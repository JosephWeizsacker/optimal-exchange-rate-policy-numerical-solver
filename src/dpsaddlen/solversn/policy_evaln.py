"""Policy evaluation step for Howard policy iteration (NumPy)."""

from __future__ import annotations

import numpy as np

from dpsaddlen.gridsn.stategridsn import StateGridsN
from dpsaddlen.gridsn.shocksn import ShockGridsN, shock_to_joint
from dpsaddlen.modeln.paramsn import ParamsN
from dpsaddlen.numericsn.expectationsn import ev_zeprimetable_weights
from dpsaddlen.numericsn.precomputeinterpn import ZePrecompute
from dpsaddlen.numericsn.validaten import validate_shapes
from dpsaddlen.solversn.policiesn import PolicyIdxN

try:
    from numba import njit
except Exception:  # pragma: no cover - optional dependency
    njit = None


def policy_eval_step_numpy(
    V: np.ndarray,
    state_grids: StateGridsN,
    shock_grids: ShockGridsN,
    params: ParamsN,
    policies_idx: PolicyIdxN,
    precomp: ZePrecompute,
) -> np.ndarray:
    """Compute one policy evaluation sweep holding policies fixed."""
    validate_shapes(V, state_grids, shock_grids)

    V = np.asarray(V, dtype=np.float64)
    V_new = np.zeros_like(V)

    Nb, Nd, Nlam, Nze, Nn, Nq = V.shape

    beta = float(params.beta)
    gamma = float(params.gamma)
    kappa = float(params.kappa)

    for ib in range(Nb):
        b = float(state_grids.b[ib])
        for idd in range(Nd):
            d = float(state_grids.d[idd])
            frac = d / (1.0 + d)
            for ilam in range(Nlam):
                lam = float(state_grids.lam[ilam])
                for ize in range(Nze):
                    ze = float(state_grids.ze[ize])
                    outside = (1.0 - gamma) * frac * (ze * ze)
                    for i_n in range(Nn):
                        n_val = float(shock_grids.n[i_n])
                        for i_q in range(Nq):
                            q = float(shock_grids.q[i_q])
                            idx = (ib, idd, ilam, ize, i_n, i_q)

                            ibp = int(policies_idx.ibp[idx])
                            isig2 = int(policies_idx.isig2[idx])
                            idp = int(policies_idx.idp[idx])
                            ilp = int(policies_idx.ilp[idx])

                            bprime = float(state_grids.b[ibp])
                            sig2 = float(state_grids.sig2[isig2])
                            dprime = float(state_grids.d[idp])
                            lamprime = float(state_grids.lam[ilp])

                            x = b - beta * bprime
                            y = x - q
                            const = (
                                gamma * (x * x)
                                + (1.0 - gamma) * frac * (y * y)
                                - ((2.0 * (1.0 - gamma) * frac * ze) + lam) * x
                            )

                            ze_p = (b - beta * bprime) + params.omega * sig2 * (n_val - bprime)
                            ilo, w = precomp.lookup(ib, i_n, ibp, isig2)

                            shock_idx = shock_to_joint(i_n, i_q, Nq)
                            P_row = np.asarray(shock_grids.Pjoint[shock_idx, :], dtype=np.float64)
                            weights = P_row.reshape(Nn, Nq)

                            EV_table = ev_zeprimetable_weights(V, weights, ibp, int(ilo), float(w))
                            ev = float(EV_table[idp, ilp])

                            t3 = -beta * (1.0 - gamma) * dprime * sig2 - (kappa * 0.5) * (
                                lamprime * lamprime + dprime * dprime - sig2 * sig2
                            )
                            t4 = beta * lamprime * ze_p

                            inside = const + t3 + t4 + beta * ev
                            V_new[idx] = outside + inside

    return V_new


if njit is not None:

    @njit(cache=True)
    def _policy_eval_numba(
        V: np.ndarray,
        b_grid: np.ndarray,
        d_grid: np.ndarray,
        lam_grid: np.ndarray,
        ze_grid: np.ndarray,
        n_grid: np.ndarray,
        q_grid: np.ndarray,
        sig2_grid: np.ndarray,
        Pjoint: np.ndarray,
        ilo_table: np.ndarray,
        w_table: np.ndarray,
        ibp: np.ndarray,
        isig2: np.ndarray,
        idp: np.ndarray,
        ilp: np.ndarray,
        beta: float,
        gamma: float,
        kappa: float,
        omega: float,
    ) -> np.ndarray:
        V_new = np.zeros_like(V)
        Nb, Nd, Nlam, Nze, Nn, Nq = V.shape

        for ib in range(Nb):
            b = b_grid[ib]
            for idd in range(Nd):
                d = d_grid[idd]
                frac = d / (1.0 + d)
                for ilam in range(Nlam):
                    lam = lam_grid[ilam]
                    for ize in range(Nze):
                        ze = ze_grid[ize]
                        outside = (1.0 - gamma) * frac * (ze * ze)
                        for i_n in range(Nn):
                            n_val = n_grid[i_n]
                            for i_q in range(Nq):
                                q = q_grid[i_q]
                                shock_idx = i_n * Nq + i_q

                                ibp_idx = ibp[ib, idd, ilam, ize, i_n, i_q]
                                isig2_idx = isig2[ib, idd, ilam, ize, i_n, i_q]
                                idp_idx = idp[ib, idd, ilam, ize, i_n, i_q]
                                ilp_idx = ilp[ib, idd, ilam, ize, i_n, i_q]

                                bprime = b_grid[ibp_idx]
                                sig2 = sig2_grid[isig2_idx]
                                dprime = d_grid[idp_idx]
                                lamprime = lam_grid[ilp_idx]

                                x = b - beta * bprime
                                y = x - q
                                const = (
                                    gamma * (x * x)
                                    + (1.0 - gamma) * frac * (y * y)
                                    - ((2.0 * (1.0 - gamma) * frac * ze) + lam) * x
                                )

                                ze_p = (b - beta * bprime) + omega * sig2 * (n_val - bprime)
                                ilo = ilo_table[ib, i_n, ibp_idx, isig2_idx]
                                w = w_table[ib, i_n, ibp_idx, isig2_idx]

                                ev = 0.0
                                row = Pjoint[shock_idx]
                                for n_next in range(Nn):
                                    for q_next in range(Nq):
                                        prob = row[n_next * Nq + q_next]
                                        if prob == 0.0:
                                            continue
                                        v_lo = V[ibp_idx, idp_idx, ilp_idx, ilo, n_next, q_next]
                                        v_hi = V[ibp_idx, idp_idx, ilp_idx, ilo + 1, n_next, q_next]
                                        v_interp = (1.0 - w) * v_lo + w * v_hi
                                        ev += prob * v_interp

                                t3 = -beta * (1.0 - gamma) * dprime * sig2 - (kappa * 0.5) * (
                                    lamprime * lamprime + dprime * dprime - sig2 * sig2
                                )
                                t4 = beta * lamprime * ze_p

                                inside = const + t3 + t4 + beta * ev
                                V_new[ib, idd, ilam, ize, i_n, i_q] = outside + inside

        return V_new


def policy_eval_step_numba(
    V: np.ndarray,
    state_grids: StateGridsN,
    shock_grids: ShockGridsN,
    params: ParamsN,
    policies_idx: PolicyIdxN,
    precomp: ZePrecompute,
) -> np.ndarray:
    """Compute one policy evaluation sweep holding policies fixed (Numba)."""
    if njit is None:
        raise ImportError("numba is not installed; install it to use policy_eval_step_numba")

    validate_shapes(V, state_grids, shock_grids)
    V = np.asarray(V, dtype=np.float64)

    return _policy_eval_numba(
        V,
        state_grids.b,
        state_grids.d,
        state_grids.lam,
        state_grids.ze,
        shock_grids.n,
        shock_grids.q,
        state_grids.sig2,
        shock_grids.Pjoint,
        precomp.ilo,
        precomp.w,
        policies_idx.ibp,
        policies_idx.isig2,
        policies_idx.idp,
        policies_idx.ilp,
        float(params.beta),
        float(params.gamma),
        float(params.kappa),
        float(params.omega),
    )
