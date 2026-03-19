# Numerical Solver: Optimal Exchange Rate Policy (Itskhoki & Mukhin)

A high-performance Python solver for the recursive saddle-point Bellman equation arising from the
optimal exchange rate policy model of Itskhoki & Mukhin. The model is set in a small open economy
with nominal rigidities and segmented financial markets and features a six-dimensional state space,
a non-standard saddle-point equilibrium structure, and an endogenous law of motion for expectations
that requires interpolation at every step of the iteration.

> **Theoretical foundation:** Itskhoki, O. and Mukhin, D. (2023). "Optimal Exchange Rate Policy."
> Working paper, UCLA / LSE. See also Mukhin, D. (2025). "Recursive Approach" (companion Bellman
> derivation note).

---

## Economic Model

The model studies the optimal use of **monetary policy and FX interventions** by a central bank in a
small open economy. Two frictions drive a wedge between the laissez-faire and efficient allocations:

1. **Nominal rigidities** in the non-tradable sector — creating an output gap that monetary policy
   can close through expenditure switching via the exchange rate.
2. **Segmented financial markets** (limits to arbitrage by risk-averse intermediaries) — generating
   endogenous UIP deviations and a risk-sharing wedge that FX interventions can offset.

The policymaker minimizes a welfare loss function over the output gap, inflation, and the risk-sharing
wedge, using two instruments: the domestic interest rate and FX interventions. The interaction between
these frictions gives rise to a **managed float / crawling peg** as the constrained-optimal regime,
consistent with the "fear of floating" observed across emerging markets.

The policy problem admits a linear-quadratic representation whose recursive Bellman equation has a
**saddle-point structure**: the planner simultaneously minimizes over borrowing and exchange rate
variance and maximizes over dual (Lagrange multiplier) variables tied to forward-looking constraints.

---

## Bellman Equation

The value function $V$ is defined over a **six-dimensional state space**:

$$V(b,\, d,\, \lambda,\, z_e;\; n,\, \tilde{q})$$

| Variable | Interpretation | Type |
|---|---|---|
| $b$ | Net foreign assets $b^*_{t-1}$ | Endogenous state |
| $d = \delta/(1-\delta)$ | Transformed FX intervention intensity from $t{-}1$ | Endogenous state |
| $\lambda$ | Lagrange multiplier on forward-looking expectations constraint | Endogenous state |
| $z_e$ | Lagged expectations of risk wedge: $\mathbb{E}_{t-1}[z_t]$ | Endogenous state |
| $n$ | Currency market liquidity/noise shock | Exogenous AR(1) |
| $\tilde{q}$ | Natural real exchange rate shock | Exogenous AR(1) |

The recursive equation is:

$$\begin{aligned} V(b,d,\lambda,z_e; n,\tilde{q}) &= (1-\gamma)\tfrac{d}{1+d}(z_e)^2 \\ &\quad+ \min_{\sigma^2 \ge 0,\; b'}\; \max_{d',\;\lambda'} \Bigg( \gamma(b-\beta b')^2 + (1-\gamma)\tfrac{d}{1+d}(b-\beta b'-\tilde{q})^2 \\ &\qquad - \Big[2(1-\gamma)\tfrac{d}{1+d}z_e + \lambda\Big](b-\beta b') \\ &\qquad - \beta(1-\gamma)d'\sigma^2 - \tfrac{\kappa}{2}\Big[(\lambda')^2 + (d')^2 - \sigma^4\Big] \\ &\qquad + \beta\lambda'\underbrace{\big[(b-\beta b') + \omega\sigma^2(n - b')\big]}_{z_e'} \\ &\qquad + \beta\,\mathbb{E}\big[V(b',d',\lambda', z_e';\; n',\tilde{q}')\big] \Bigg) \end{aligned}$$

The minimizing agent controls **borrowing** ($b'$) and **exchange rate variance** ($\sigma^2$); the
**policy intensity** ($d'$) and **Lagrange multiplier** ($\lambda'$) are determined by the forward-looking constraints following the Marcet–Marimon recursive multiplier approach.
Shocks are discretized as independent AR(1) processes via Tauchen's method and combined into a joint
Markov chain with $N_n \times N_q$ states.

A key numerical challenge is that the next-period expectation state

$$z_e' = (b - \beta b') + \omega\sigma^2(n - b')$$

is **continuously valued and generically off-grid**, requiring linear interpolation at every
inner evaluation of the continuation value.

For the full derivation see [docs/Bellman_short (2).pdf](<docs/Bellman_short (2).pdf>).

---

## Quick Start

```bash
# 1. Clone and set up
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

# 2. Verify the solver (runs in ~30 seconds)
pytest tests/new/ -x -q

# 3. Tiny-grid smoke test — full solve pipeline end-to-end (~5 seconds)
python scripts/runtinygridsmoketestn.py

# 4. Full production solve (outputs saved under out/)
python scripts/run_full_vfi_howard.py
```

---

## Interactive Explorer

Converged value and policy functions can be explored interactively in a browser-based Dash app
that loads saved run artifacts and provides 1D slicing along any of the six state dimensions.

```bash
# Launch the explorer (defaults to the most recent run under out/)
pip install dash plotly          # if not already installed
python tools/v_explorer_dash/app.py
# → Open http://127.0.0.1:8050
```

**What you can explore:**

- **Value tab** — $V(b, d, \lambda, z_e; n, \tilde{q})$ sliced along any axis, with all other
  dimensions fixed via compact dropdowns. Toggle "Fix shocks at median" to hold $(n, q)$ at their
  median values while varying the endogenous state.
- **Policies tab** — optimal policy functions $b'$, $\sigma^2$, $d'$, $\lambda'$ mapped back to
  economic values via the grid arrays.

**Shareable bundle** — the app can be packaged into a self-contained zip that runs with two
commands, without requiring the full repository:

```bash
python tools/v_explorer_dash/make_bundle.py \
    --run_dir out/production_vfi_howard_strict/<timestamp> \
    --out vfi_explorer.zip
# Recipient runs: pip install -r requirements.txt && python app.py
```

---

## Computational Challenge

### Grid sizes (production run)

| Dimension | Grid size | Range |
|---|---|---|
| $b$ (net foreign assets) | $N_b = 11$ | $[-1,\; 1]$ |
| $d$ (policy transform) | $N_d = 11$ | $[0,\; 0.3]$ |
| $\lambda$ (multiplier) | $N_\lambda = 11$ | $[-0.75,\; 0.75]$ |
| $z_e$ (expectations) | $N_{z_e} = 7$ | $[-0.2,\; 0.2]$ |
| $n$ (liquidity shock) | $N_n = 7$ | Tauchen |
| $\tilde{q}$ (RER shock) | $N_q = 7$ | Tauchen |
| $\sigma^2$ (control grid) | $N_{\sigma} = 7$ | $[0,\; 0.005]$ |

**Total state space:** $11^3 \times 7^3 = 456{,}533$ states.

Grid sizes are deliberately moderate: the six-dimensional state space means that doubling resolution
in each dimension increases the state count by a factor of $2^6 = 64$, making fine grids
computationally prohibitive without further approximation. The current resolution is chosen to balance
tractability against policy function accuracy; grid sensitivity can be assessed by adjusting the
`*_size` parameters in `ParamsN`.

At each state, the brute-force saddle solver evaluates:
- **77 outer combinations** $(b', \sigma^2)$: each requires an expectation sum over all $7 \times 7 = 49$
  joint shock states, with $z_e'$ interpolation
- **121 inner combinations** $(d', \lambda')$: nested inside each outer loop

This yields roughly **4.25 billion** elementary operations per VFI iteration. A naive Python
implementation is completely infeasible; even a vectorized NumPy implementation requires aggressive
optimization to converge in reasonable time.

### Optimizations implemented

Three layers of optimization were necessary to make production runs tractable:

1. **Numba JIT compilation** — the inner saddle-point min-max loop is compiled to machine code via
   `@njit(parallel=True)`, providing a big speedup over vectorized NumPy for the per-state solve.

2. **Howard policy improvement** — alternates between:
   - *Policy improvement*: one full Bellman update (expensive saddle-point solve at every state)
   - *Policy evaluation*: multiple cheap sweeps holding policies fixed and only updating $V$

   With a dynamic schedule (more evaluation steps as convergence progresses), this yields even fewer
   fewer total Bellman solves. See [docs/algorithm_notes.md](docs/algorithm_notes.md).

3. **Precomputed interpolation weights** — the $z_e'$ bracket indices and linear weights are computed
   once for all $(i_b, i_s, j_b, j_\sigma)$ combinations and stored in a lookup table, eliminating
   redundant `searchsorted` calls inside the hot loop.

Together these reduce wall-clock time by a few orders of magnitude relative to the baseline.

---


## Exploring Results

Converged value and policy functions are best explored interactively. After running the solver,
launch the explorer and inspect slices along any of the six state dimensions:

```bash
python tools/v_explorer_dash/app.py
# → Open http://127.0.0.1:8050
```

The **Value tab** shows $V$ sliced along a chosen axis with all other dimensions fixed via dropdowns.
The **Policies tab** shows the optimal $b'$, $\sigma^2$, $d'$, $\lambda'$ as functions of any state
variable.

A pre-packaged run is included under `tools/v_explorer_dash/run/` and loads automatically on startup,
so the explorer works immediately without running the full solver first.

---

## Project Structure

```
src/
  dpsaddlen/               # Main solver package
    modeln/                 # Parameters, model primitives, transition matrices
    gridsn/                 # State and shock grid construction (Tauchen)
    numericsn/              # Interpolation, expectation computation, validation
    solversn/               # Saddle solvers (ref, numpy, numba) + VFI drivers
  legacy/                   # Original reference implementation (preserved for validation)
    dp_saddle/              # Legacy package
    tests/                  # Legacy correctness tests (EV index bug, shock handling)

scripts/                    # Production and profiling scripts
  run_full_vfi_howard.py    # Production run: Howard + Numba  [--strict flag]
  run_full_vfi_numba.py     # Production run: plain Numba VFI
  utils_load_run.py         # Artifact loader (shared with explorer)
  profile_*.py              # Profiling scripts for solver variants

tests/new/                  # Test suite for refactored solvers
docs/                       # Mathematical derivations and algorithm notes
tools/v_explorer_dash/      # Interactive Dash explorer + bundle packager
out/                        # Timestamped run outputs (value functions, policies, plots)
```

---

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

To use the interactive explorer, also install:
```bash
pip install dash plotly
```

---

## Production Runs

```bash
# Recommended: Howard acceleration + Numba (fastest)
python scripts/run_full_vfi_howard.py

# Conservative: tighter Howard schedule
python scripts/run_full_vfi_howard.py --strict

# Alternative: plain Numba VFI without Howard acceleration
python scripts/run_full_vfi_numba.py
```

Each run produces a timestamped directory under `out/` containing:
- `V_final.npy` — converged value function `(Nb, Nd, Nlam, Nze, Nn, Nq)`
- `policy_*.npy` — optimal policy index arrays (int32)
- `grid_*.npy` — grid arrays for each dimension
- `meta.json` — run metadata (parameters, runtime, convergence info)
- `grids.json` — axis ordering and ranges
- `plots/` — convergence plot and policy slice figures
- `csv/` — human-readable CSV slices of value and policy functions

### Programmatic usage

```python
import numpy as np
from dpsaddlen.modeln.paramsn import ParamsN
from dpsaddlen.gridsn.stategridsn import build_state_grids
from dpsaddlen.gridsn.shocksn import build_shock_grids
from dpsaddlen.numericsn.precomputeinterpn import build_ze_precompute
from dpsaddlen.solversn.vfi_n_howard import vfi_n_howard

params = ParamsN(
    b_size=11, d_size=11, lam_size=11,
    ze_size=7, n_size=7, q_size=7, sig2_size=7,
    beta=0.99, gamma=0.3, omega=100.0, kappa=1e-3,
    sigma_n=0.05, sigma_q=0.05, rho_n=0.9, rho_q=0.9,
)
state_grids = build_state_grids(params)
shock_grids = build_shock_grids(params)
precomp = build_ze_precompute(state_grids, shock_grids, params)

V0 = np.zeros((
    params.b_size, params.d_size, params.lam_size,
    params.ze_size, params.n_size, params.q_size,
), dtype=np.float64)

V_final, policies_idx, history = vfi_n_howard(
    V0, state_grids, shock_grids, params,
    max_iter=200, tol=1e-6,
    solver="numba", precomp=precomp,
    howard_steps=10, howard_dynamic=True,
    return_history=True,
)
```

---

## Solver Variants

| Solver | Script | Speed | Description |
|--------|--------|-------|-------------|
| Howard + Numba | `run_full_vfi_howard.py` | Fastest | JIT-compiled saddle solve + policy evaluation sweeps |
| Howard + Numba (strict) | `run_full_vfi_howard.py --strict` | Fast | Tighter convergence thresholds |
| Plain Numba VFI | `run_full_vfi_numba.py` | Moderate | JIT-compiled saddle solve, no Howard acceleration |
| NumPy VFI | `vfi_n(solver="numpy")` | Slow | Vectorized NumPy, no JIT |
| Reference VFI | `vfi_n(solver="ref")` | Slowest | Pure Python loops (correctness baseline) |

---

## Data Shapes

| Object | Shape | Dtype |
|---|---|---|
| Value function $V$ | `(Nb, Nd, Nlam, Nze, Nn, Nq)` | float64 |
| Joint shock transition $\Pi$ | `(Nn·Nq, Nn·Nq)` | float64 |
| Policy index arrays | `(Nb, Nd, Nlam, Nze, Nn, Nq)` × 4 | int32 |
| Precomputed $z_e'$ brackets | `(Nb, Nn·Nq, Nb, Nsig2)` | int32 + float64 |

---

## Documentation

- [Bellman equation setup](<docs/Bellman_short (2).pdf>) — full mathematical formulation of the saddle-point problem
- [Algorithm implementation notes](docs/algorithm_notes.md) — grid construction, expectation computation, indexing conventions

---

## Legacy Code

The original scalar-loop implementation is preserved under `src/legacy/` as a correctness reference.
Legacy tests document two critical bug fixes (EV index bug, shock handling) validated against the
refactored solver.
