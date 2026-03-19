# Refactor Plan and Project Structure for Array-Based VFI
*(Legacy-Preserving, Test-First)*

---

## 1. Scope and Constraints

We start from a working legacy codebase and refactor for:

- clean separation of model vs numerics,
- array-first structure (NumPy), Numba-ready later,
- cheap precomputed interpolation weights,
- correctness enforced by equivalence tests against the legacy/reference path.

**Non-negotiable legacy constraint:** we keep shocks as separate axes `n` and `q` in the value
function because they enter the current-period value/payoff and also because we want direct
indexing over `(in, iq)`. We still use a joint transition matrix `Pjoint` for expectations.

---

## 2. Canonical Shapes and Shock Indexing

### 2.1 Value Function Layout (Keep Legacy)

We keep the legacy layout:

\[
V \in \mathbb{R}^{N_b \times N_d \times N_\lambda \times N_{ze} \times N_n \times N_q}
\]

implemented as:



V.shape == (Nb, Nd, Nlam, Nze, Nn, Nq)


### 2.2 Joint Transition Matrix with Separate Shock Axes

We keep:

\[
P_{joint} \in \mathbb{R}^{N_{shock} \times N_{shock}}, \quad N_{shock} = N_n N_q
\]

We define a deterministic mapping between `(in, iq)` and joint index `s`:



s = in · Nq + iq
(in, iq) = (⌊s/Nq⌋, s mod Nq)


**Usage rule:**

- Keep `V` stored and accessed as `(..., in, iq)`.
- When computing expectations, fetch the row `Pjoint[s, :]` where `s` corresponds to current `(in, iq)`.
- Interpret the next-state weights over `(in′, iq′)` by reshaping the vector of length `NnNq` into a `(Nn, Nq)` matrix.

---

## 3. Design Principles for Numba-Ready Arrays

- No dict lookups in hot loops. Use dataclasses (or NamedTuples) holding only NumPy arrays and scalars.
- Stable axis order. Never “sometimes treat shocks as joint” and sometimes separate: store `V` as `(..., Nn, Nq)` always.
- Contiguity. Allocate arrays as C-contiguous and keep dtypes stable (start with `float64`).
- Policy as indices. Store argmin/argmax indices, not floating values.
- Reference path defines semantics. Fast paths must match reference on tiny grids.

---

## 4. Legacy-Preserving Namespace Strategy

You already have a working package `src/dp_saddle`. Keep it intact. Add a new parallel
“refactor” namespace to develop step-by-step without breaking baseline.

### 4.1 Recommended Layout



src/
dpsaddle/ # legacy baseline (unchanged)
grids/
model/
numerics/
solvers/
...

dpsaddlen/ # new / refactor namespace ("n" for new)
modeln/
paramsn.py
primitivesn.py

gridsn/
  stategridsn.py
  shocksn.py

numericsn/
  precomputeinterpn.py
  expectationsn.py
  validaten.py

solversn/
  saddlerefn.py
  saddlenumpyrefn.py
  saddlenumpyn.py
  saddlenumban.py   # later
  vfi_numba.py
  vfin.py

diagnosticsn/
  plotsn.py
  ion.py
  profilingn.py


tests/
legacy/ # tests exercising dpsaddle (baseline)
new/ # tests exercising dpsaddlen (refactor)

scripts/
runtinygridsmoketest.py # legacy
vfismoketestprofile.py # legacy
runtinygridsmoketestn.py # new
vfismoketestprofilen.py # new
profile_vfi_numba.py # new


**Rule:** the new package must be runnable end-to-end on tiny grids at every stage, but it
may lag performance until correctness is verified.

---

## 5. Module Responsibilities (New Namespace)

### `modeln/paramsn.py`

Defines `ParamsN` and `SolverConfigN`. Stores boundaries and sizes (for canonical and coarse
grids) and derived scalars used frequently.

### `modeln/primitivesn.py`

All economics lives here:

- current-period payoff pieces that depend on `(n, q)`,
- any constraints/feasibility checks,
- law of motion for `z′e` given controls and current shocks.

### `gridsn/stategridsn.py`

Builds deterministic grids: `b, d, λ, ze, σ²` with canonical boundaries and coarse versions for tests.

### `gridsn/shocksn.py`

Builds:

- `n` grid, `Pn` and `q` grid, `Pq` (e.g. Tauchen fixed grid),
- `Pjoint` (Kronecker if independent, otherwise generic builder),
- mapping utilities shock → joint `(in, iq)` and joint → shock `(s)`.

### `numericsn/precomputeinterpn.py`

(one file for interpolation & precompute)

This file contains all interpolation and weight precompute logic:

- scalar `ze` bracketing: `ze_weights(ze_grid, ze_prime) → (ilo, w)`,
- builder for arrays of weights for `z′e`: `ilo[...]`, `w[...]` with shapes matching the choice dependence of `z′e`,
- optional precomputed grid-only tables (e.g. `d/(1+d)`, squares) for speed.

### `numericsn/expectationsn.py`

Vectorized expectation computations that:

- take current `(in, iq)` to locate the correct row of `Pjoint`,
- reshape that row to `(Nn, Nq)` weights,
- use precomputed `(ilo, w)` for `z′e` interpolation,
- return an EV array that varies with candidate indices where `V` varies.

### `solversn/saddlerefn.py`

Slow, literal single-state saddle solver. Defines correctness. Allowed to use explicit Python loops.

### `solversn/saddlenumpyn.py`

Brute-force candidates (no monotonicity assumptions), but uses array operations inside candidate
evaluation wherever safe (e.g. compute payoff and EV as tables over `(d′, λ′)`).

### `solversn/saddlenumpyrefn.py`

Baseline NumPy implementation used as a performance/correctness reference before optimizations.

### `solversn/vfin.py`

VFI driver that:

- loops over all state indices `(ib, id, iλ, ize, in, iq)`,
- calls a single-state solver (ref or numpy or later numba),
- updates `V` and checks convergence,
- optionally stores policy indices via `return policies`.

---

## 6. Policies and Storage

Store policy functions as indices with the same shape as `V`:



ibpstar.shape == (Nb, Nd, Nlam, Nze, Nn, Nq)
idpstar.shape == (Nb, Nd, Nlam, Nze, Nn, Nq)
ilampstar.shape == (Nb, Nd, Nlam, Nze, Nn, Nq)
isig2star.shape == (Nb, Nd, Nlam, Nze, Nn, Nq)


Convert indices to grid values only in diagnostics.

---

## 7. Testing Strategy (Make Refactors Safe)

### 7.1 Test Types

1. **Shape/axis tests** (`test_shapesn.py`): verify `V` is `(Nb, Nd, Nlam, Nze, Nn, Nq)` and arrays are contiguous.
2. **Interpolation tests** (`test_interpn.py`): endpoint clipping and exactness at grid points for `ze_weights`.
3. **Shock mapping tests** (`test_shock_indexingn.py`):  
   `joint_to_shock(shock_to_joint(in,iq)) == (in,iq)`.
4. **Pjoint ordering tests** (`test_pjoint_orderingn.py`): random samples verify
  `Pjoint[s,t] == Pn[i_n,j_n]*Pq[i_q,j_q]` for the joint indexing.
4. **Expectation correctness tests** (`test_expectationsn.py`): compare EV computed via `Pjoint` row reshaped to `(Nn, Nq)` against an explicit double sum over `(n′, q′)`.
5. **Saddle equivalence tests** (`test_saddle_equivalencen.py`): `saddlenumpyn` matches `saddlerefn` on tiny grids.
6. **NumPy speed/accuracy tests** (`test_saddlenumpy_speed.py`): compare optimized vs baseline NumPy solver.
6. **Legacy vs new (optional):** for identical tiny-grid configs, compare one-iteration Bellman updates between `dpsaddle` and `dpsaddlen`.

### 7.2 Determinism and Tie-Breaking

Define consistent tie-breaking (e.g. first occurrence from `argmax/argmin`) across solvers to make
equivalence tests stable.

Allow policy mismatches only when optimal gaps are within a small tolerance (near-ties), while still
requiring value-function equality.

---

## 8. Step-by-Step Refactor Plan (Keep Baseline Working)

### 8.1 Stage 0: Freeze Legacy

- Do not modify `src/dpsaddle`.
- Add/keep a tiny-grid smoketest and snapshot outputs (including single-state saddle outputs) for regression checks.

### 8.2 Stage 1: New Namespace Skeleton

- Create `dpsaddlen` package with containers and validation.
- Implement grids and shocks builders to match legacy boundaries and shapes.
- Ensure you can allocate `V0` with legacy shape.

### 8.3 Stage 2: Reference Single-State Solver in New Namespace

- Implement `saddlerefn` literally.
- Validate it against internal identities (finite outputs, expected dependence on `(n, q)`).
- Add initial equivalence tests within `dpsaddlen`.

### 8.4 Stage 3: Consolidate Interpolation & Precompute

- Implement `precomputeinterpn.py` and unit tests.
- Switch `saddlerefn` (optionally) to use precomputed weights behind a flag; ensure it
  remains identical to the non-precomputed path.

### 8.5 Stage 4: Vectorized Expectations and NumPy Solver

- Implement `expectationsn.py` to use `Pjoint` with reshaped weights over `(n′, q′)`.
- Implement `saddlenumpyn` to brute-force candidates but evaluate inner tables with array ops.
- Enforce `saddlenumpyn == saddlerefn` on tiny grids.

### 8.6 Stage 5: Numba (Only After Passing Tests)

- Add `saddlenumban.py` mirroring `saddlenumpyn` semantics.
- Require equivalence against `saddlerefn` on tiny grids.
- **Validation suite**: Run comprehensive pre-production tests before large-grid runs:
  - Medium-grid one-iteration equivalence (max diff < 1e-12, zero policy mismatches)
  - Numba determinism (repeated calls yield identical outputs)
  - Degenerate transitions (single future state, EV collapse)
  - Ze-interpolation boundary handling (extreme omega, out-of-bounds safety)
- See `tests/new/test_vfi_numba_validation.py` and `VFI_NUMBA_VALIDATION_README.md`.

---

## 9. Interface Summary (Suggested Signatures)

### `gridsn/shocksn.py`

```python
def shock_to_joint(in: int, iq: int, Nq: int) -> int: ...
def joint_to_shock(s: int, Nq: int) -> tuple[int, int]: ...

numericsn/precomputeinterpn.py
def ze_weights(
    ze_grid: np.ndarray,
    ze_prime: float
) -> tuple[int, float]: ...

def build_precomputed(...) -> PrecompN: ...

numericsn/expectationsn.py
def ev_zeprimetable(
    V: np.ndarray,        # (Nb, Nd, Nlam, Nze, Nn, Nq)
    Pjoint: np.ndarray,   # (Nshock, Nshock)
    in: int,
    iq: int,
    jb: int,
    ilo: int,
    w: float
) -> np.ndarray:          # (Nd, Nlam)
    ...

solversn/saddlerefn.py and saddlenumpyn.py
def solvesaddlesinglestaten(
    V: np.ndarray,
    gridsn,
    shocksn,
    precompn,
    paramsn,
    idxstate: tuple[int, int, int, int, int, int],  # (ib, id, ilam, ize, in, iq)
    confign
) -> tuple[float, tuple[int, int, int, int]]:
    ...

10. Conclusion

This structure keeps the legacy baseline intact while enabling a new, test-first, array-oriented
refactor in a parallel namespace. Shocks n and q remain separate in storage and indexing, while
Pjoint is used purely as the expectation operator via a stable mapping between (in, iq) and joint
index s.


---

If you’d like, I can next export this as a `.md` file for direct download.
