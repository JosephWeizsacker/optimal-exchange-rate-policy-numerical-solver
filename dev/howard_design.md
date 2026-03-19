# Plan: Howard Policy Improvement (HPI) for Numba VFI (Phased)

This plan implements Howard Policy Improvement in the refactor namespace
without breaking the existing solver, and adds tests at each phase.

Key idea:
- Keep the expensive *policy improvement* step (saddle min-max) as-is.
- Add a cheap *policy evaluation* step that iterates on V holding policies fixed.
- Policies must be stored as **array indices** (not dict-of-dicts) so evaluation can be fast
  and Numba-compatible.

---

## Why Numba works today even with dict policies

Current setup:
- `solve_saddle_single_state_numba(...)` runs inside Numba and returns a small result object.
- The outer VFI loop is Python, and it stores results into `policies[idx] = {...}`.
- Numba never sees the `policies` dict. Therefore, it's fine.

Howard requires many repeated policy-evaluation sweeps.
If policies are a dict, those sweeps stay Python-slow and cannot be `@njit`.
Hence: move policies to array form (indices) for core computation.
Optional: export a debug dict after convergence.

---

## Phase 0: Baseline snapshot (do not change behavior)
Goal: preserve current outputs for equivalence checks.

- Keep `vfi_n.py` unchanged.
- Confirm existing tests (validation suite) pass.

Deliverable:
- No code changes, just a clean baseline to compare against.

---

## Phase 1: Policy storage refactor (dict -> arrays), NO Howard yet

Goal:
- Create a new VFI function that is identical to baseline,
  but stores policies in array form (policy indices).

Implementation:
1) Create `src/dpsaddlen/solversn/policiesn.py` containing:

   - `PolicyIdxN` dataclass (or NamedTuple) with:
     - `ibp, isig2, idp, ilp` as integer arrays
     - each shaped like `V` (Nb,Nd,Nlam,Nze,Nn,Nq)

2) Create new VFI file:
   - `src/dpsaddlen/solversn/vfi_n_policy_arrays.py`

   This file should:
   - copy `vfi_n` logic
   - instead of `policies: Dict[tuple,dict]`, allocate 4 integer arrays
   - store **indices** from saddle result (`res.ibprime`, `res.isig2`, `res.idprime`, `res.ilamprime`)
   - return `(V, policies_idx)` (and history optionally)

3) Keep an optional helper to export to dict for debugging:
   - `policy_idx_to_dict(policies_idx, state_grids)` for human inspection only.

Tests (must pass before moving on):
- `test_phase1_equivalence.py`
  - Run baseline `vfi_n(..., solver="numba")` on tiny grid.
  - Run `vfi_n_policy_arrays(..., solver="numba")` on same tiny grid.
  - Assert `max|V_old - V_new| < 1e-12`.
  - Assert policy indices match exactly (or values match within tie tolerance).

Deliverable:
- New VFI that is equivalent to baseline, but policies stored as arrays.

---

## Phase 2: Implement policy evaluation operator T_pi (Howard evaluation kernel)

Goal:
- Implement a function that computes:
  `V_new(x) = Bellman RHS evaluated at fixed policy π(x)` (no argmax/argmin).
- This is the core building block for Howard steps.

Implementation:
1) Create `src/dpsaddlen/solversn/policy_evaln.py` with function:

   `policy_eval_step_numpy(V, state_grids, shock_grids, params, policies_idx, precomp) -> V_new`

   For each state idx = (ib, id, ilam, ize, i_n, i_q):
   - read policy indices: (ibp, isig2, idp, ilp)
   - compute `outside` exactly as in saddle solver
   - compute constants exactly as in saddle solver
   - compute ze' bracket/weight via:
     `ilo, w = precomp.lookup(ib, i_n, ibp, isig2)`
   - compute weights for expectation once for that state:
     `weights = shock_grids.Pjoint[shock_idx].reshape(Nn, Nq)`
   - compute `EV_table = ev_zeprimetable_weights(V, weights, ibp, ilo, w)`
   - take scalar `EV = EV_table[idp, ilp]`
   - compute inside evaluated at chosen (dprime, lamprime) (no max)
   - set `V_new[idx] = outside + inside`

2) Add a Numba version later:
   - `policy_eval_step_numba(...)` with `@njit(parallel=True)` for full sweep.
   - Keep Phase 2 as NumPy first to validate correctness.

Tests (must pass before moving on):
- `test_phase2_policy_eval_identity.py`
  - Run a single improvement step to get policy indices π from Phase 1 VFI.
  - Manually compute value at one or a few states using the same formula and compare
    to `policy_eval_step_numpy` output at those states.
  - Also test that perturbing one policy index entry changes the corresponding state's value.

Deliverable:
- Correct policy evaluation operator in NumPy, validated.

---

## Phase 3: Howard VFI driver (policy improvement + M evaluation steps)

Goal:
- Implement Howard-accelerated VFI without breaking baseline.

Implementation:
1) Create new file:
   - `src/dpsaddlen/solversn/vfi_n_howard.py`

2) Add parameters:
   - `howard_steps: int = 10`
   - `howard_dynamic: bool = False` (optional)
   - If dynamic:
     - if diff > 1e-2: steps=0
     - elif diff > 1e-4: steps=10
     - else: steps=30

3) Algorithm:
   Initialize V_current.
   For iteration in max_iter:
   - Policy improvement step:
     - for each state, call saddle solver (numba or numpy) using V_current
     - fill V_next and update policy index arrays
   - diff = max|V_next - V_current|
   - if diff < tol: return
   - set V_current = V_next
   - Howard evaluation:
     - repeat `howard_steps` times:
       `V_current = policy_eval_step_numpy(V_current, ..., policies_idx, precomp)`
     - (optional) break early if evaluation changes become tiny.

4) Ensure:
   - `howard_steps=0` reduces exactly to Phase 1 behavior.

Tests:
- `test_phase3_howard_steps_zero_equivalence.py`
  - Compare Phase 1 VFI vs Howard VFI with `howard_steps=0`.
  - Must match V and policy indices.
- `test_phase3_fixed_point_equivalence.py`
  - On tiny grid, run baseline Phase 1 to convergence.
  - Run Howard with `howard_steps>0` to convergence.
  - Assert final V matches within tolerance (e.g., 1e-8).
  - Allow policy differences under ties; compare values.

Deliverable:
- Howard VFI works and is validated against baseline and fixed-point.

---

## Phase 4: Numba acceleration of policy evaluation sweep

Goal:
- Make Howard evaluation fast.

Implementation:
1) Implement `policy_eval_step_numba(...)` using:
   - policy index arrays (int)
   - precomp arrays `ilo,w`
   - expectation weights either:
     - computed from `Pjoint` row inside loop, OR
     - precomputed weights table `W[shock_idx,:,:]` outside
       (recommended: W shape (Nn*Nq, Nn, Nq))

2) Integrate into `vfi_n_howard.py`:
   - If solver=="numba": use numba evaluation sweep
   - Otherwise use numpy evaluation sweep

Tests:
- `test_phase4_eval_numba_matches_numpy.py`
  - For random V and fixed policies, compare one eval step between numpy and numba:
    `max|V_numpy_eval - V_numba_eval| < 1e-12`

Deliverable:
- Howard evaluation step is Numba-fast and numerically identical.

---

## Phase 5: Full-run script integration

Goal:
- Add a "run full VFI numba howard" script analogous to current full-run script.

Implementation:
1) Create new script:
   - `scripts/run_full_vfi_numba_howard.py`

2) It should mirror `scripts/run_full_vfi_numba.py` but call:
   - `vfi_n_howard(..., solver="numba", howard_steps=..., ...)`

3) Save artifacts:
   - V, policy index arrays, convergence history, profiling outputs (if enabled)
   - same folder structure as existing script

4) call it with the dynamic version of the howard 

Smoke test:
- Run on small grid and ensure it completes, saves outputs, and passes validation checks.

Deliverable:
- A full-run Howard script that can replace the slow baseline in production runs.

---

## Phase 4 Safety Checklist (Coarse Grid + Saddle Solver)

True Bellman Residual Check

After each Howard cycle (1 improvement + k eval steps), compute the true residual
||T(V) - V||_∞ using the full Bellman operator (re-optimizing controls).

Assert it is not systematically worse than baseline (within tolerance).

Short Howard Blocks on Coarse Grids

Recommended defaults:

HOWARD_FREQ = 2–3

HOWARD_EVALS = 1–2

Avoid long evaluation-only phases on coarse grids.

Policy Churn Monitoring

Track:

Fraction of states where policy changed

Max absolute change in policy indices

If churn is high, reduce Howard block length.

Tie-Break Tolerance

When comparing candidate values in the saddle solver, use an epsilon threshold.

Only switch policies if improvement > ε.

On coarse grids, ε should be moderately larger (e.g. 1e-6 scale dependent).

Optional Damping

If oscillations appear:
V ← (1 - α) V_old + α V_new, with α in [0.7, 0.9].

## Notes / sanity checks

- `sig2` is a control grid, not a state dimension; it should NOT appear in V.shape.
  It does appear in `ZePrecompute` because ze' depends on chosen (b', sig2).

- Keep `validate_shapes` at VFI entry only (not per state).
  Avoid per-state shape checks in hot loops.

- Policy arrays should store indices (int16 if small enough).
  This reduces memory and speeds access.

