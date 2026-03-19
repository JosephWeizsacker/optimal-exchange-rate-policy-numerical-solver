# Recursive Saddle Point Problem: Computational Algorithm

This file is a *coding-facing* specification of the recursive saddle-point VFI algorithm.
It preserves the grid definitions, indexing conventions, interpolation precomputation,
and the exact loop logic used in the brute-force min–max evaluation.

Source: "Recursive Saddle Point Problem: Computational Algorithm" :contentReference[oaicite:2]{index=2}

---

## 1. Grid Configuration and Testing Mode

To facilitate debugging and rapid iteration, define grid sizes for both:
- a full **Production** run, and
- a smaller **Testing** run.

### 1.A Control Variable Initialization (σ²)

Although σ² is chosen in the minimization step (and is **not** a state variable carried over from t−1),
it requires a discretized grid for numerical optimization.

- Variance grid (σ²):
  - \( G_{\sigma^2} = \text{linspace}(0, 0.005, N_{\sigma}) \)
  - Production: \( N_{\sigma} = 7 \)
  - Testing: \( N_{\sigma} = 3 \)

### 1.B Endogenous State Grids

Let indices be denoted by i. Define the endogenous state space as:

- Net Foreign Assets (b):
  - \( G_b = \text{linspace}(-1, 1, N_b) \)
  - Production: \( N_b = 11 \), Testing: \( N_b = 5 \)

- Transformed Policy (d):
  - \( G_d = \text{linspace}(0, 0.3, N_d) \)
  - Production: \( N_d = 11 \), Testing: \( N_d = 5 \)

- Lagrange Multiplier (λ):
  - \( G_{\lambda} = \text{linspace}(-0.75, 0.75, N_{\lambda}) \)
  - Production: \( N_{\lambda} = 11 \), Testing: \( N_{\lambda} = 5 \)

- Risk Expectations (zₑ):
  - \( G_z = \text{linspace}(-0.2, 0.2, N_z) \)
  - Production: \( N_z = 7 \), Testing: \( N_z = 3 \)

### 1.C Exogenous Shock Grids (Joint Markov Process)

Discretize shocks \(n\) and \(\tilde q\) (e.g., Tauchen), then combine into a joint exogenous state \(s\).

- Joint state set \(S\): all pairs \((n_j, \tilde q_k)\)
- Total number of exogenous states:
  - \( N_s = N_n \times N_q \)
  - Example given: \( 7 \times 7 = 49 \)

- Enumerate joint shock states:
  - \( s_m = (n_m, \tilde q_m)\), for \( m = 1,\dots,N_s \)

- Joint transition matrix:
  - \( \Pi \in \mathbb{R}^{N_s \times N_s} \)
  - \( \Pi(m,m') = \Pr(s' = s_{m'} \mid s = s_m) \)

---

## 2. Pre-computation: Interpolation of zₑ′

The law of motion for expectations is continuous:

\[
z_e' = (b - \beta b') + \omega \sigma^2 (n - b')
\]

Because \(z_e'\) generally does not land on grid points in \(G_z\),
precompute linear interpolation brackets and weights.

For every combination of:
- state index \(i_b\),
- shock index \(i_s\) (joint),
- outer controls \(j_b\) (for \(b'\)) and \(j_{\sigma}\) (for \(\sigma^2\)):

1. Compute the implied next expectation:
   \[
   \hat z = (b_{i_b} - \beta b_{j_b}) + \omega \sigma^2_{j_{\sigma}} \big(n(s_{i_s}) - b_{j_b}\big)
   \]

2. Find index \(k\) such that:
   \[
   z_k \le \hat z < z_{k+1}
   \]
   with boundary handling if \(\hat z\) is outside grid support.

3. Compute linear interpolation weight:
   \[
   \psi = \frac{\hat z - z_k}{z_{k+1} - z_k}
   \]

4. Store \((k,\psi)\) in a lookup table:
   \[
   W(i_b, i_s, j_b, j_{\sigma}) = (k,\psi)
   \]

Interpretation:
- \(k\) is the **left** bracket index in the z-grid,
- \(\psi\) is the weight on the **right** neighbor \(k+1\).

---

## 3. Value Function Iteration Algorithm

### Parameters (given)
- \( \beta = 0.99 \)
- \( \gamma = 0.3 \)
- \( \omega = 100 \)
- \( \kappa = 10^{-3} \)

### Initialization
- \( V^{(0)}(i_b, i_d, i_{\lambda}, i_z, i_s) = 0 \)
- tolerance \( \epsilon \)
- maximum iterations \(K\)

---

## Algorithm 1: Recursive Saddle Point VFI (Brute Force)

**Loop until convergence** (sup norm):

1. Start each iteration by copying:
   - \( V^{(\text{new})} \leftarrow V^{(\text{old})} \)

2. **For each state index** \((i_b, i_d, i_{\lambda}, i_z, i_s)\):

   ### Outer Minimization (choose \(b'\), \(\sigma^2\))
   - set:
     - \( \text{MinVal} \leftarrow +\infty \)

   - **For each outer control index** \((j_b, j_{\sigma})\):

     #### Step 1: Expected Continuation Value (EV)
     1. Retrieve interpolation data:
        - \((k,\psi) \leftarrow W(i_b, i_s, j_b, j_{\sigma})\)

     2. Compute:
        - \( \text{EV} \leftarrow 0 \)

     3. **Sum over future shocks** \(m' = 1,\dots,N_s\):
        - Interpolate the value at next \(z_e'\):
          \[
          V_{\text{interp}} =
          (1-\psi) V^{(\text{old})}(j_b, \cdot, \cdot, k, m')
          + \psi V^{(\text{old})}(j_b, \cdot, \cdot, k+1, m')
          \]
          **Important implementation note** (from the spec):
          - the “slots” corresponding to \(d\) and \(\lambda\) in the array above represent
            the \(d'\) and \(\lambda'\) that will be optimized in Step 2.

        - Accumulate:
          \[
          \text{EV} \leftarrow \text{EV} + \Pi(i_s, m') \times V_{\text{interp}}
          \]

     #### Step 2: Inner Maximization (choose \(d'\), \(\lambda'\))
     - set:
       - \( \text{MaxVal} \leftarrow -\infty \)

     - **For each inner control index** \((k_d, k_{\lambda})\):

       Compute payoff terms \(T1\)–\(T4\):

       \[
       T1 = \gamma(b_{i_b} - \beta b_{j_b})^2
          + (1-\gamma)\frac{d_{i_d}}{1 + d_{i_d}}(b_{i_b}-\beta b_{j_b}-\tilde q(i_s))^2
       \]

       \[
       T2 = -\Big[2(1-\gamma)\frac{d_{i_d}}{1 + d_{i_d}} z_{i_z} + \lambda_{i_{\lambda}}\Big]
            (b_{i_b} - \beta b_{j_b})
       \]

       \[
       T3 = -\beta(1-\gamma)d_{k_d}\sigma^2_{j_{\sigma}}
            -\frac{\kappa}{2}\Big[(\lambda_{k_{\lambda}})^2 + (d_{k_d})^2 - (\sigma^2_{j_{\sigma}})^2\Big]
       \]

       \[
       T4 = \beta \lambda_{k_{\lambda}}
            \Big[(b_{i_b} - \beta b_{j_b}) + \omega\sigma^2_{j_{\sigma}}(n(i_s) - b_{j_b})\Big]
       \]

       Combine:
       \[
       \text{CurrentVal} = T1 + T2 + T3 + T4 + \beta \times \text{EV}(j_b, k_d, k_{\lambda}, \cdots)
       \]

       Update:
       - if CurrentVal > MaxVal: MaxVal ← CurrentVal

     #### Step 3: Update the Minimum
     - if MaxVal < MinVal: MinVal ← MaxVal

   ### Final update for the state
   \[
   V^{(\text{new})}(i_b,i_d,i_{\lambda},i_z,i_s)
   =
   (1-\gamma)\frac{d_{i_d}}{1+d_{i_d}}(z_{i_z})^2 + \text{MinVal}
   \]

3. Convergence check:
   - Error \(=\max |V^{(\text{new})}-V^{(\text{old})}|\)
   - set \(V^{(\text{old})} \leftarrow V^{(\text{new})}\)
   - stop if Error < ε

---

## Implementation-Critical Takeaways

- **The continuation value must vary with \((d',\lambda')\)** because EV indexes into
  \(V(j_b, d', \lambda', \cdot)\) after the z-interpolation.
- Precomputing \((k,\psi)\) is safe and recommended; it does **not** change semantics.
- The algorithm is fully brute-force: no monotonicity / separability assumptions are invoked.
