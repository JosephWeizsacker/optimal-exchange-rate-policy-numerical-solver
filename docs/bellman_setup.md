# Recursive Saddle Point Problem — Bellman Equation (Coding Spec)

This file states the model objects, control/state definitions, constraints, the Bellman equation,
and the explicit law of motion for \(z_e'\) used inside the expectation.

Source: "Recursive Saddle Point Problem" :contentReference[oaicite:3]{index=3}

---

## 1. Variable Definitions

We define the dynamic programming problem for the value function:

\[
V(b,d,\lambda,z_e; n, \tilde q)
\]

### 1.A Endogenous State Variables (Known at time t)

- \(b\): Net foreign assets carried over from \(t-1\) (corresponds to \(b^*_{t-1}\))
- \(d\): transformed policy variable from \(t-1\),
  \[
  d = \frac{\delta_{t-1}}{1 - \delta_{t-1}}
  \]
- \(\lambda\): multiplier from \(t-1\) on the forward-looking constraint
- \(z_e\): expectations of the risk wedge formed at \(t-1\)
  (corresponds to \(z^e_{t-1} = \mathbb{E}_{t-1} z_t\))

### 1.B Exogenous State Variables (Shocks)

- \(n\): noise / liquidity shock (corresponds to \(n^*_t\))
- \(\tilde q\): natural real exchange rate shock (corresponds to \(\tilde q_t\))

### 1.C Control Variables (Minimization)

- \(b'\): next-period net foreign assets (corresponds to \(b^*_t\))
- \(\sigma^2\): conditional variance of the exchange rate

### 1.D Control Variables (Maximization)

- \(d'\): current-period transformed policy variable,
  \[
  d_t = \frac{\delta_t}{1-\delta_t}
  \]
- \(\lambda'\): current-period Lagrange multiplier (\(\lambda_t\))

---

## 2. Constraints and Domain

To keep the problem well-posed:

1. **Non-zero variance / interior solution**:
   \[
   \sigma^2 > 0 \quad (\text{or } \sigma^2 \ne 0)
   \]

2. **Policy bound**:
   \[
   \delta \le 1
   \]

3. **Domain restriction implied by transform**.
   Since \( d=\delta/(1-\delta)\):
   - as \(\delta \to 1\), \(d \to \infty\)
   - as \(\delta \to -\infty\), \(d \to -1\)

   Hence impose:
   \[
   d > -1
   \]

---

## 3. The Bellman Equation

The recursive equation is:

\[
\begin{aligned}
V(b,d,\lambda,z_e; n,\tilde q)
&=
(1-\gamma)\frac{d}{1+d}(z_e)^2 \\
&\quad
+ \min_{\sigma^2 \ge 0,\, b'}
\max_{d',\,\lambda'}
\Bigg(
\gamma(b-\beta b')^2
+ (1-\gamma)\frac{d}{1+d}(b-\beta b' - \tilde q)^2 \\
&\qquad
- \Big[2(1-\gamma)\frac{d}{1+d} z_e + \lambda\Big](b-\beta b') \\
&\qquad
- \beta(1-\gamma)d' \sigma^2
- \frac{\kappa}{2}\Big((\lambda')^2 + (d')^2 - \sigma^4\Big) \\
&\qquad
+ \beta \lambda' \underbrace{\Big((b-\beta b') + \omega \sigma^2 (n-b')\Big)}_{z_e'} \\
&\qquad
+ \beta \mathbb{E}\Big[V(b',d',\lambda', z_e'; n',\tilde q')\Big]
\Bigg)
\end{aligned}
\]

### Note on penalty terms (as stated in the spec)

The term
\[
-\frac{\kappa}{2}\Big((\lambda')^2 + (d')^2 - \sigma^4\Big)
\]
includes \(-\sigma^4\), which (because of the leading minus sign) induces a **penalty**
\(\frac{\kappa}{2}\sigma^4\) that helps convexify the minimization in \(\sigma^2\).

The \((\lambda')^2\) and \((d')^2\) terms are subtracted to concavify the maximization step.

---

## 4. Laws of Motion (Explicit for Numerical Implementation)

The transition to the next expectation state \(z_e'\) is defined explicitly inside the expectation:

\[
z_e' = (b - \beta b') + \omega \sigma^2 (n - b')
\]

---

## 5. Implementation Implications (Coding Truth)

- In the expectation term \(\mathbb{E}[V(\cdot)]\), the arguments include \(d'\) and \(\lambda'\).
  Therefore, the continuation value generally **depends on** \((d',\lambda')\).
- Numerically, \(z_e'\) is continuous and typically off-grid, so \(V\) must be evaluated at
  \((z_k, z_{k+1})\) with linear interpolation.
- Any “fast path” that computes EV *once per (b',σ²)* and reuses it across all \((d',\lambda')\)
  changes the Bellman operator and is incorrect (unless further structure is proven and enforced).
