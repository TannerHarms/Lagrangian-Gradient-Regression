# FTLE gradient, Hessian and ridges from a composed jet

One forward derivation, from the composed jet of the flow map to a ridge test
evaluated at scattered tracers. Implemented in
[`src/lgr/flows/integration.py`](../src/lgr/flows/integration.py); every
identity below is checked numerically (§7).

---

## 1. Setup

Composing the local fits carries a jet at each tracer — `derivatives()` returns
it as `{1: F, 2: F⁽²⁾, 3: F⁽³⁾}`:

$$F_{mi} = \frac{\partial \Phi_m}{\partial x_i}, \qquad
F^{(2)}_{mik} = \frac{\partial^2 \Phi_m}{\partial x_i \partial x_k}, \qquad
F^{(3)}_{mikl} = \frac{\partial^3 \Phi_m}{\partial x_i \partial x_k \partial x_l}$$

with `F⁽²⁾` symmetric in its two derivative axes and `F⁽³⁾` in all three. The working
reading is that each is a spatial derivative of the one before:

$$F^{(2)}_{mik} = \frac{\partial F_{mi}}{\partial x_k}, \qquad
F^{(3)}_{mikl} = \frac{\partial^2 F_{mi}}{\partial x_k \partial x_l}$$

The FTLE over horizon `T` is

$$\sigma = \frac{1}{2T}\ln\lambda, \qquad
\lambda = \lambda_{\max}(C), \qquad C = F^\top F$$

A comma subscript is differentiation with respect to the **initial** position;
repeated indices are summed.

> **On the notation.** Derivatives of the flow map are indexed by *order*,
> `F⁽ᵏ⁾ = DᵏΦ`, rather than given separate letters. `F⁽²⁾` is **not** a Hessian:
> a Hessian is defined for scalar functions, and `Φ` is vector-valued, so `D²Φ`
> is a third-order tensor. The FTLE field *is* scalar, so `S = ∇²σ` genuinely is
> one — hence the separate symbol, and hence not reusing `H` for both. Indexing
> by order also frees `T` for the horizon and extends past the third derivative,
> which single letters do not.
>
> Note also that the Haller/LCS literature writes `F` for the **flow map
> itself** and `∇F` for its gradient. The convention here is the
> continuum-mechanics one: `Φ` is the map and `F = DΦ` its gradient. Keep
> interval indices in subscripts; a time in `F`'s superscript slot would
> collide with `F^t_{t₀}`.

---

## 2. Derivatives of the Cauchy–Green tensor

`C_ij = F_mi F_mj`. Differentiate by the product rule, substituting
`∂F/∂x = F⁽²⁾` and then `∂F⁽²⁾/∂x = F⁽³⁾`:

$$C_{ij,k} = F^{(2)}_{mik}F_{mj} + F_{mi}F^{(2)}_{mjk}$$

$$C_{ij,kl} = F^{(3)}_{mikl}F_{mj} + F^{(2)}_{mik}F^{(2)}_{mjl} + F^{(2)}_{mil}F^{(2)}_{mjk} + F_{mi}F^{(3)}_{mjkl}$$

The first is linear in `F⁽²⁾`; the second is linear in `F⁽³⁾` and quadratic in `F⁽²⁾`.
The two middle terms are distinct — they differ in which of `k, l` pairs with
which factor — and both are required.

---

## 3. The leading eigenpair and its derivatives

Take an orthonormal eigenbasis `{ξ_a}` of the symmetric `C`, and write
`ξ = ξ_max`, `λ = λ_max`.

**Eigenvalue, first order.** Differentiate `Cξ = λξ` and contract with `ξᵀ`.
Symmetry gives `ξᵀC = λξᵀ`, so the terms in `ξ_{,k}` cancel, and `ξᵀξ = 1`:

$$\lambda_{,k} = \xi^\top C_{,k}\,\xi$$

The eigenvector does not appear — the envelope theorem.

**Eigenvector.** Expand `ξ_{,k} = Σ_a c_a ξ_a`. Normalisation gives
`ξᵀξ_{,k} = 0`, so `c_max = 0`; projecting the differentiated eigenvalue
equation onto `ξ_a` for `a ≠ max` gives `ξ_aᵀC_{,k}ξ + λ_a c_a = λ c_a`, hence

$$\xi_{,k} = \sum_{a \neq \max}
\frac{\xi_a^\top C_{,k}\,\xi}{\lambda - \lambda_a}\;\xi_a$$

**Eigenvalue, second order.** Differentiate `λ_{,k} = ξᵀC_{,k}ξ`. Since `C_{,k}`
is symmetric the two eigenvector terms are equal; substituting `ξ_{,l}`:

$$\lambda_{,kl} = \xi^\top C_{,kl}\,\xi
+ 2\sum_{a \neq \max}
\frac{\big(\xi^\top C_{,k}\,\xi_a\big)\big(\xi^\top C_{,l}\,\xi_a\big)}
     {\lambda - \lambda_a}$$

---

## 4. The gradient and Hessian of `σ`

Differentiating `σ = ln λ / 2T` once and twice:

$$\sigma_{,k} = \frac{\lambda_{,k}}{2T\lambda}, \qquad
S_{kl} = \frac{1}{2T}\left[\frac{\lambda_{,kl}}{\lambda}
- \frac{\lambda_{,k}\lambda_{,l}}{\lambda^{2}}\right]$$

The second term in `S` comes from the logarithm and survives even where `λ` is
exactly linear.

**Compact form.** Put `u = Fξ`, so `λ = |u|²`. The three vectors appearing in
the derivatives are exactly the three tensors contracted with `ξ`:

$$u_m = F_{mi}\xi_i, \qquad
(u_{,k})_m = F^{(2)}_{mik}\xi_i, \qquad
(u_{,kl})_m = F^{(3)}_{mikl}\xi_i$$

and the whole calculation is the product rule on a squared length:

$$\lambda_{,k} = 2\,u\cdot u_{,k},
\qquad
\xi^\top C_{,kl}\,\xi = 2\big[\,u\cdot u_{,kl} + u_{,k}\cdot u_{,l}\,\big]$$

giving the gradient in closed form,

$$\boxed{\;\nabla_k \sigma
= \frac{(F\xi)\cdot\big((\partial_k F)\,\xi\big)}{T\,|F\xi|^{2}}\;}$$

`ξ` is the most-stretched initial direction and `Fξ` its image; the FTLE
gradient is the rate at which that image changes length as you step sideways in
the initial condition. Each tensor is used once, at its own order — `F` gives
`u`, `F⁽²⁾` gives `u_{,k}`, `F⁽³⁾` gives `u_{,kl}` — so no route to `S` stops at `F⁽²⁾`,
for the same reason none to `∇σ` stops at `F`.

---

## 5. Ridge detection

A ridge of `σ` is where the field is maximal along the direction of strongest
negative curvature. With `n` the eigenvector of the smallest eigenvalue of `S`:

$$\nabla\sigma\cdot n = 0
\qquad\text{and}\qquad
n^\top S\,n < 0$$

The curvature condition is pointwise and is used directly. **The crest
condition is not usable as written**: it defines a curve, a set of measure
zero, so scattered tracers essentially never satisfy it. Imposed as a tolerance
on `|∇σ·n|/|∇σ|` it selects almost nothing — fewer than 50 of 4000 tracers on
the double gyre, returned as isolated points rather than a structure.

It is therefore applied as a **transverse local maximum**: a tracer lies on a
ridge if its own `σ` exceeds that of its neighbours on *both* sides along `n`,
counting only neighbours whose offset is within `arccos(alignment)` of `±n`.
This selects the tracer nearest the crest in each transverse slice — the
resolution limit of the array — and is sign-free, since checking both sides
removes the eigenvector's arbitrary sign. A quantile on `−λ_min(S)` is imposed
as well, because `λ_min < 0` holds across most of a smooth field.

So `S` enters the algorithm in exactly two ways and nowhere else:

| from `S` | role |
|---|---|
| eigenvector `n` | the **direction** the crest test runs along |
| `−λ_min` | the **strength** filter that rejects flat regions |

The detector consumes `σ` and `S`, **not** `∇σ`: the discrete test compares `σ`
between neighbours, so the gradient is never needed. `∇σ` is a reported field in
its own right, not an input to detection.

---

## 6. Validity, and what each order buys

**Degeneracy.** The gap `λ − λ_a` sits in a denominator in `ξ_{,k}`, hence in
`S`, but not in `∇σ`. Both functions return `NaN` below a relative-gap
threshold rather than a number derived from an arbitrary eigenvector. For an
incompressible flow `det F = 1`, so the gap is `e^{2Tσ} − e^{−2Tσ}` and closes
only as `σ → 0` — degeneracy is confined to weak-stretching regions.

**Order required.** `jet_order = 2` gives `∇σ`; ridges need `jet_order = 3`,
and the library order must be at least that.

**`F⁽³⁾` is not optional**, though the term sizes suggest otherwise: on the double
gyre the `F⁽³⁾` term is *smaller* than the `F⁽²⁾` term (`0.64×` its norm), but the two
carry opposite signs at 80% of tracers and partly cancel, leaving `F⁽³⁾` with 81%
of their sum. Zeroing it takes `S` from `1.9e-2` to `1.06` relative error — the
error becomes the size of the signal — and rotates `n` by a median of 30°, so
the crest test then runs across a slice that is not transverse to the ridge.

---

## 7. Code, and verification

| function | consumes | produces |
|---|---|---|
| `ComposedResult.derivatives()` | the composed jet | `{1: F, 2: F⁽²⁾, 3: F⁽³⁾}` |
| `_cauchy_green_derivatives` | `F, F⁽²⁾, F⁽³⁾` | `C_{,k}`, `C_{,kl}` |
| `ftle_from_F` | `F` | `σ` |
| `ftle_gradient` | `F, F⁽²⁾` | `∇σ` |
| `ftle_hessian` | `F, F⁽²⁾, F⁽³⁾` | `S` |
| `ftle_ridges` | positions, `σ`, `S` | `is_ridge`, `strength`, `normal` |

Each identity was checked against an independent numerical derivative rather
than assumed:

| claim | check | result |
|---|---|---|
| `C_{,k}` | central difference of `C(x) = F(x)ᵀF(x)` | 5.9e-10 |
| `C_{,kl}` | mixed second difference of the same | 2.8e-7 |
| `λ_{,k}`, `λ_{,kl}` | differences of `eigvalsh` on a synthetic `C(x)` | 2.0e-6 |
| `λ = ‖Fξ‖²` and the compact `∇σ` | against `ftle_gradient` | exact |
| the `ξᵀC_{,kl}ξ` decomposition | against `_cauchy_green_derivatives` | exact |
| `ftle_hessian` = `d/dx ftle_gradient` | central difference | 6.8e-10 |
| `∇σ` vs a differenced FTLE field | double gyre, exact inputs | 1.2e-6 |
| `S` vs a differenced FTLE field | double gyre, exact inputs | 8.4e-4 |

The last two are limited by the finite-difference stencil rather than by the
formulas. Tests: `tests/test_jet_composition.py`.

> When building such a check, symmetrise a third-order tensor by averaging over
> all six permutations of its derivative axes. Sequential pairwise swaps do not
> commute — the last undoes part of the previous — and a test built on the
> result reported an 8% error against correct code.
