# Convex vortical features from a composed jet

A forward derivation, from the composed jet to a **pointwise** test for
"is this tracer inside a convex vortex" — no level sets extracted, no convex
hulls, no area estimates, no interpolation.

The result in one line: a level set is convex where

$$\boxed{\;t^\top \big(\nabla^2\mathrm{LAVD}\big)\, t < 0\;}$$

with `t` the unit tangent to the level set. One scalar per tracer.

Companion to [`ftle_derivatives_from_jets.md`](ftle_derivatives_from_jets.md),
which does the same for FTLE ridges.

---

## 1. Why this needs deriving at all

Haller et al. (2016) define a rotationally coherent Lagrangian vortex as a
local maximum of LAVD together with the outermost closed **convex** level set
around it. Both halves are statements about *level sets*, so the obvious
implementation extracts contours — which needs a grid — or, on scattered
points, estimates a convexity deficiency from a convex hull and an alpha
shape, which is what `coherent_vortices` currently does.

Neither is intrinsic. Both replace a local geometric property with a global
set operation, and both import a tolerance that does not transfer between
discretisations. The derivation below removes the set entirely.

Notation follows the FTLE note: `F, F⁽²⁾, F⁽³⁾` are the composed jet of the flow
map, a comma subscript is `∂/∂x₀`, and `u = LAVD` throughout with
`S = ∇²u` its field Hessian.

---

## 2. Why a path integral has a jet at all

Worth pausing on, because LAVD is not an algebraic function of `F` the way
FTLE is. `σ = ln λ_max(FᵀF)/2T` reads `F` directly; LAVD instead integrates a
*field* along a *path*:

$$u(x_0) = \frac{1}{T}\int \big|\omega\big(x(t;x_0),\,t\big) - \langle\omega\rangle(t)\big|\,dt$$

so `x₀` enters twice over — through **where the particle goes**, and through
**what the vorticity is there**. Differentiating hits both:

$$\nabla_{x_0} u \;\propto\; \int s(t)\,
\underbrace{\nabla_x\omega}_{\text{how }\omega\text{ varies in space}}\;
\underbrace{\frac{\partial x(t)}{\partial x_0}}_{=\;D\Phi(t)}\;dt$$

Two distinct objects, from two distinct jets, doing two distinct jobs.

**The step jet gives the vorticity as a function of position.** This is the
part that is easy to miss. A local fit is a polynomial map `q(δ)` of the
displacement `δ` from the reference tracer, so its derivative is *also* a
polynomial in `δ`:

$$\frac{\partial q}{\partial \delta}(\delta)
= F_{\text{step}} + H_{\text{step}}\!\cdot\!\delta
+ \tfrac{1}{2}T_{\text{step}}\!:\!\delta\delta + \dots$$

`F_step` is only its *value at the tracer*. The step's Hessian and third-order
tensor say how the Jacobian — and therefore the velocity gradient
`(∂q/∂δ − I)/Δt`, and therefore the vorticity, which is one antisymmetric
component of it — **varies across the neighbourhood**. Since `ω` is a linear
functional of that Jacobian:

$$\omega \leftarrow F_{\text{step}}, \qquad
\nabla_x\omega \leftarrow H_{\text{step}}, \qquad
\nabla^2_x\omega \leftarrow T_{\text{step}}$$

No new estimation: these are the terms the fit already produced and the
composition used to discard.

**The composed jet changes the variable.** `∇_xω` is a derivative with respect
to the particle's position *at time t*; LAVD is a function of its position at
*time 0*. `DΦ(t)` and `D²Φ(t)` convert between them — that is their only role
here, and it is the same role they play for any quantity sampled along a
trajectory.

So the answer to "how can a path integral depend on `F⁽²⁾` and `F⁽³⁾`" is that it
does not depend on them *as tensors of the flow map*. It depends on the
vorticity field's own spatial derivatives, and those happen to be what the
step jet's higher terms encode.

> One approximation carried along: `ω ≈ [(F_step − I)/Δt]_{21} − [\cdot]_{12}`
> is first order in `Δt`. Its spatial derivatives inherit that, so `∇ω` and
> `∇²ω` are first-order-accurate in the step length, not exact.

---

## 3. Derivatives of LAVD from the jet

$$u = \frac{\sum_i \Delta t_i\,\big|\omega_i - \langle\omega\rangle_i\big|}{\sum_i \Delta t_i}$$

Differentiating, with `s_i = sgn(ω_i − ⟨ω⟩_i)` constant almost everywhere and
`⟨ω⟩` treated as independent of a single tracer's `x₀` (it is a mean over all
of them, so one particle's contribution is `O(1/N)`):

$$\nabla u \;\propto\; \sum_i \Delta t_i\, s_i\, \nabla_{x_0}\omega_i,
\qquad
S \;\propto\; \sum_i \Delta t_i\, s_i\, \nabla^2_{x_0}\omega_i$$

Each step's vorticity is built from `F_step`, so its *spatial* derivatives are
that step's own higher tensors, and the chain rule back to `x₀` carries them
through the composition accumulated so far:

$$\nabla_{x_0}\omega_i = \big(\nabla_x\omega_i\big)^\top D\Phi(t_i)$$

$$\nabla^2_{x_0}\omega_i
= D\Phi(t_i)^\top \big(\nabla^2_x\omega_i\big) D\Phi(t_i)
\;+\; \big(\nabla_x\omega_i\big)\cdot D^2\Phi(t_i)$$

The second term is the one that is easy to forget: the composition itself
curves, so a straight sandwich `DΦᵀ(∇²ω)DΦ` is wrong by exactly the composed
Hessian contracted with the step's gradient.

Reading off which tensor supplies what:

| | from the **step** | from the **composition** |
|---|---|---|
| `ω` | `F_step` | — |
| `∇ω` | `F⁽²⁾_step` | `DΦ` |
| `∇²ω` | `F⁽³⁾_step` | `DΦ`, `D²Φ` |

So `∇u` needs `jet_order = 2` and `S` needs `jet_order = 3` — one rung below
FTLE at each stage, because vorticity is already a derivative of the velocity.

---

## 4. Convexity is pointwise

Take any smooth `u` and a point where `∇u ≠ 0`. Let `n = ∇u/|∇u|` and let `t`
be the unit tangent to the level set, so `{n, t}` is orthonormal. The signed
curvature of the level curve, with `n` as the normal, is `κ = −∇·n`. Expanding
the divergence,

$$\nabla\cdot\frac{\nabla u}{|\nabla u|}
= \frac{\operatorname{tr} S}{|\nabla u|} - \frac{n^\top S\, n}{|\nabla u|}$$

and since `{n, t}` is a basis, `tr S = nᵀSn + tᵀSt`, the first terms cancel:

$$\boxed{\;\kappa = -\,\frac{t^\top S\, t}{|\nabla u|}\;}$$

A simple closed curve is convex exactly when its curvature has one sign
throughout, and `|∇u| > 0`, so **convexity of the level set through a tracer is
the sign of a single scalar**:

$$\kappa > 0 \iff t^\top S\, t < 0$$

*Checked against the analytic curvature of the level ellipses of
`u = −(x²/a² + y²/b²)/2` — agreement to 1.3e-15, and a saddle correctly
reports non-convex over 52% of its points.*

This is the whole content of the note. Convexity never required a set; it is a
statement about the second derivative in one direction, and that direction is
fixed by the first derivative.

---

## 5. The vortex, without constructing anything

Three quantities per tracer, all local:

**Core.** A local maximum of `u`. The Hessian confirms it and describes it:
`S` negative definite means every level set nearby is a convex ellipse, and
its eigenvectors and eigenvalues give the core's orientation and aspect ratio
directly — a property a discrete max test cannot supply.

**Convexity indicator.**

$$c(x) = -\,t^\top S\, t, \qquad t \perp \nabla u$$

positive wherever the level set through `x` is locally convex.

**Boundary.** Here is the move that removes the set. The outermost convex
level set is the largest one enclosing no point of non-convexity, so its level
is simply the highest value of `u` at which convexity fails:

$$L^\star = \max\big\{\,u(x)\;:\; x \in \text{basin},\; c(x) \le 0 \,\big\}$$

and the vortex is `{x : u(x) > L*}` within the connected component holding the
core. **The level set is never built.** Its convexity is read off a scalar at
each tracer, and the boundary is a single reduction — a maximum over the
tracers where the indicator fails.

Connectivity still comes from the neighbour graph, but that is a graph, not a
geometric set: no hull, no triangulation, no area.

---

## 6. Degeneracies, and a tolerance that transfers

**At the core** `∇u → 0`, so `t` is undefined and `κ` diverges. The test
survives anyway: if `S` is negative definite then `tᵀSt < 0` for *every* `t`,
so the condition is direction-independent there. Below a floor on `|∇u|`,
substitute

$$c(x) = -\lambda_{\max}(S)$$

which is the same statement asked of all directions at once.

**Haller's tolerance.** The published criterion admits a small convexity
*deficiency*, which is an area ratio and so does not transfer between
discretisations — the objection raised against the hull-based implementation.
The pointwise analogue does transfer, because `κ` has units of `1/length` and
there is a natural length to hand: the distance `r` from the core. For a
circular vortex `κ = 1/r` exactly, so

$$\hat\kappa = \kappa\, r$$

is dimensionless and equal to 1 for a circular vortex, below 1 for an
elongated one, and `≤ 0` where convexity fails. A threshold on `κ̂` means the
same thing on a dense grid and a sparse array, which an area ratio does not.

**Sign of rotation.** LAVD uses `|ω − ⟨ω⟩|`, so cyclonic and anticyclonic
vortices both appear as maxima. Nothing here changes that.

---

## 7. What each order buys

| quantity | step tensors | composed tensors | `jet_order` |
|---|---|---|---|
| `LAVD` | `F_step` | — | 1 |
| `∇LAVD` | `F⁽²⁾_step` | `DΦ` | 2 |
| `∇²LAVD` | `F⁽³⁾_step` | `DΦ`, `D²Φ` | 3 |
| convexity `κ` | — | via the two above | 3 |

Set against the other two structures in this package:

| feature | what it is | needs |
|---|---|---|
| FTLE ridge | a curve, codimension 1 | a *direction* → `∇²σ` → 3-jet |
| LAVD vortex, set-based | a region, via hull + alpha shape | values only → 1-jet |
| **LAVD vortex, pointwise convex** | a region, via level-set curvature | `∇²LAVD` → **3-jet** |

So the tensors buy something precise here, and it is not accuracy: **they buy
the removal of the set machinery.** The hull, the alpha shape, the area
estimate and its untransferable tolerance all exist only because convexity was
being measured globally. Measured locally it is one scalar per tracer, and the
higher-order tensors are exactly what makes that scalar available.

---

## 8. Status

**Implemented and verified.** `lavd_hessian`, `level_set_convexity` and
`convex_vortices` in `lgr.flows.integration`; tests in
`tests/test_lavd_vortices.py`.

| claim | check | result |
|---|---|---|
| `κ = −tᵀSt/\|∇u\|` | analytic curvature of level ellipses | exact (1e-9) |
| `∇²ω` from `F⁽³⁾_step` | numerical derivative of an analytic step map | exact |
| `∇²LAVD` | differenced LAVD field on a grid | 0.20 relative |
| `κ̂ = κr` on a circular vortex | direct | **1.00** |
| weak-gradient fallback | negative-definite `S` | direction-independent |

`∇²LAVD` at 0.20 sits where it should: `∇LAVD` measured 0.09 on the same
field, and this is one derivative further out.

### What it changes, measured

On a synthetic field with one round vortex and one crescent, against the
hull-based `coherent_vortices`:

| | vortices | members |
|---|---|---|
| `vortex_basins` | 2 | 1600 |
| `coherent_vortices` (hull + alpha shape) | 2 | 180 |
| `convex_vortices` (pointwise) | 2 | 868 |

Same cores to within 0.004. The pointwise version keeps **more** than the
hull version, and the reason is worth knowing: an alpha shape systematically
*under*-estimates a region's area, so the deficiency ratio reads positive even
for a genuinely convex set and the level walk stops early. The pointwise test
has no such bias — it stops only where the level set is actually not convex.
Which is nearer the truth is not settled by this; they fail in opposite
directions, and the hull version's conservatism may well be the safer default
on noisy data.

`normalized_tolerance` is monotone (868 → 804 → 784 → 0 across 0.0, 0.3, 0.6,
0.9) and, unlike a deficiency threshold, means the same thing at any
discretisation.

### Not done

Not wired into figure 15, which still shows `vortex_basins`. Doing so needs
`jet_order = 3` on the LAVD panels, which order 1 and order 2 cannot supply —
so it would split that figure the way ridges split figure 14, three panels of
five. That is a presentation decision rather than a technical one.
