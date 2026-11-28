# Kernel Library LGR and Derivative Extraction

This note describes how to recover the deformation gradient and higher
flow-map derivatives when the local LGR model uses kernel features instead of a
polynomial library.

The important principle is unchanged:

$$
\widehat{D\mathbf{F}_{t_0}^{t}}(\mathbf{x}_0)
=
D\widehat{\mathbf{f}}_{t_0}^{t}(\mathbf{0}).
$$

The fitted local model may be polynomial, kernel-based, or any other smooth
library. The deformation gradient is always the derivative of that fitted
relative flow map at the reference trajectory.

---

## 1. Local Relative Flow Map

Fix a reference trajectory

$$
\mathbf{x}(t)=\mathbf{F}_{t_0}^{t}(\mathbf{x}_0).
$$

For neighboring trajectories, define

$$
\Delta \mathbf{x}_{0,j}
=
\mathbf{y}_j(t_0)-\mathbf{x}(t_0),
\qquad
\Delta \mathbf{x}_{t,j}
=
\mathbf{y}_j(t)-\mathbf{x}(t).
$$

The relative flow map is

$$
\mathbf{f}_{t_0}^{t}(\Delta \mathbf{x})
=
\mathbf{F}_{t_0}^{t}(\mathbf{x}_0+\Delta \mathbf{x})
-
\mathbf{F}_{t_0}^{t}(\mathbf{x}_0).
$$

It satisfies

$$
\mathbf{f}_{t_0}^{t}(\mathbf{0})=\mathbf{0},
\qquad
D\mathbf{f}_{t_0}^{t}(\mathbf{0})
=
D\mathbf{F}_{t_0}^{t}(\mathbf{x}_0).
$$

As in nonlinear LGR, introduce a local length scale \(h>0\) and scaled
coordinates

$$
\boldsymbol{\xi}
=
\frac{\Delta \mathbf{x}}{h}.
$$

The regression is performed in \(\boldsymbol{\xi}\), but the derivatives of
interest are with respect to the physical displacement \(\Delta\mathbf{x}\).
This is why powers of \(h^{-1}\) appear in derivative extraction.

---

## 2. Kernel Features as a Library

A finite kernel-library model has the form

$$
\widehat{\mathbf{f}}_{t_0}^{t}(\Delta \mathbf{x})
=
\widehat{\mathbf{g}}(\boldsymbol{\xi})
=
\mathbf{B}\boldsymbol{\psi}(\boldsymbol{\xi}),
\qquad
\boldsymbol{\xi}=\Delta\mathbf{x}/h,
$$

where

$$
\boldsymbol{\psi}(\boldsymbol{\xi})
=
\begin{bmatrix}
\psi_1(\boldsymbol{\xi}) &
\cdots &
\psi_P(\boldsymbol{\xi})
\end{bmatrix}^{\top}.
$$

For kernel regression, the library functions are usually kernel translates:

$$
\psi_\ell(\boldsymbol{\xi})
=
\kappa(\boldsymbol{\xi},\mathbf{c}_\ell),
$$

where \(\mathbf{c}_\ell\) are kernel centers. A common choice is to use the
observed local coordinates as centers:

$$
\mathbf{c}_\ell=\boldsymbol{\xi}_\ell.
$$

Given the library matrix

$$
\boldsymbol{\Psi}_{t_0}
=
\begin{bmatrix}
\boldsymbol{\psi}(\boldsymbol{\xi}_1) &
\cdots &
\boldsymbol{\psi}(\boldsymbol{\xi}_n)
\end{bmatrix},
$$

the same weighted ridge problem used for general library LGR applies:

$$
\widehat{\mathbf{B}}
=
\arg\min_{\mathbf{B}}
\left\|
(\mathbf{X}_t-\mathbf{B}\boldsymbol{\Psi}_{t_0})
\mathbf{W}^{1/2}
\right\|_F^2
+
\gamma_n\|\mathbf{B}\boldsymbol{\Gamma}\|_F^2.
$$

Here \(\mathbf{W}\) is an optional local weighting matrix over neighbors. This
is separate from the kernel \(\kappa\) used to build the feature library.

The closed-form solution is

$$
\widehat{\mathbf{B}}
=
\mathbf{X}_t\mathbf{W}\boldsymbol{\Psi}_{t_0}^{\top}
\left(
\boldsymbol{\Psi}_{t_0}\mathbf{W}\boldsymbol{\Psi}_{t_0}^{\top}
+
\gamma_n\boldsymbol{\Gamma}\boldsymbol{\Gamma}^{\top}
\right)^{-1}.
$$

---

## 3. Enforcing the Relative-Map Constraint

The relative flow map must satisfy

$$
\widehat{\mathbf{f}}_{t_0}^{t}(\mathbf{0})=\mathbf{0}.
$$

Plain kernel translates generally do not satisfy

$$
\kappa(\mathbf{0},\mathbf{c}_\ell)=0.
$$

Therefore an unconstrained kernel expansion can waste degrees of freedom
fitting an unphysical offset at the reference trajectory.

There are two clean ways to handle this.

### 3.1 Anchored Kernel Features

Use features

$$
\widetilde{\psi}_\ell(\boldsymbol{\xi})
=
\kappa(\boldsymbol{\xi},\mathbf{c}_\ell)
-
\kappa(\mathbf{0},\mathbf{c}_\ell).
$$

Then

$$
\widetilde{\psi}_\ell(\mathbf{0})=0,
$$

so any fitted model automatically satisfies

$$
\widehat{\mathbf{g}}(\mathbf{0})=\mathbf{0}.
$$

For derivative extraction, subtracting the constant
\(\kappa(\mathbf{0},\mathbf{c}_\ell)\) does not change derivatives.

### 3.2 Anchored RKHS Kernel

If using kernel ridge regression in its dual/RKHS form, use the anchored kernel

$$
\kappa_0(\boldsymbol{\xi},\boldsymbol{\eta})
=
\kappa(\boldsymbol{\xi},\boldsymbol{\eta})
-
\kappa(\boldsymbol{\xi},\mathbf{0})
-
\kappa(\mathbf{0},\boldsymbol{\eta})
+
\kappa(\mathbf{0},\mathbf{0}).
$$

This satisfies

$$
\kappa_0(\mathbf{0},\boldsymbol{\eta})=0,
\qquad
\kappa_0(\boldsymbol{\xi},\mathbf{0})=0.
$$

The dual model is then

$$
\widehat{\mathbf{g}}(\boldsymbol{\xi})
=
\mathbf{A}\mathbf{k}_0(\boldsymbol{\xi}),
$$

where

$$
\mathbf{k}_0(\boldsymbol{\xi})_j
=
\kappa_0(\boldsymbol{\xi},\boldsymbol{\xi}_j).
$$

With unweighted kernel ridge regression,

$$
\widehat{\mathbf{A}}
=
\mathbf{X}_t
\left(
\mathbf{K}_0+\lambda\mathbf{I}
\right)^{-1},
\qquad
(\mathbf{K}_0)_{ij}
=
\kappa_0(\boldsymbol{\xi}_i,\boldsymbol{\xi}_j).
$$

This form is useful when the kernel itself defines the regularization norm,
rather than treating the kernel translates as an ordinary finite library.

---

## 4. Coefficient-to-Derivative Map

For the finite feature-library model

$$
\widehat{\mathbf{g}}(\boldsymbol{\xi})
=
\widehat{\mathbf{B}}\boldsymbol{\psi}(\boldsymbol{\xi}),
$$

the deformation gradient is

$$
\widehat{D\mathbf{F}_{t_0}^{t}}(\mathbf{x}_0)_{ma}
=
\frac{1}{h}
\sum_{\ell=1}^{P}
\widehat{B}_{m\ell}
\frac{\partial \psi_\ell}{\partial \xi_a}(\mathbf{0}).
$$

The Hessian is

$$
\widehat{D^2\mathbf{F}_{t_0}^{t}}(\mathbf{x}_0)_{mab}
=
\frac{1}{h^2}
\sum_{\ell=1}^{P}
\widehat{B}_{m\ell}
\frac{\partial^2 \psi_\ell}
{\partial \xi_a\partial \xi_b}(\mathbf{0}).
$$

More generally,

$$
\widehat{D^r\mathbf{F}_{t_0}^{t}}(\mathbf{x}_0)
=
h^{-r}
\sum_{\ell=1}^{P}
\widehat{\mathbf{B}}_{:\ell}
D^r\psi_\ell(\mathbf{0}).
$$

For the dual RKHS model

$$
\widehat{\mathbf{g}}(\boldsymbol{\xi})
=
\widehat{\mathbf{A}}\mathbf{k}_0(\boldsymbol{\xi}),
$$

the same rule becomes

$$
\widehat{D\mathbf{F}_{t_0}^{t}}(\mathbf{x}_0)_{ma}
=
\frac{1}{h}
\sum_{j=1}^{n}
\widehat{A}_{mj}
\frac{\partial \kappa_0}
{\partial \xi_a}(\mathbf{0},\boldsymbol{\xi}_j),
$$

and

$$
\widehat{D^2\mathbf{F}_{t_0}^{t}}(\mathbf{x}_0)_{mab}
=
\frac{1}{h^2}
\sum_{j=1}^{n}
\widehat{A}_{mj}
\frac{\partial^2 \kappa_0}
{\partial \xi_a\partial \xi_b}
(\mathbf{0},\boldsymbol{\xi}_j).
$$

The extraction is deterministic once the fitted coefficients and kernel are
chosen. The statistical uncertainty comes from estimating those coefficients
from finite, noisy trajectory data.

---

## 5. Gaussian RBF Example

Let

$$
\kappa(\boldsymbol{\xi},\mathbf{c})
=
\exp\left(
-
\frac{\|\boldsymbol{\xi}-\mathbf{c}\|^2}{2\sigma^2}
\right).
$$

The first derivative with respect to the first argument is

$$
\frac{\partial \kappa}{\partial \xi_a}
(\boldsymbol{\xi},\mathbf{c})
=
\kappa(\boldsymbol{\xi},\mathbf{c})
\frac{c_a-\xi_a}{\sigma^2}.
$$

At the origin,

$$
\frac{\partial \kappa}{\partial \xi_a}
(\mathbf{0},\mathbf{c})
=
\kappa(\mathbf{0},\mathbf{c})
\frac{c_a}{\sigma^2}.
$$

Therefore, for anchored finite features

$$
\widetilde{\psi}_\ell(\boldsymbol{\xi})
=
\kappa(\boldsymbol{\xi},\mathbf{c}_\ell)
-
\kappa(\mathbf{0},\mathbf{c}_\ell),
$$

the deformation-gradient estimate is

$$
\widehat{D\mathbf{F}_{t_0}^{t}}(\mathbf{x}_0)_{ma}
=
\frac{1}{h}
\sum_{\ell=1}^{P}
\widehat{B}_{m\ell}
\kappa(\mathbf{0},\mathbf{c}_\ell)
\frac{c_{\ell,a}}{\sigma^2}.
$$

The second derivative of the Gaussian kernel is

$$
\frac{\partial^2 \kappa}
{\partial \xi_a\partial \xi_b}
(\boldsymbol{\xi},\mathbf{c})
=
\kappa(\boldsymbol{\xi},\mathbf{c})
\left[
\frac{(c_a-\xi_a)(c_b-\xi_b)}{\sigma^4}
-
\frac{\delta_{ab}}{\sigma^2}
\right].
$$

At the origin,

$$
\frac{\partial^2 \kappa}
{\partial \xi_a\partial \xi_b}
(\mathbf{0},\mathbf{c})
=
\kappa(\mathbf{0},\mathbf{c})
\left[
\frac{c_a c_b}{\sigma^4}
-
\frac{\delta_{ab}}{\sigma^2}
\right].
$$

Thus, for anchored finite features,

$$
\widehat{D^2\mathbf{F}_{t_0}^{t}}(\mathbf{x}_0)_{mab}
=
\frac{1}{h^2}
\sum_{\ell=1}^{P}
\widehat{B}_{m\ell}
\kappa(\mathbf{0},\mathbf{c}_\ell)
\left[
\frac{c_{\ell,a}c_{\ell,b}}{\sigma^4}
-
\frac{\delta_{ab}}{\sigma^2}
\right].
$$

For the anchored RKHS kernel \(\kappa_0\), the first derivative at the origin
is the same for stationary Gaussian kernels:

$$
\frac{\partial \kappa_0}
{\partial \xi_a}(\mathbf{0},\mathbf{c})
=
\kappa(\mathbf{0},\mathbf{c})
\frac{c_a}{\sigma^2}.
$$

The second derivative includes the subtraction of
\(\kappa(\boldsymbol{\xi},\mathbf{0})\):

$$
\frac{\partial^2 \kappa_0}
{\partial \xi_a\partial \xi_b}
(\mathbf{0},\mathbf{c})
=
\kappa(\mathbf{0},\mathbf{c})
\left[
\frac{c_a c_b}{\sigma^4}
-
\frac{\delta_{ab}}{\sigma^2}
\right]
+
\frac{\delta_{ab}}{\sigma^2}.
$$

---

## 6. Interpretation Compared With Polynomial LGR

For polynomial LGR, the coefficient blocks have direct Taylor meaning:
linear columns determine the deformation gradient, quadratic columns determine
the Hessian, and so on.

For kernel LGR, the coefficients do not correspond to Taylor coefficients one
by one. Instead, each derivative is a weighted sum of analytic kernel
derivatives at the origin.

Polynomial extraction:

$$
\text{select coefficient block}
\quad + \quad
\text{rescale by } h^{-r}.
$$

Kernel extraction:

$$
\text{differentiate each kernel at the origin}
\quad + \quad
\text{sum with fitted coefficients}
\quad + \quad
\text{rescale by } h^{-r}.
$$

The kernel model can be more flexible than a low-order polynomial, but its
derivative estimates depend strongly on:

- kernel bandwidth \(\sigma\),
- local length scale \(h\),
- regularization strength,
- center placement,
- neighbor geometry near the reference trajectory,
- whether the zero-relative-map constraint is enforced.

---

## 7. Practical Guidance

Use scaled coordinates \(\boldsymbol{\xi}=\Delta\mathbf{x}/h\). Then choose a
kernel bandwidth \(\sigma=O(1)\) in scaled coordinates. The corresponding
physical kernel bandwidth is \(h\sigma\).

Use anchored finite features or an anchored RKHS kernel so that
\(\widehat{\mathbf{f}}(\mathbf{0})=\mathbf{0}\) is built into the model.

Retrieve derivatives analytically from the fitted kernel expansion. This is
not finite differencing over noisy trajectories.

Validate first on maps with known derivatives. For example, a known affine map
should recover the deformation gradient and a known quadratic map should
recover the Hessian to the expected accuracy as \(h\), bandwidth, and
regularization are varied.

Be careful with the phrase "kernel regression." In existing LGR, a kernel may
mean a local weighting function over neighbors. That weighting changes the
least-squares objective but does not by itself replace the local linear model.
The discussion here is about using kernels as the actual regression library or
RKHS model for the local relative flow map.
