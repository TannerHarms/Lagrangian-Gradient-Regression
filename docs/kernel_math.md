# Regression Kernel Mathematics & Uncertainty Propagation

This document describes the weighting functions available in the LGR package
and how the Gaussian Process Regression (GPR) kernel connects to the
uncertainty propagation pipeline.

---

## 1. The Jacobian Regression Problem

At each time step, for each particle *i* with *M* neighbours, we have
displacement matrices

$$
X_0 = \begin{bmatrix} \mathbf{x}_{0,1} - \mathbf{o}_0 & \cdots & \mathbf{x}_{0,M} - \mathbf{o}_0 \end{bmatrix} \in \mathbb{R}^{d \times M}
$$

$$
X_1 = \begin{bmatrix} \mathbf{x}_{1,1} - \mathbf{o}_1 & \cdots & \mathbf{x}_{1,M} - \mathbf{o}_1 \end{bmatrix} \in \mathbb{R}^{d \times M}
$$

where $\mathbf{o}$ is the reference particle and $d \in \{2,3\}$ is the spatial
dimension.  The goal is to find the $d \times d$ deformation gradient $F$
satisfying

$$
X_1 \approx F\, X_0 .
$$

Every kernel solves a *weighted* least-squares variant of this problem.

---

## 2. General Weighted Least-Squares Framework

Given a diagonal weight matrix $W = \mathrm{diag}(w_1, \dots, w_M)$ with
$w_j \ge 0$, the weighted least-squares estimate is

$$
\hat{F} = X_1\, W\, X_0^\top \left( X_0\, W\, X_0^\top + \lambda M\, I_d \right)^{-1}
$$

where $\lambda \ge 0$ is the optional Tikhonov regularisation parameter.
When $\lambda = 0$ this reduces to the weighted pseudoinverse.

The kernels differ only in how they assign the weights $w_j$.

---

## 3. Kernel Weighting Functions

Each kernel computes a radial weight from the displacement norm
$r_j = \|\mathbf{x}_{0,j} - \mathbf{o}_0\|$ of the *j*-th neighbour.

### 3.1 Pseudoinverse (unweighted)

$$
w_j = 1 \qquad \forall\, j
$$

All neighbours contribute equally.  With $\lambda = 0$ this gives the
Moore–Penrose pseudoinverse $\hat{F} = X_1\, X_0^+$.

### 3.2 Gaussian

$$
\varphi(r) = \exp\!\left( -\frac{r^2}{2\sigma^2} \right), \qquad
w_j = \varphi(r_j)^2
$$

- **Bandwidth** $\sigma$: controls the rate of weight decay.
  If unspecified, $\sigma = \mathrm{std}(\|X_0\|)$.
- **Support**: infinite — every neighbour always receives positive weight,
  though distant neighbours are exponentially down-weighted.

### 3.3 Epanechnikov (compact support)

$$
\varphi(r) = \max\!\left(0,\; 1 - \frac{r^2}{h^2}\right), \qquad
w_j = \varphi(r_j)^2
$$

- **Bandwidth** $h$: the support radius.  If unspecified, $h = \max_j r_j$.
- **Support**: compact — neighbours with $r_j \ge h$ receive exactly zero
  weight.  This makes the estimator robust to distant outliers.
- The squaring ($w = \varphi^2$) gives a *bisquare*-style weighting that
  further concentrates influence on nearby points.

### 3.4 LOWESS / Tricube (adaptive)

$$
\varphi(r) = \begin{cases}
  \left(1 - \left(\frac{r}{h}\right)^3\right)^3 & r < h \\[4pt]
  0 & r \ge h
\end{cases}
, \qquad
w_j = \varphi(r_j)^2
$$

- **Bandwidth** $h = \max_j r_j$ (always adaptive — set to the farthest
  neighbour in the KNN set).
- Since $h$ is the *maximum* neighbour distance, all points in the KNN set
  get positive weight (tricube vanishes only at $r = h$ exactly, which is
  the single farthest point).
- This is the weighting scheme from Cleveland's LOWESS/LOESS smoother,
  providing smooth decay with compact support.

### 3.5 Visual Comparison

```
weight
  1 ┤  ──────         Pseudoinverse (flat)
    │  ╲    ╲
    │   ╲    ╲        Gaussian (smooth, infinite tail)
    │    ╲    ╲
    │     ╲    ──     Tricube (smooth, compact)
    │      ╲
    │       ──        Epanechnikov (parabolic, compact)
  0 ┤─────────────
    0       h     r
```

---

## 4. Gaussian Process Regression (GPR)

The GPR kernel differs from the others in a fundamental way: it models
the *correlation between observations* rather than just assigning independent
weights to each neighbour.

### 4.1 Model

Each row of the mapping $X_1 = F\,X_0 + \varepsilon$ is modelled as an
independent Gaussian process.  The prior covariance between observations $j$
and $k$ is a squared-exponential (RBF) kernel:

$$
K_{jk} = \sigma_f^2 \exp\!\left( -\frac{\|\mathbf{x}_{0,j} - \mathbf{x}_{0,k}\|^2}{2\ell^2} \right)
$$

where:
- $\ell$ = **length scale** (auto-estimated from $\mathrm{std}(\|X_0\|)$ if
  unspecified)
- $\sigma_f^2$ = **signal variance** (prior amplitude, default 1)
- $\sigma_n^2$ = **noise variance** (observation noise, default $10^{-4}$)

### 4.2 Posterior Mean (Point Estimate)

The GPR point estimate for $F$ coincides with kernel-weighted ridge
regression:

$$
\hat{F} = X_1\, K\, X_0^\top \left( X_0\, K\, X_0^\top + \sigma_n^2 M\, I_d \right)^{-1}
$$

Note that $K$ here is a *full* $M \times M$ matrix (not diagonal), so
correlated neighbours are handled jointly.  This is a key difference from
the other kernels, which use diagonal weighting.

### 4.3 Posterior Covariance

This is what makes GPR uniquely useful for uncertainty quantification.
Under the kernel-weighted linear model, each row of $F$ has posterior
covariance:

$$
\Sigma_{\text{row}} = \sigma_n^2 \left( X_0\, K\, X_0^\top + \sigma_n^2 M\, I_d \right)^{-1}
$$

Since the $d$ rows of $F$ are modelled independently, the full covariance
of $\mathrm{vec}(F)$ (the $d^2$-vector formed by stacking columns of $F$) is:

$$
\mathrm{Cov}\!\bigl(\mathrm{vec}(F)\bigr) = I_d \otimes \Sigma_{\text{row}}
\in \mathbb{R}^{d^2 \times d^2}
$$

This matrix is stored in `GPRegression.posterior_covariance` after each call.

---

## 5. Uncertainty Propagation Pipeline

The goal is to assign a confidence interval $\sigma_{\text{FTLE}}$ to
each particle's FTLE value.  The pipeline has three stages:

### Stage 1: Residual Variance Estimation

After estimating $\hat{F}$, the regression residual is

$$
R = X_1 - \hat{F}\, X_0 \in \mathbb{R}^{d \times M}
$$

The noise variance is estimated as

$$
\hat{\sigma}^2 = \frac{\|R\|_F^2}{d\,M - d^2}
$$

(degrees of freedom = $dM$ observations minus $d^2$ parameters).

**When using GPR**, $\sigma_n^2$ plays the role of $\hat{\sigma}^2$,
and the posterior covariance $\Sigma_{\text{row}}$ is available directly
without the residual calculation.  For non-GPR kernels, the residual
approach provides an equivalent covariance:

$$
\mathrm{Cov}\!\bigl(\mathrm{vec}(F)\bigr) = \hat{\sigma}^2 \; I_d \otimes \left( X_0\, X_0^\top \right)^{-1}
$$

### Stage 2: Propagation Through Cauchy–Green Tensor

The FTLE depends on $F$ through:

$$
C = F^\top F, \qquad
\text{FTLE} = \frac{1}{2T}\ln\lambda_{\max}(C)
$$

We propagate uncertainty using the **delta method** (first-order Taylor
expansion).  The gradient of $\lambda_{\max}$ with respect to $F$ is:

$$
\frac{\partial \lambda_{\max}}{\partial F_{ij}} = 2\,(F\mathbf{v})_i \, v_j
$$

where $\mathbf{v}$ is the eigenvector corresponding to $\lambda_{\max}(C)$.

In vectorised form:

$$
\nabla_{\mathrm{vec}(F)}\, \lambda_{\max} = 2\,\mathrm{vec}\!\bigl((F\mathbf{v})\,\mathbf{v}^\top\bigr)
$$

### Stage 3: FTLE Uncertainty

Applying the chain rule $\text{FTLE} = \frac{1}{2T}\ln\lambda_{\max}$:

$$
\nabla_{\mathrm{vec}(F)}\, \text{FTLE} = \frac{1}{2T\,\lambda_{\max}} \; \nabla_{\mathrm{vec}(F)}\, \lambda_{\max}
$$

The variance of FTLE is then:

$$
\mathrm{Var}(\text{FTLE}) \approx \left(\nabla_{\mathrm{vec}(F)}\,\text{FTLE}\right)^\top \mathrm{Cov}\!\bigl(\mathrm{vec}(F)\bigr) \; \nabla_{\mathrm{vec}(F)}\,\text{FTLE}
$$

and the standard deviation $\sigma_{\text{FTLE}} = \sqrt{\mathrm{Var}(\text{FTLE})}$
is the reported uncertainty.

---

## 6. How GPR Connects Everything

```
                          ┌──────────────────────────┐
                          │  Neighbour Displacements  │
                          │       X₀, X₁  (d × M)    │
                          └────────────┬─────────────┘
                                       │
                    ┌──────────────────┴──────────────────┐
                    │         GPRegression.__call__        │
                    │                                      │
                    │  K_jk = σ²_f exp(-‖x_j-x_k‖²/2ℓ²) │
                    │  F̂ = X₁KX₀ᵀ(X₀KX₀ᵀ + σ²_n MI)⁻¹  │
                    │  Σ_row = σ²_n (X₀KX₀ᵀ + σ²_n MI)⁻¹ │
                    │  Cov(vec(F)) = I_d ⊗ Σ_row          │
                    └───────┬────────────────┬────────────┘
                            │                │
                       F̂ (d×d)         Cov(vec(F))
                            │            (d²×d²)
                            │                │
                    ┌───────┴────────┐       │
                    │  Cauchy–Green   │       │
                    │  C = F̂ᵀF̂       │       │
                    │  λ_max, v       │       │
                    └───────┬────────┘       │
                            │                │
                    ┌───────┴────────────────┴──────────┐
                    │         Delta-Method Propagation   │
                    │                                    │
                    │  ∇FTLE = (2Tλ)⁻¹ · 2·vec(Fv·vᵀ)  │
                    │  Var(FTLE) = ∇ᵀ Cov(vec(F)) ∇     │
                    │  σ_FTLE = √Var(FTLE)               │
                    └────────────────────────────────────┘
```

**Key insight**: The GPR kernel is the only kernel that *natively* produces
a posterior covariance for $F$.  The other kernels (pseudoinverse, Gaussian,
Epanechnikov, LOWESS) require the separate regression-residual approach
(`store_residuals=True` in `compute_jacobians`) to estimate $\mathrm{Cov}(\mathrm{vec}(F))$.

Both paths feed into the same delta-method propagation to get $\sigma_{\text{FTLE}}$.

---

## 7. Practical Usage

### Using the residual approach (any kernel)

```python
from lgr import compute_jacobians, compute_metrics

compute_jacobians(df, kernel=PseudoinverseRegression(), store_residuals=True)
compute_metrics(df, T_max=15.0, metric_list=["ftle", "uncertainty"])
# df now has 'ftle' and 'ftle_uncertainty' columns
```

### Using GPR's native posterior

```python
from lgr.regression.gpr import GPRegression

gpr = GPRegression(noise_variance=1e-4)
F = gpr(X0, X1)

# Posterior covariance is immediately available
cov = gpr.posterior_covariance  # shape (d², d²)
sigma_ftle = ftle_uncertainty(F, cov, T=15.0)
```

---

## References

- Harms, T. D., Brunton, S. L., & McKeon, B. J. (2024). *Lagrangian
  gradient regression for the detection of coherent structures from
  sparse trajectory data*. R. Soc. Open Sci. **11**, 240586.
- Cleveland, W. S. (1979). *Robust locally weighted regression and
  smoothing scatterplots*. JASA **74**(368), 829–836.
- Rasmussen, C. E. & Williams, C. K. I. (2006). *Gaussian Processes
  for Machine Learning*. MIT Press.
