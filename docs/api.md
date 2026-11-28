# LGR — API Reference

> **Lagrangian Gradient Regression** for the detection of Lagrangian Coherent
> Structures from sparse trajectory data.
>
> Harms, T. D., Brunton, S. L., & McKeon, B. J. (2024).
> *R. Soc. Open Sci.* **11**, 240586.
> [doi:10.1098/rsos.240586](https://doi.org/10.1098/rsos.240586)

---

## Installation

```bash
pip install -e ".[dev]"        # core + development tools
pip install -e ".[ocean]"      # + xarray/netcdf4 for real-world ocean data
```

Requires **Python ≥ 3.10**.

---

## Quick start

The array-first API works on a plain `(n_particles, n_times, dim)` position
array. `lgr.PRIMARY_API` names the seven entry points that cover most use.

```python
import numpy as np
from lgr import fit_library_deformation, compute_lcs_metrics, estimate_error
from lgr.flows import DoubleGyre

flow   = DoubleGyre()
ics    = np.random.rand(500, 2) * [2, 1]
times  = np.linspace(0, 10, 101)
positions = flow.integrate_trajectories(ics, times)          # (500, 101, 2)

# order=1 is standard LGR; higher orders fit a richer local flow map and
# differentiate it at the tracer, reducing finite-neighbourhood bias.
fit = fit_library_deformation(positions, times=times, order=2, k_neighbors=20)

metrics = compute_lcs_metrics(fit.to_deformation_result(), metrics=("ftle",))
errors  = fit.to_error_result()
```

Unobserved positions are `NaN` and are excluded from neighbourhoods
automatically; no separate mask is required.

Selecting a window, and addressing it unambiguously:

```python
fit_library_deformation(positions, times=times, start_time=0.0, end_time=5.0)
fit_library_deformation(positions, times=times, start_index=0, end_index=50)
```

### Legacy DataFrame pipeline

`Particle` / `generate_dataframe` / `compute_jacobians` / `compute_metrics`
predate the array API and remain for existing scripts. They are slower, hold
the whole history in a pandas frame, and do not expose the nonlinear
estimators. New code should prefer the array API above.

```python
from lgr import Particle, generate_dataframe, compute_jacobians, compute_metrics
from lgr.regression import GaussianKernelRegression

particles = [Particle(position=positions[i], time=times, index=i) for i in range(500)]
df = generate_dataframe(particles, k_neighbours=10)
compute_jacobians(df, kernel=GaussianKernelRegression(sigma=0.1, regularization=1e-4))
compute_metrics(df, T_max=5.0)
```

---

## Package layout

```
lgr
├── core/               Particle, DataFrame, pipeline orchestration
├── regression/         Jacobian estimation kernels
├── metrics/            LCS diagnostics (FTLE, LAVD, DRA, vorticity)
├── flows/              Analytical flow models + trajectory integration
├── interpolation/      Scattered → grid interpolation
├── data/               Ocean data acquisition (ERDDAP, gridded fields)
└── plotting/           Visualisation utilities
```

---

## `lgr.core` — Core data structures & pipeline

### `Particle`

```python
lgr.core.particle.Particle(
    position: ArrayLike,       # (n_times, d) or (d,)
    time: ArrayLike,           # (n_times,) or scalar
    index: int = -1,
    velocity: ArrayLike | None = None,
)
```

A single Lagrangian particle with time-stamped position (and optional
velocity) history.

| Property   | Type              | Description                          |
|------------|-------------------|--------------------------------------|
| `position` | `ndarray (T, d)`  | Position history                     |
| `time`     | `ndarray (T,)`    | Time stamps                          |
| `velocity` | `ndarray (T, d) \| None` | Velocity history              |
| `dim`      | `int`             | Spatial dimension *d*                |
| `n_times`  | `int`             | Number of recorded snapshots *T*     |

**Methods**

| Method | Description |
|--------|-------------|
| `update(position, time, velocity=None)` | Append new observations. Velocity is NaN-padded when partially available. |

**Raises** `ValueError` on shape mismatches.

---

### `generate_dataframe`

```python
lgr.core.dataframe.generate_dataframe(
    particles: Sequence[Particle],
    k_neighbours: int,
    t_range: tuple[float, float] | None = None,
) -> pd.DataFrame
```

Build a **time-oriented DataFrame** from a particle list. Each row is one
time step; columns store per-particle arrays:

| Column      | Content                                            |
|-------------|----------------------------------------------------|
| `time`      | Scalar time value                                  |
| `inframe`   | `int32 (N,)` — 1 if the particle exists at this time |
| `valid`     | `int32 (N,)` — 1 if also present at the *next* step |
| `indices`   | `int32 (N,)` — particle IDs                       |
| `positions` | `float64 (N, d)` — spatial positions               |
| `KNN`       | `float64 (N, K+1)` — *k*-nearest-neighbour indices |

Particles with fewer than 2 snapshots are silently dropped. The
*k_neighbours* value is internally incremented by 1 (self is its own
nearest neighbour).

---

### `compute_jacobians`

```python
lgr.core.pipeline.compute_jacobians(
    df: pd.DataFrame,
    kernel: RegressionKernel | None = None,   # default: PseudoinverseRegression
) -> None
```

Estimate **flow-map Jacobians** in-place. For each particle at each time
step the one-step deformation gradient *F* is obtained from the KNN
neighbourhood via the supplied regression kernel. Two new columns are
added:

| Column | Shape `(d, d, N)` | Description |
|--------|-------------------|-------------|
| `relF` | deformation gradient *F* | $ X_1 \approx F\, X_0 $ |
| `L`    | velocity gradient  | $ L = (F - I) / \Delta t $ |

---

### `compute_metrics`

```python
lgr.core.pipeline.compute_metrics(
    df: pd.DataFrame,
    T_max: float,
    metric_list: Sequence[str] | str = "all",
) -> None
```

Compute LCS diagnostics in-place over a finite-time window of length
*T_max*. Recognised metric names: `"ftle"`, `"lavd"`, `"dra"`, `"vort"`.

Adds columns: `vorticity`, `C` (Cauchy–Green), `ftle`, `lavd`, `dra`
(each only if the corresponding metric is requested).

---

### `generate_fields`

```python
lgr.core.pipeline.generate_fields(
    df: pd.DataFrame,
    grid_vectors: Sequence[np.ndarray],
    metric_list: Sequence[str] | str = "all",
    interpolator: Interpolator | None = None,  # default: GridDataInterpolator
    mask: np.ndarray | None = None,
) -> None
```

Interpolate scattered metric values onto a uniform grid. Adds a
`ScalarFields` column containing a `dict[str, ndarray | None]` per time
step.

---

## `lgr.regression` — Jacobian estimation

All kernels implement the `RegressionKernel` abstract base class.

### `RegressionKernel` (ABC)

```python
class RegressionKernel(ABC):
    @property
    def name(self) -> str: ...
    def __call__(self, X0: ndarray, X1: ndarray) -> ndarray: ...
```

Given relative-displacement matrices $X_0, X_1 \in \mathbb{R}^{d \times M}$
(neighbours), return the $(d \times d)$ deformation gradient $F$ such that
$X_1 \approx F\, X_0$.

---

### Nonlinear Paper 1 Estimators

Stable nonlinear estimators are available from both `lgr` and
`lgr.regression`:

```python
from lgr import (
    PolynomialDeformationRegression,
    AnchoredGPDeformationRegression,
    BootstrapDeformationEstimator,
    ModelSelectionDeformationEstimator,
    fit_library_deformation,
    fit_anchored_gp_deformation,
)
```

- `PolynomialDeformationRegression(order=2)` fits a local polynomial map and
  returns `F`, `coefficients`, `hessian`, residuals, condition number, and
  length scale.
- `AnchoredGPDeformationRegression` fits an anchored RBF GP/RKHS map with
  derivative and uncertainty arrays.
- `BootstrapDeformationEstimator` resamples local neighborhoods and reports
  mean, variance, confidence intervals, valid sample counts, and held-out
  residuals.
- `ModelSelectionDeformationEstimator` compares first-order, polynomial, and
  anchored-GP candidates using held-out residuals and conditioning gates.

Array-level nonlinear fits use:

```python
result = fit_library_deformation(positions, times=times, order=2, k_neighbors=20)
gp = fit_anchored_gp_deformation(positions, times=times, k_neighbors=24)
```

The older `lgr.experimental` imports remain compatibility aliases for one
release.

#### Kernel weighting

Every local estimator accepts a weight kernel, evaluated on the **scaled**
coordinates $\xi = z/h$ so that `bandwidth` is dimensionless — `bandwidth=1`
means one RMS neighbourhood radius on any flow at any scale:

```python
from lgr import WEIGHT_KERNELS   # ('uniform', 'gaussian', 'epanechnikov', 'tricube')

PolynomialDeformationRegression(order=2, weights="gaussian", bandwidth=0.7)
AnchoredGPDeformationRegression(weights="tricube", bandwidth=1.2)
fit_library_deformation(positions, order=2, weights="gaussian", bandwidth=0.7)
```

This solves the kernel-weighted problem both math notes define,
$\min_B \|(X_t - B\Psi)K^{1/2}\|_F^2 + \gamma\|B\Gamma\|_F^2$, and the
residual becomes the weighted $\rho$ of framework §7. **The default is
uniform**, which is what these estimators did before weighting existed, so
weighting is an explicit, reportable choice rather than a silent change of
baseline.

For a GP there is no design matrix to weight, so weights enter as
heteroscedastic noise, $K_\text{reg} = K_0 + \lambda\,\mathrm{diag}(1/w)$:
a half-weighted neighbour is a twice-as-noisy observation.

#### Penalty metric and ridge scale

The ridge is the manuscript's $\gamma\,n\,\mathrm{tr}(B N B^\top)$: the
`ridge`/`regularization` argument is $\gamma$, multiplied inside the solver
by the neighbour count $n$ so that $\gamma$ is independent of it (for a GP,
$K_\text{reg} = K_0 + \gamma n\,\mathrm{diag}(1/w)$). The monomial library's
metric is $N = \Gamma^2 = \mathrm{diag}(\alpha!\,\texttt{growth}^{2(|\alpha|-1)})$:
the $\alpha!$ makes the penalty a sum of squared tensor components order by
order, which a rotation of the neighbourhood leaves unchanged (a plain
identity counts each mixed monomial once where the tensor counts it by
multiplicity, and is not invariant), and `penalty_growth` grades the orders
on top of that, shrinking high-degree blocks harder than the linear block
that carries the deformation gradient. The default `growth = 1.0` is the
invariant metric alone.

#### Validity and residual degrees of freedom

A fit needs **more** neighbours than the library has terms: at $K = P$ it
interpolates and reports a zero residual regardless of gradient accuracy.
`min_dof=1` (the default) enforces $K > P$; set `min_dof=0` for the older
behaviour. Results expose `effective_dof`, `neighbor_count` (the Kish
effective count under weighting), `dof_residual` and
`normalized_dof_residual`, which divide by the residual degrees of freedom so
residuals are comparable **between** models of different capacity.

#### GP prior mean

`AnchoredGPDeformationRegression(prior_mean=...)` and the batched
`batched_anchored_gp_deformation(prior_mean=...)` select the GP's mean
function; the process fits the deviation from it and the mean's own jet is
added back at extraction.

| `prior_mean` | mean $\mu(z)$ | needs | equivariant under $Q(t)\neq Q(t_0)$ |
|---|---|---|---|
| `"zero"` | $0$ | — | yes |
| `"identity"` | $z$ | — | **no** |
| `"linear"` (default) | first-order LGR fit of the neighbourhood | $d+1$ effective neighbours | yes |
| `"quadratic"` | second-order LGR fit | $P(d,2)+1$: 6 in 2-D, 10 in 3-D | yes |

The linear prior is the default, and the one every figure of the paper
uses. A zero-mean GP spends capacity smoothing the identity part of the map,
a bias that does not shrink with $\Delta t$ and accumulates once per
composition step — measured at $\Delta t = 0.1$, $k = 15$: 2.9e-2 vs 3.4e-3
relative gradient error against the identity mean. The polynomial priors
take that argument one step further: the process models only what lies
beyond the fitted order, so the linear prior is exact on a linear flow and
the quadratic prior on a quadratic map, and with the linear prior the GP's
gradient error falls at first order in the neighbourhood radius where the
zero and identity means leave it flat. They also repair a leak the identity
opens: the identity in one frame is $Q(t)Q(t_0)^\top$ in another, so under a
time-dependent rotation the identity-mean GP departs from the two-point
transformation rule at $O(\|Q(t)-Q(t_0)\|)$ per interval, whereas a
ridge-free least-squares polynomial transforms exactly and a GP built on it
does too. The prior fit uses the GP's own neighbourhood weights and no ridge;
a neighbourhood that cannot support it is invalid
(`"insufficient_neighbors_for_prior"`) rather than silently fitted with a
different prior. Reported posterior variances are conditional on the fitted
prior. `evaluate_prior_mean(fit, points)` returns the fitted prior mean of a
batched result at new displacements, so the posterior mean there is the
prior plus the kernel sum. Figure S13 compares all four.

---

### `lgr.regression.jets` — carrying the whole jet through a composition

A composition over a horizon multiplies Jacobians, `F = F_{N-1} … F_0`, and
discards everything else a higher-order fit produced. The chain rule for jets
says the discarded terms compose too:

$$J^p(f_1 \circ f_0) = J^p f_1 \circ J^p f_0 \pmod{\deg > p}$$

implemented here as truncated polynomial substitution.

```python
from lgr.flows.integration import compose_deformation, ftle_gradient

composed = compose_deformation(
    positions, times, order=3, k_neighbors=30,
    jet_order=2,          # opt in; the default of 1 is the old behaviour
)
D = composed.derivatives()          # {1: F, 2: H, ...}, per tracer
grad_sigma = ftle_gradient(D[1], D[2], horizon)
```

`jet_order` needs `model="polynomial"` and a library at least that degree. The
batched GP path returns first derivatives only — the posterior mean is
differentiable to any order in principle, but the higher-derivative tensors
are not built there, and a Matérn 3/2 kernel supports only one derivative
meaningfully in any case.

**This cannot improve `F`.** First derivatives compose using only first
derivatives, so the degree-1 part of a composed jet is `F_1 F_0` either way.
What it adds is degree 2 and above, which are otherwise not computed at all.

Measured on the double gyre against `D²Φ` from the exact variational solution
(1500 tracers, `k=20`, horizon 10):

| library | 1 interval | 16 intervals |
|---|---|---|
| order 2 | 1.8e-1 | 8.9e-2 |
| order 3 | 1.2e-1 | 5.1e-3 |
| order 4 | 3.4e-2 | 3.1e-4 |

Composition *helps* the Hessian, for the same reason it helps the Jacobian —
each neighbourhood stays compact enough for the local fit to hold. The error
plateaus past ~16 intervals rather than accumulating.

#### FTLE derivatives and ridges

`σ = ln λ_max(FᵀF)/2T`, so `∇σ` needs `∂F/∂x₀` (the composed Hessian) and
`∇²σ` needs one order beyond that. The usual route evaluates FTLE on a dense
grid and finite-differences it; these need only the tracers.

```python
grad_sigma = ftle_gradient(D[1], D[2], horizon)            # jet_order >= 2
curv_sigma = ftle_hessian(D[1], D[2], D[3], horizon)       # jet_order >= 3
found = ftle_ridges(positions, sigma, curv_sigma)["is_ridge"]
```

Both return NaN where the two Cauchy–Green eigenvalues are nearly equal: the
eigenvalue perturbation they rest on assumes a simple eigenvalue. `ftle_hessian`
degrades there faster, because its coupling term carries `1/(λ − λ_a)`.

`ftle_ridges` applies the standard second-derivative test — `∇σ·n = 0` with
`nᵀ∇²σ n < 0` — but **not** as a tolerance on `|∇σ·n|`. A ridge is measure
zero, so scattered points essentially never satisfy that; tried directly on the
double gyre it flagged under 50 tracers of 4000 and returned isolated dots
rather than a structure. The crest condition is instead applied as a
**transverse local maximum**: a tracer qualifies if its own `σ` exceeds that of
its neighbours on *both* sides along `n`. That is what a discrete sample can
support, and it is sign-free, which also disposes of the eigenvector's
arbitrary sign.

Measured on the double gyre against the same detector run on a 32,200-point
grid (`T=10`, order 4, `k=45`, 16 intervals):

| tracers | `∇σ` rel. err | `∇²σ` rel. err | `1−cos` | ridge precision |
|---|---|---|---|---|
| 4000 | 7.6e-4 | 6.8e-3 | 2e-8 | 0.74 |
| 1000 | 2.9e-3 | 3.0e-2 | 4e-7 | 0.69 |
| 250 | 4.1e-2 | 1.4e-1 | 5e-5 | 0.88 |

Direction outlasts magnitude by orders — at 250 tracers the magnitude is 4%
off and the direction 5e-5 — which is the useful part, since ridge extraction
consumes the direction. Coverage of the reference ridge *network* stays near
0.2–0.36: a sparse array returns one point per transverse slice of the
strongest branches and cannot resolve the weaker ones. Figures:
`docs/visualizations/jets/`.

#### LAVD gradients and vortices

`∇LAVD` follows a different route from `∇σ`, because LAVD is a path integral of
vorticity rather than a function of `F`. Each step's vorticity comes from
`(F_step − I)/Δt`, so its spatial derivative is that step's **own** Hessian,
chained back through the Jacobian accumulated up to that step:

$$\nabla_{x_0}\mathrm{LAVD} = \frac{\sum_i \Delta t_i\,\mathrm{sgn}(\omega_i - \langle\omega\rangle_i)\,\big[\nabla_x\omega_i\big] D\Phi(t_i)}{\sum_i \Delta t_i}$$

This needs only **`jet_order = 2`** — vorticity is already one derivative of
the velocity, so it starts a rung above `σ`, which needs 3 for the same job.

```python
composed = compose_deformation(..., with_vorticity=True, jet_order=2)
g = lavd_gradient(composed.vorticity, composed.vorticity_gradient,
                  composed.step_times)
```

### Partially usable tracers

A tracer need not survive the whole horizon to be worth something. Two
separate things can cut a trajectory short, and both are handled.

**Missing observations.** Mark them NaN in `positions`. A tracer joins an
interval when it is observed at both of that interval's endpoints, so a
drifter deployed halfway through, one that stops reporting, or one with a gap
costs only the intervals it actually touches:

```python
positions[:40, 8:, :] = np.nan          # stops reporting at sample 8
composed = compose_deformation(positions, times, order=2, k_neighbors=10,
                               with_vorticity=True)
composed.step_valid.sum(axis=1)         # intervals each tracer contributed
```

The fit runs on the observed subset and is scattered back, so every
neighbourhood the estimators see is complete — which is why this works for
the anchored GP as well, despite its kernel matrix having no row mask.

**Failed fits.** A local gradient is a statement about one interval, so
`compose_deformation` keeps
every interval a tracer actually fitted and discards only the ones that
failed — that is `step_validity="per_step"`, the default. Pass
`step_validity="whole_horizon"` to recover the older, stricter rule that
drops a tracer everywhere if it failed anywhere.

Three levels of validity come back, and they are genuinely different:

| Attribute | Shape | True when |
|---|---|---|
| `step_valid` | `(n, n_steps)` | that interval's own fit succeeded — what `vorticity` needs |
| `step_valid_prefix` | `(n, n_steps)` | that interval *and every earlier one* succeeded — what `vorticity_gradient`/`vorticity_hessian` need, because their chain rule transports through the Jacobian accumulated up to the interval |
| `valid` | `(n,)` | every interval succeeded — what the composed `F` and `jet` need, since they are products over all of them |

`lavd_from_vorticity` returns Haller's integral, $\sum_i \Delta t_i\,|\omega_i -
\langle\omega\rangle_i|$ over the usable intervals, with no time normalisation
(the paper's definition; `time_average=True` divides by the covered time
instead, and `lavd_gradient` / `lavd_hessian` take the same flag so the
derivatives are of the same field). A partial tracer's integral therefore runs
over a shorter window and is smaller; `time_average=True` makes it comparable
in magnitude with a fully observed one, at the price of a noisier estimate of
a slightly different thing. `min_coverage` screens on the fraction of the horizon a
tracer actually covered:

```python
lavd = lavd_from_vorticity(composed.vorticity, composed.step_times,
                           min_coverage=0.5)   # need half the horizon
```

The default `0.0` reports any tracer with at least one usable interval.

Validated against a differenced LAVD field: median `cos` 1.000 and 9% magnitude
for orders 2 and 4, `cos` 0.993 and 24% for the anchored GP.

`vortex_basins(positions, values)` segments the LAVD field with no
interpolation at all. Flood downward from the maxima; where two components meet
is the saddle between them, and `prominence = (peak − saddle) / range` decides
whether they were ever two features. Prominent components meeting is a
watershed boundary and they stay separate; anything below threshold is
absorbed.

> **Not the Haller (2016) vortex.** The *centres* agree — both are local maxima
> of LAVD — but the *boundary* does not. Haller's is the outermost closed
> **convex** LAVD contour; this is a watershed basin with no convexity test,
> running out to the saddle rather than closing where convexity fails, and cut
> off by an arbitrary `floor_quantile`. These regions are therefore
> systematically **larger** than coherent vortices and may be filamented, which
> is what convexity exists to exclude. The divergence is forced — a contour
> needs a grid — but the numbers below describe basins of elevated rotation,
> **not** coherent vortices.

The prominence test is the whole difference between this and a bare
"greater than all `k` neighbours" check, which fires on every ripple — measured
at 0.15–0.44 precision before it was added. Flooding also stops at a quantile
floor, without which basins grow until they tile the domain.

Measured on Gulf Stream HYCOM against the same detector on a 6,400-point grid:

| estimator | tracers | vortices | core dist | inside a vortex |
|---|---|---|---|---|
| *reference grid* | 6400 | 8 | — | 40% |
| order 1 | 1497 | 8 | 3.8× spacing | 40% |
| order 4 | 292 | 4 | 2.1× spacing | 40% |
| optimized GP | 147 | 2 | 3.8× spacing | 39% |

The **count** degrades with sparsity — 8 → 4 → 2, since fewer tracers resolve
fewer eddies. Cores localise to 2–4× the tracer spacing, which is the array's
own resolution and about as well as a scattered sample can place a point
feature.

> **The "inside a vortex" column is not a measurement.** `floor_quantile = 0.6`
> puts exactly 40% of tracers above the flooding floor by construction, and
> flooding then labels almost all of them, so the fraction is pinned near 0.40
> whatever the flow does. Running all five regions made this obvious — every
> region and every estimator returned 0.34–0.40. An earlier version of this
> table read that stability as a result ("the count degrades and the area does
> not"); it is an artifact of the parameter. Use `coherent_vortices`, whose
> extent is set by convexity rather than by a percentile, if the area is the
> quantity of interest.

---

### `PseudoinverseRegression`

```python
PseudoinverseRegression(regularization: float | None = None)
```

Solves $F = X_1\, X_0^+$ via the Moore–Penrose pseudoinverse.

With Tikhonov regularisation ($\lambda > 0$):

$$F = X_1 X_0^\top \left(X_0 X_0^\top + \lambda M\, I_d\right)^{-1}$$

---

### `GaussianKernelRegression`

```python
GaussianKernelRegression(
    sigma: float | None = None,       # auto-estimated if None
    regularization: float | None = None,
)
```

Weighted least-squares with a radial Gaussian kernel
$\varphi(r) = \exp(-r^2 / 2\sigma^2)$. The weight matrix is
$K = \mathrm{diag}(\varphi(\|x_{0j}\|))$.

$$F = X_1 K X_0^\top \left(X_0 K X_0^\top + \lambda M\, I_d\right)^{-1}$$

When `sigma=None`, $\sigma$ is estimated from `std(‖X₀‖)`.

> **Changed in 0.2.** The weight used to be $\varphi^2$, i.e.
> $\exp(-r^2/\sigma^2)$, giving an effective bandwidth of $\sigma/\sqrt2$,
> plus an undocumented `1e-5` floor on every weight. Both are gone, so a
> reported bandwidth is now the bandwidth that was applied. The same change
> makes `EpanechnikovRegression` apply the Epanechnikov kernel rather than
> the biweight $(1-u^2)^2$, and `LOWESSRegression` the tricube rather than
> its square. `lgr.regression.solve_weighted_ridge` is the shared solver.

---

## `lgr.metrics` — LCS diagnostics

All diagnostics implement the `LagrangianMetric` ABC and are
auto-registered in a global registry.

### `LagrangianMetric` (ABC)

```python
class LagrangianMetric(ABC):
    name: str
    requires_2d: bool = False

    def compute(self, df, idx0, idx1, *, n_particles, d, **kw) -> ndarray: ...
```

### Registry helpers

| Function | Description |
|----------|-------------|
| `get_metric(name)` | Look up a metric class by name |
| `registered_metrics()` | List all registered metric names |

### Built-in metrics

| Class | `name` | Description | 2-D only |
|-------|--------|-------------|----------|
| `FTLEMetric` | `"ftle"` | Finite-Time Lyapunov Exponent: $\mathrm{FTLE} = \frac{1}{\lvert T\rvert}\ln\sqrt{\lambda_{\max}(C)}$ | No |
| `LAVDMetric` | `"lavd"` | Lagrangian-Averaged Vorticity Deviation: $\int \lvert\omega - \bar\omega\rvert\,dt$ | No |
| `DRAMetric` | `"dra"` | Dynamic Rotation Angle: $\int \omega\,dt$ | **Yes** |
| `VorticityMetric` | `"vort"` | Instantaneous vorticity from $\nabla v$ | No |

### `CauchyGreenTensor`

```python
CauchyGreenTensor.compute(df, idx0, idx1, n_particles, d) -> ndarray
```

Static helper that composes one-step Jacobians over `[idx0, idx1)` and
returns the right Cauchy–Green tensor $C = F_T^\top F_T$, shape
`(d, d, n_particles)`.

---

## `lgr.flows` — Analytical flow models

All flows inherit from `FlowBase` and are auto-registered via
`@register_flow`.

### `FlowBase` (ABC)

```python
class FlowBase(ABC):
    def __init__(self, parameters: dict | None = None): ...

    # --- required ---
    @property
    def name(self) -> str: ...
    @property
    def dim(self) -> int: ...
    def velocity(self, state: ndarray, t: float) -> ndarray: ...

    # --- optional ---
    def gradient(self, state: ndarray, t: float) -> ndarray: ...
    @property
    def has_gradient(self) -> bool: ...
    @property
    def domain(self) -> dict | None: ...

    # --- integration ---
    def integrate_trajectories(
        self, initial_conditions, time_vector,
        method="RK45", **solve_ivp_kwargs,
    ) -> ndarray:  # (n_particles, n_times, d)
```

Trajectory integration uses `scipy.integrate.solve_ivp` with dense output.

### Registry helpers

| Function | Description |
|----------|-------------|
| `get_flow(name)` | Look up a registered flow class |
| `registered_flows()` | List all registered flow names |

### Built-in flows

| Class | `name` | dim | Gradient | Domain |
|-------|--------|-----|----------|--------|
| `DoubleGyre` | `"double_gyre"` | 2 | SymPy (optional) | $[0,2]\times[0,1]$ |
| `BickleyJet` | `"bickley_jet"` | 2 | SymPy (optional) | Zonal-periodic |
| `ABCFlow` | `"abc_flow"` | 3 | Closed-form | $(2\pi)^3$-periodic |

#### `DoubleGyre`

```python
DoubleGyre(
    parameters: dict | None = None,     # A, epsilon, omega
    include_gradient: bool = True,
)
```

Standard periodically perturbed double-gyre on $[0,2]\times[0,1]$ following
the sign convention of Shadden *et al.* (2005). Default
parameters: `A=0.1`, `epsilon=0.1`, `omega=2π/10`.

#### `BickleyJet`

```python
BickleyJet(
    parameters: dict | None = None,     # U0, L, r0, c, A
    include_gradient: bool = True,
    nondimensional: bool = False,
)
```

Bickley jet with three Rossby-wave perturbations (Hadjighasem *et al.*
2017). Set `nondimensional=True` to work in $L=1$, $U_0=1$ units.

#### `ABCFlow`

```python
ABCFlow(parameters: dict | None = None)   # A, B, C
```

Arnold–Beltrami–Childress flow — steady, $2\pi$-periodic in all three
directions. Default: $A = \sqrt{3}$, $B = \sqrt{2}$, $C = 1$.

---

## `lgr.interpolation` — Scattered-to-grid interpolation

### `Interpolator` (ABC)

```python
class Interpolator(ABC):
    @property
    def name(self) -> str: ...

    def __call__(
        self,
        positions: ndarray,      # (N, d)
        values: ndarray,         # (N,)
        grid_vectors: Sequence[ndarray],
        mask: ndarray | None = None,
    ) -> ndarray: ...
```

### `GridDataInterpolator`

```python
GridDataInterpolator(method: str = "cubic")
```

Thin wrapper around `scipy.interpolate.griddata`. Supported methods:
`"nearest"`, `"linear"`, `"cubic"`.

### `RBFInterpolator`

```python
RBFInterpolator(
    kernel: str = "multiquadric",
    epsilon: float | None = None,   # auto-estimated if None
    **rbf_kwargs,
)
```

Wrapper around `scipy.interpolate.RBFInterpolator`. When the chosen
kernel requires a shape parameter (`multiquadric`, `inverse_multiquadric`,
`inverse_quadratic`, `gaussian`) and none is provided, $\varepsilon$ is
estimated from the mean nearest-neighbour distance.

---

## `lgr.data` — Ocean data acquisition

### `OceanDataSource` (ABC)

```python
class OceanDataSource(ABC):
    def fetch(self, **kwargs) -> Any: ...
    def to_particles(self, **kwargs) -> Sequence[Particle]: ...
```

### `ERDDAPDrifterSource`

```python
ERDDAPDrifterSource(
    server: str = "https://data.pmel.noaa.gov/pmel/erddap",
    dataset: str = "drifter_hourly",
)
```

Fetch NOAA Global Drifter Program trajectories.

| Method | Returns |
|--------|---------|
| `fetch(lon_range, lat_range, time_range, max_drifters)` | `pd.DataFrame` |
| `to_particles(...)` / `fetch_particles(...)` | `list[Particle]` |

Positions are `(longitude, latitude)` in degrees; times are fractional
days since the first observation.

**Requires** the `requests` package (install via `pip install lgr[ocean]`).

### `GriddedVelocityField`

```python
GriddedVelocityField(lon, lat, time, u_data, v_data, *, time_units="days")
```

Interpolated 2-D velocity field implementing the `FlowBase` interface.
Build via factory methods:

| Factory | Description |
|---------|-------------|
| `.from_xarray(ds, ...)` | From an `xarray.Dataset` |
| `.from_opendap(url, ...)` | Open a remote OPeNDAP / NetCDF URL |
| `.from_oscar(lon_range, lat_range, time_range)` | Download OSCAR surface currents from NOAA ERDDAP |

**Requires** `xarray` and `netcdf4` (`pip install lgr[ocean]`).

---

## `lgr.plotting` — Visualisation

### `plot_metrics`

```python
lgr.plotting.fields.plot_metrics(
    df, xvec, yvec,
    tstep: int = 0,
    metrics: Sequence[str] | None = None,  # default: ftle, lavd, dra, vort
    show_particles: bool = True,
    figsize = (12, 6),
    *, ax = None,
) -> matplotlib.figure.Figure
```

Plot interpolated scalar fields from the `ScalarFields` column.

### `plot_trajectories`

```python
lgr.plotting.trajectories.plot_trajectories(
    trajectories: ndarray,   # (n_particles, n_times, d)
    cmap_name: str = "rainbow",
    *, ax = None,
    figsize = (8, 4),
) -> matplotlib.figure.Figure
```

### `register_colormaps`

```python
lgr.plotting.colormaps.register_colormaps() -> None
```

Register custom LCS colormaps with Matplotlib (idempotent). Available
maps: `gray2hot`, `gray2cool`, `gray2blue`, `gray2red`, `b2r_black`,
`highContrast_b2r_black`, `highContrast_b2r_white`, `cool2gray2hot`
(plus `_r` reversed variants).

### Colormap utilities

| Function | Description |
|----------|-------------|
| `invert_cmap(name)` | Return an RGB-inverted copy |
| `stitch_colormaps(data, cm1, cm2, stitch_at)` | Join two colormaps at a data-dependent midpoint |

---

## Extension guide

Every major subsystem is built around an abstract base class. To add a new
component, subclass the ABC and (optionally) register it:

```python
from lgr.regression import RegressionKernel

class MyKernel(RegressionKernel):
    @property
    def name(self) -> str:
        return "my_kernel"

    def __call__(self, X0, X1):
        # Custom Jacobian estimation logic
        return X1 @ np.linalg.pinv(X0)
```

```python
from lgr.flows import FlowBase
from lgr.flows.registry import register_flow

@register_flow
class MyFlow(FlowBase):
    _name = "my_flow"

    @property
    def name(self): return self._name

    @property
    def dim(self): return 2

    def velocity(self, state, t):
        return np.array([-state[1], state[0]])
```

| Extension point | ABC | Decorator |
|-----------------|-----|-----------|
| Jacobian estimation | `RegressionKernel` | — |
| LCS metrics | `LagrangianMetric` | `@register_metric` |
| Flow models | `FlowBase` | `@register_flow` |
| Interpolation | `Interpolator` | — |
| Data sources | `OceanDataSource` | — |
