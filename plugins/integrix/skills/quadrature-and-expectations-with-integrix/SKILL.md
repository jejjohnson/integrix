---
name: quadrature-and-expectations-with-integrix
description: Integrate in JAX with integrix — weights against samples or an integrand over one axis or several with masks and NaN handling, band-weighted means, log-integrals, running integrals forward and reverse, adaptive Gauss–Kronrod, tanh–sinh and Romberg quadrature with an error estimate under jit, and Monte Carlo, quasi-Monte Carlo and importance-sampling expectations with a standard error and weight diagnostics. Use when a task sums samples against quadrature weights, integrates over a spectrum, a column, an area or a sphere, needs a cumulative integral such as optical depth, integrates a function to a tolerance, or averages over draws, in a project that uses (or could use) integrix.
---

# Quadrature and expectations with integrix

integrix computes one integral, I = ∫ f dμ. This skill covers the two ways that do not step in time: a rule sums weights against samples, I ≈ ∑ₙ wₙ f(xₙ), and a scan builds the running integral Fₖ.
Adaptive rules and expectations are the same sum with the nodes chosen for you: to a tolerance, or by drawing.

It covers the primitives and strategies of integrix's quadrature, in the vocabulary of the `role-ladder` skill.
Time stepping, where the integrand depends on the solution, is in `integrix:time-stepping-with-integrix`.

## The contract

- A rule is data, nodes and weights, and comes from functax (`functax.quad`); a tuple of 1-D rules is a tensor rule, and a plain array is taken as the weights.
- `integrate(rule, values_or_fn)` returns an `Integral`: read `.value`; `.error` is `None` and `.converged` is true for a plain rule.
- An adaptive rule is called as `rule(fn, lower, upper, args=...)` and returns an `Integral` with `.error` and `.converged` filled in. It never raises on a missed tolerance.
- An expectation returns an `Expectation` with `.value` and `.standard_error`.
- Every call is batched over the axes it does not integrate, and runs under `jit`, `vmap` and `grad`. The library never jits: you do, once, at the top.

## Which one

| You have | You want | Use |
|---|---|---|
| Samples on nodes | the integral | `integrix.rule.integrate` |
| Samples and a weight function | the weighted mean | `integrix.rule.weighted_mean` |
| Log-values that underflow | the log-integral | `integrix.rule.log_integrate` |
| Samples along an axis | the integral up to every node | `integrix.scan.cumulative` |
| An integrand, finite interval | a tolerance | `integrix.adapt.GaussKronrod` |
| An integrand, singular end or infinite limit | a tolerance | `integrix.adapt.TanhSinh` |
| A smooth integrand | a tolerance | `integrix.adapt.Romberg` |
| Draws from the distribution | 𝔼[f] | `integrix.expect.monte_carlo` |
| A few dimensions on the unit cube | 𝔼[f], lower variance | `integrix.expect.qmc` |
| Draws from another distribution | 𝔼[f] under the target | `integrix.expect.importance` |

## Worked example

```python
import jax
import jax.numpy as jnp
from functax.quad import trapezoid

from integrix.adapt import GaussKronrod
from integrix.rule import integrate, weighted_mean
from integrix.scan import cumulative

# a column of absorber on 40 levels, and its spectrum on 200 wavelengths
height = jnp.linspace(0.0, 20.0, 40)  # km
wavelength = jnp.linspace(1.6, 1.7, 200)  # µm
density = jnp.exp(-height / 8.0)  # (40,)
cross_section = 0.05 * (1.0 + jnp.cos(200.0 * wavelength) ** 2)  # (200,)
levels = trapezoid(height)

# the column amount: one integral over height
column = integrate(levels, density).value
assert jnp.allclose(column, 8.0 * (1.0 - jnp.exp(-2.5)), rtol=1e-3)

# optical depth from the top down to every level, for every wavelength
extinction = cross_section[:, None] * density[None, :]  # (200, 40)
tau = cumulative(levels, extinction, reverse=True)  # (200, 40)
assert jnp.allclose(tau[:, 0], cross_section * column, rtol=1e-5)
transmittance = jnp.exp(-tau[:, 0])  # (200,)

# what an instrument band sees: the mean transmittance under its response
response = jnp.exp(-0.5 * ((wavelength - 1.65) / 0.01) ** 2)
band = weighted_mean(trapezoid(wavelength), transmittance, weight=response)
assert 0.0 < float(band) < 1.0


# the gradient with respect to the amount of absorber flows through all three
def band_transmittance(scale):
    tau = cumulative(levels, scale * extinction, reverse=True)[:, 0]
    return weighted_mean(trapezoid(wavelength), jnp.exp(-tau), weight=response)


assert float(jax.grad(band_transmittance)(1.0)) < 0.0

# the same column from the density as a function, to a tolerance
adaptive = GaussKronrod(rtol=1e-6)(lambda z: jnp.exp(-z / 8.0), 0.0, 20.0)
assert bool(adaptive.converged)
assert jnp.allclose(adaptive.value, 8.0 * (1.0 - jnp.exp(-2.5)), rtol=1e-5)
```

## Don't write it

| Don't write | Use |
|---|---|
| `jnp.trapezoid(f, x)` or `jnp.sum(w * f, axis=...)` | `integrate(rule, f).value` |
| `jnp.sum(w * R * L) / jnp.sum(w * R)` | `weighted_mean(rule, L, weight=R)` |
| `jnp.nansum` or `jnp.where(mask, f, 0.0)` before a sum | `where=` and `nan_policy="omit"` |
| `jax.scipy.special.logsumexp(jnp.log(w) + log_f)` | `log_integrate(rule, log_f)` |
| `jnp.cumsum` of trapezoid increments, or a flipped `cumsum` | `cumulative(rule, f, reverse=...)` |
| `scipy.integrate.quad`, `quadax.quadgk` in a traced model | `GaussKronrod()(fn, a, b)` |
| `jnp.mean(f(draws))` with a hand-made standard error | `monte_carlo(fn, draws)` |
| Hand-coded Gauss nodes or `cos(lat)` weights | a rule from `functax.quad` |

## The shelf

Each entry is one file with the names it covers, a worked example and the rules.
Open the one the task needs; do not read them all.

<!-- shelf:begin -->
| Role | Entry | Covers | Names |
|---|---|---|---|
| ① primitive | [Sums against a rule](shelf/rules-and-weights.md) | an integral as weights against samples over one axis or several, the mean under a weight function, the log-integral, and the result they return | 4 |
| ① primitive | [Running integrals](shelf/running-integrals.md) | the cumulative integral along one axis, from either end, from samples or from an integrand to a tolerance | 2 |
| ② strategy | [Adaptive quadrature](shelf/adaptive-quadrature.md) | an integrand integrated to a tolerance with an error estimate: peaked, smooth, singular at an end, or on an infinite interval | 3 |
| ② strategy | [Expectations](shelf/expectations.md) | an expectation with its standard error by Monte Carlo, quasi-Monte Carlo or importance sampling, the diagnostics and resampling of importance weights, and log-expectations of heavy-tailed integrands | 13 |
| ① primitive | [Kernel means](shelf/kernel-means.md) | integrals of a kernel against a measure (a box, a weighted box, a sphere, samples or a Gaussian): kernel means, the initial error, the kernel-mean protocol of closed forms, and the kernel expectations Ψ₀, Ψ₁ and Ψ₂ of an uncertain Gaussian input | 10 |
| ① primitive | [Integral operators](shelf/integral-operators.md) | a kernel summed against a rule at any target points without forming the kernel matrix, its transpose and L² adjoint, a lineax view, the FFT form on a regular grid, and causal (Volterra) operators with memory | 4 |
| ② strategy | [Integral equations of the second kind](shelf/integral-equations.md) | a Fredholm equation of the second kind solved by the quadrature method on a rule, its Nyström interpolant, and gradients through the solve | 2 |
| ① primitive | [Green's functions](shelf/greens-functions.md) | the free-space Green's functions of the Poisson, screened-Poisson and heat equations as kernels, their averages over a cell, and the Green's operator that applies one to a field of sources | 4 |
| ① primitive | [Special functions](shelf/special-functions.md) | (eˣ − 1)/x = ∫₀¹ e^{xs} ds without the cancellation near x = 0, with its limits and a finite gradient | 1 |
| ② strategy | [Bayesian quadrature](shelf/bayesian-quadrature.md) | an integral from a few expensive evaluations with a posterior standard deviation, and the worst-case error of any rule against a measure | 2 |
| setup | [Errors, the version and what to install](shelf/errors-and-installs.md) | the three exceptions, which checks still run under jit, the version string and the packages integrix brings with it | 7 |
<!-- shelf:end -->

## Before you finish

- Does every weighted sum go through `integrate`, `weighted_mean` or `log_integrate`, with the rule from functax?
- Is `.value` read from each `Integral`, and `.converged` checked after each adaptive rule?
- Is each mask passed as `where=`, not multiplied in?
- Is each estimate from draws reported with its standard error?

<!-- skill-tree:begin · generated by geostack scripts/skill_tree.py; do not edit by hand -->
## Builds on

Each card below says what a library under this skill guarantees.
A card is enough to call it.
Load a skill only when its card's last line applies.

### functax · base dependency · 2 of 10 units

#### Interpolation · ① ②, setup · skill `functax:interpolation-with-functax`

- **Provides.** Interpolation as a scheme frozen into a plan: f̂(X*) = H 𝒮(y), with the adjoint 𝒮ᵀ Hᵀ written by hand.
- **Nouns.** Schemes `functax.interp.Nearest`, `functax.interp.Linear`, `functax.interp.Cubic`, `functax.interp.BSpline`, `functax.interp.Tensor`, `functax.interp.Conservative`, `functax.interp.Binning`, `functax.interp.RBF`, `functax.interp.Kriging`; the result is a `functax.interp.Plan`.
- **Verbs.** `plan = scheme.plan(source, target)`, then `plan(field)` and `plan.adjoint(residual)`; `plan.operator()` is a lineax operator, `plan.derivative(axis)` reads a derivative, `scheme.fit(source, data)` gives a field read at targets chosen inside the trace.
- **Adverbs.** `policies=functax.interp.Policies(outside=..., missing=..., boundary=..., extent=...)`; `plan.valid` marks the targets the plan could read.
- **Keep.** Build a plan once, outside `jit`, and call it on many fields; a field is flattened to `(..., N)` in the source's row-major order.
- **Never.** Write a `searchsorted`, a gather with hand-made weights or a scatter-add for the adjoint; never differentiate through a plan's construction when `plan.adjoint` is what you need.
- **One rung down.** Open `functax:interpolation-with-functax` to choose a scheme, set the policies, regrid conservatively, krige or write a new scheme.

#### Quadrature · ⓪ ① · skill `functax:bases-quadrature-and-transforms`

- **Provides.** Quadrature rules as data: nodes and weights, with ∫ g ≈ ∑ₙ wₙ g(xₙ).
- **Nouns.** `functax.quad.Rule`, `functax.quad.SphereRule`, `functax.quad.CurveRule`, each with `.nodes` and `.weights`.
- **Verbs.** On an interval: `functax.quad.gauss_legendre`, `functax.quad.clenshaw_curtis`, `functax.quad.trapezoid`, `functax.quad.simpson`. On the sphere: `functax.quad.sphere_gauss_legendre`, `functax.quad.sphere_healpix`, `functax.quad.sphere_latlon`, `functax.quad.sphere_fibonacci`. On a grid's cells: `functax.quad.cell_area`. Along a transect: `functax.quad.polyline`.
- **Adverbs.** `interval=(a, b)` on the 1-D rules; `radius=` on the sphere rules; `sphere_radius=` and `unit=` on `functax.quad.cell_area` for a lon/lat grid.
- **Keep.** A rule only holds nodes and weights: you evaluate the integrand at `rule.nodes` and contract with `rule.weights`.
- **Never.** Hard-code Gauss nodes, or weight a lon/lat grid by `cos(lat)` by hand: the sphere rules carry exact cell areas.
- **One rung down.** Open `functax:bases-quadrature-and-transforms` to choose a rule for an accuracy, or to integrate a flux across a curve with its normals.

### gaussx · base dependency · 2 of 7 units

#### State space · ③ ④ · skill `gaussx:gaussians-and-recipes`

- **Provides.** Linear-Gaussian state-space models: SDE kernels, their discretisation, filters, smoothers and site updates.
- **Nouns.** `gaussx_infer.MaternSDE`, `gaussx_infer.PeriodicSDE`, `gaussx_infer.SumSDE`, `gaussx_infer.ProductSDE`; `gaussx_infer.FilterState`; `gaussx_infer.GaussianSites`.
- **Verbs.** `gaussx_infer.discretize_mfd(F, Q_c, dt)`; `gaussx_infer.kalman_filter`, `gaussx_infer.rts_smoother`; `gaussx_infer.parallel_kalman_filter`, `gaussx_infer.parallel_rts_smoother`; `gaussx_infer.nonlinear_kalman_filter`; `gaussx_infer.cvi_update_sites`.
- **Adverbs.** `solver=` on the filter and the smoother; `mask=` for missing observations; an integrator for the nonlinear filter.
- **Keep.** The filter predicts before each update, so `observations[0]` observes the first predicted state; `rts_smoother` takes the `FilterState` the filter returned.
- **Never.** Write a predict and update loop or a backward pass by hand.
- **One rung down.** Open `gaussx:gaussians-and-recipes` and its `kalman`, `nonlinear-filtering` or `sde-kernels` entry to add a model or a filter variant.

#### Quadrature · ② to ④ · skill `gaussx:gaussians-and-recipes`

- **Provides.** Expectations of a function under a Gaussian, and the likelihoods they are taken of.
- **Nouns.** `gaussx_infer.GaussianState(mean, cov)`; `gaussx_infer.GaussianLikelihood`, `gaussx_infer.PoissonLikelihood`, `gaussx_infer.BernoulliLikelihood`, `gaussx_infer.StudentTLikelihood`.
- **Verbs.** `gaussx_infer.expected_log_likelihood(likelihood, state, integrator)`, `gaussx_infer.elbo`, `gaussx_infer.mean_expectation(fn, state, integrator)`, `gaussx_infer.moment_match`, `gaussx_infer.ep_tilted_moments`.
- **Adverbs.** The integrator: `gaussx_infer.GaussHermiteIntegrator`, `gaussx_infer.UnscentedIntegrator`, `gaussx_infer.CubatureIntegrator`, `gaussx_infer.TaylorIntegrator`, `gaussx_infer.MonteCarloIntegrator`.
- **Keep.** Only `gaussx_infer.GaussianLikelihood` has a closed form; every other likelihood needs an integrator, and a function above gaussx takes it as an argument.
- **Never.** Write Gauss–Hermite or sigma points and weights by hand; use Gauss–Hermite on a long vector, where it costs `order ** N` points.
- **One rung down.** Open `gaussx:gaussians-and-recipes` and its `likelihoods`, `integrators` or `expectations` entry to write a new likelihood.

Used by (pointers, not skills to load): filterax, gridax, plumax, pyrox, sesmax, tracerax, vardax.

<!-- skill-tree:end -->
