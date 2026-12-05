# Bayesian quadrature

Role: ② strategy (`role-ladder`, `references/strategy.md`).
Unit: integrals.

Open this when each evaluation of the integrand is expensive (a radiative-transfer run per wavelength, a model run per parameter) and only a handful of nodes is affordable: Monte Carlo's standard error is useless at that size, while Bayesian quadrature returns the integral with a posterior standard deviation from the same few values.

## Names

Both live in `integrix.expect`; the measures and kernel means they use are in the "Kernel means" entry.

| Name | What it is |
|---|---|
| `bayes_quad(kernel, measure, nodes, values, *, rule=None, jitter=1e-10)` | 𝔼[I ∣ g] = zᵀ K⁻¹ g and √𝕍[I ∣ g] = √(∬ k dΠ dΠ − zᵀ K⁻¹ z), as an `Expectation` with `n_samples = N`. |
| `rule_error(kernel, measure, nodes, weights, *, rule=None)` | e(w) = √(∬ k dΠ dΠ − 2 wᵀ z + wᵀ K w), the worst-case error of the rule ∑ₙ wₙ g(xₙ) over the unit ball of the kernel's RKHS. |

## Use it

```python
import jax.numpy as jnp
import numpy as np

from integrix.expect import Box, Expectation, bayes_quad, rule_error


class Matern52:
    """σ² (1 + a + a²/3) exp(−a), a = √5 r / ℓ, with ℓ = 0.3 and σ² = 1."""

    def pairwise(self, x, x_prime):
        squared = jnp.sum((x - x_prime) ** 2)
        r = jnp.sqrt(jnp.where(squared > 0, squared, 1.0)) * (squared > 0)
        a = jnp.sqrt(5.0) * r / 0.3
        return (1.0 + a + a**2 / 3.0) * jnp.exp(-a)


def integrand(x):
    return jnp.sin(3.0 * x[:, 0]) + 1.0


# the band average of g over [0, 2] from eight evaluations
band = Box(jnp.array([0.0]), jnp.array([2.0]))
nodes = jnp.linspace(0.0, 2.0, 8)[:, None]
result = bayes_quad(Matern52(), band, nodes, integrand(nodes))
assert isinstance(result, Expectation) and result.n_samples == 8

# the exact average is 1 + (1 − cos 6) / 6
exact = 1.0 + (1.0 - np.cos(6.0)) / 6.0
assert abs(result.value - exact) < 3 * result.standard_error

# score the trapezoid rule at the same nodes against the same kernel
trapezoid = jnp.full(8, 1.0 / 7.0).at[jnp.array([0, 7])].set(0.5 / 7.0)
assert rule_error(Matern52(), band, nodes, trapezoid) > result.standard_error
```

## Rules

- The prior is a zero-mean GP with kernel k: choose the kernel's lengthscale and variance for the integrand (by marginal likelihood, say), since the standard deviation is only as honest as they are.
- The measure is a probability measure, so the integral is an average; multiply by the volume for ∫ g dx over a box.
- K is ill-conditioned for smooth kernels, so `jitter` adds 10⁻¹⁰ of K's mean diagonal by default; pass `jitter=0.0` to add none.
- `bayes_quad` conditions the joint Gaussian of (g, I) once with `gaussx_infer.conditional`; it never forms K⁻¹.
- With the weights w = K⁻¹ z, `rule_error` equals `bayes_quad`'s standard deviation, so it puts any other rule (trapezoid, Gauss–Legendre, a functax rule) on the same scale.
- Under the Brownian-motion kernel min(x, x′) on [0, 1] the posterior mean is the trapezoid rule through g(0) = 0 (Briol et al. 2019).
