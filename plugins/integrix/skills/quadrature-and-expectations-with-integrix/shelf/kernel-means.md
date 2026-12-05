# Kernel means

Role: ① primitive (`role-ladder`, `references/primitive.md`).
Unit: integrals.

Open this when a kernel must be integrated against a measure: the kernel means zₙ = ∫ k(x, xₙ) dΠ(x) and the initial error ∬ k dΠ dΠ that Bayesian quadrature needs, or the Ψ statistics of a GP at an uncertain input x ~ 𝒩(μ_x, Σ_x), which sparse, variational and latent-variable GPs need.

## Names

All of them live in `integrix.expect`. A Gaussian measure is a `gaussx_infer.GaussianState`, and its rules are gaussx integrators (`GaussHermiteIntegrator`, `UnscentedIntegrator`, `CubatureIntegrator`, `TaylorIntegrator`, `MonteCarloIntegrator`).

| Name | What it is |
|---|---|
| `Box(lower, upper)` | The uniform probability measure on [l, u]. |
| `WeightedBox(density, lower, upper)` | ρ(x) dx on [l, u], normalised over the box. |
| `Sphere(radius)` | The uniform probability measure on the sphere of radius R in ℝ³, in Cartesian points. |
| `Empirical(samples, weights=None)` | ∑ₛ wₛ δ(x − xₛ) / ∑ₛ wₛ; its kernel means are exact sums. |
| `KernelLike` | Anything with `pairwise(x, x′)`, and optionally the closed forms `gaussian_kernel_mean`, `gaussian_initial_error`, `box_kernel_mean`, `box_initial_error` (a method may raise `NotImplementedError` to fall back). |
| `kernel_mean(kernel, measure, nodes, *, rule=None)` | zₙ = ∫ k(x, xₙ) dΠ(x): a closed form, a sum over points, or Gauss–Legendre split at each node. |
| `initial_error(kernel, measure, *, rule=None)` | ∬ k(x, x′) dΠ(x) dΠ(x′), the variance of the integral before any node. |
| `kernel_expectations(kernel_fn, state, X_train, integrator)` | Ψ₀ = 𝔼[k(x, x)], Ψ₁ᵢ = 𝔼[k(x, xᵢ)] and Ψ₂ᵢⱼ = 𝔼[k(x, xᵢ) k(x, xⱼ)], by a gaussx rule. |
| `compute_psi_statistics(kernel, state, X_train, *, integrator=None)` | The same three, from the kernel's closed form when it has one, otherwise by `kernel_expectations`. |
| `AnalyticalPsiStatistics` | The protocol of a kernel with closed forms: `psi0(state)`, `psi1(state, X_train)` and `psi2(state, X_train)`. |

## Use it

```python
import einx
import gaussx_infer
import jax
import jax.numpy as jnp
import lineax as lx

from integrix.expect import (
    AnalyticalPsiStatistics,
    Box,
    Empirical,
    KernelLike,
    Sphere,
    WeightedBox,
    compute_psi_statistics,
    initial_error,
    kernel_expectations,
    kernel_mean,
)


def rbf(x, x_prime):
    return jnp.exp(-0.5 * jnp.sum((x - x_prime) ** 2))


covariance = lx.MatrixLinearOperator(0.1 * jnp.eye(2), lx.positive_semidefinite_tag)
state = gaussx_infer.GaussianState(jnp.zeros(2), covariance)
inducing = jnp.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])

# Ψ₀ = 𝔼[k(x, x)] = 1 for an RBF; Ψ₁ and Ψ₂ by Gauss–Hermite
rule = gaussx_infer.GaussHermiteIntegrator(order=10)
psi_0, psi_1, psi_2 = kernel_expectations(rbf, state, inducing, rule)
assert jnp.allclose(psi_0, 1.0) and psi_1.shape == (3,) and psi_2.shape == (3, 3)

# Ψ₁ in closed form: σ² det(I + Σ/ℓ²)^{-1/2} exp(−½ (xᵢ − μ)ᵀ (ℓ² I + Σ)⁻¹ (xᵢ − μ))
squared_norms = einx.sum("inducing [dim]", inducing**2)
closed_form = (1.1**-1.0) * jnp.exp(-0.5 * squared_norms / 1.1)
assert jnp.allclose(psi_1, closed_form, rtol=1e-6)

# a plain callable falls back to the rule; an analytical kernel ignores it
same = compute_psi_statistics(rbf, state, inducing, integrator=rule)
assert all(jnp.array_equal(a, b) for a, b in zip(same, (psi_0, psi_1, psi_2)))
assert not isinstance(rbf, AnalyticalPsiStatistics)


# the same kernel as a KernelLike, against the other measures
class RBF:
    def pairwise(self, x, x_prime):
        return rbf(x, x_prime)


kernel = RBF()
assert isinstance(kernel, KernelLike)
# Ψ₁ is the kernel mean under the Gaussian
assert jnp.allclose(kernel_mean(kernel, state, inducing), psi_1, rtol=1e-6)
# ∬ k dΠ dΠ = det(I + 2Σ/ℓ²)^{-1/2} = 1/1.2 for this Gaussian
assert jnp.allclose(initial_error(kernel, state), 1 / 1.2, rtol=1e-10)
square = Box(jnp.zeros(2), jnp.ones(2))
assert kernel_mean(kernel, square, inducing).shape == (3,)
hill = WeightedBox(lambda x: 1.0 + x[0], jnp.zeros(2), jnp.ones(2))
assert kernel_mean(kernel, hill, inducing).shape == (3,)
cloud = Empirical(inducing)
# an empirical measure is an exact average: here the mean of the kernel matrix
gram = jax.vmap(lambda a: jax.vmap(lambda b: rbf(a, b))(inducing))(inducing)
assert jnp.allclose(initial_error(kernel, cloud), jnp.mean(gram))
globe = Sphere(1.0)
assert kernel_mean(kernel, globe, jnp.array([[0.0, 0.0, 1.0]])).shape == (1,)
```

## Rules

- The measures are probability measures, so a kernel mean is an average, not a volume.
- A kernel's closed form wins over any `rule`; a method that raises `NotImplementedError` falls back to numerical integration.
- Without a closed form, a Gaussian or a box is integrated with an m-point rule on [l_d, xₙ_d] and [xₙ_d, u_d] in each dimension (a Gaussian in whitened coordinates cut at ±9), so a Matérn kernel's kink at xₙ costs no accuracy; that is (2m)ᴰ evaluations per node, for a few dimensions. `rule=` takes another rule on [−1, 1], a gaussx integrator for a Gaussian, or a functax sphere rule for a sphere.
- The Gaussian and its sigma-point rules are gaussx's: integrix adds no Gaussian class and builds no sigma points.
- A point-based rule evaluates the kernel once per point, so no N² × N² array is built; a rule without points (Taylor) goes through `gaussx_infer.mean_expectation`.
- `compute_psi_statistics` raises `ValueError` when the kernel has no closed form and no `integrator` is given.
- These moved from gaussx (integrix#121). The uncertain-input GP predictions built on them live in pyrox-gp.
