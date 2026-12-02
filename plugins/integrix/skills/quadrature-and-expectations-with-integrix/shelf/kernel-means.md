# Kernel means

Role: ① primitive (`role-ladder`, `references/primitive.md`).
Unit: integrals.

Open this when a kernel must be integrated against a measure: the Ψ statistics of a GP at an uncertain input x ~ 𝒩(μ_x, Σ_x), which sparse, variational and latent-variable GPs need.

## Names

All of them live in `integrix.expect`. The Gaussian is a `gaussx.GaussianState` and the rule a gaussx integrator (`GaussHermiteIntegrator`, `UnscentedIntegrator`, `CubatureIntegrator`, `TaylorIntegrator`, `MonteCarloIntegrator`).

| Name | What it is |
|---|---|
| `kernel_expectations(kernel_fn, state, X_train, integrator)` | Ψ₀ = 𝔼[k(x, x)], Ψ₁ᵢ = 𝔼[k(x, xᵢ)] and Ψ₂ᵢⱼ = 𝔼[k(x, xᵢ) k(x, xⱼ)], by a gaussx rule. |
| `compute_psi_statistics(kernel, state, X_train, *, integrator=None)` | The same three, from the kernel's closed form when it has one, otherwise by `kernel_expectations`. |
| `AnalyticalPsiStatistics` | The protocol of a kernel with closed forms: `psi0(state)`, `psi1(state, X_train)` and `psi2(state, X_train)`. |

## Use it

```python
import einx
import gaussx
import jax.numpy as jnp
import lineax as lx

from integrix.expect import (
    AnalyticalPsiStatistics,
    compute_psi_statistics,
    kernel_expectations,
)


def rbf(x, x_prime):
    return jnp.exp(-0.5 * jnp.sum((x - x_prime) ** 2))


covariance = lx.MatrixLinearOperator(0.1 * jnp.eye(2), lx.positive_semidefinite_tag)
state = gaussx.GaussianState(jnp.zeros(2), covariance)
inducing = jnp.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])

# Ψ₀ = 𝔼[k(x, x)] = 1 for an RBF; Ψ₁ and Ψ₂ by Gauss–Hermite
rule = gaussx.GaussHermiteIntegrator(order=10)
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
```

## Rules

- The Gaussian and the rule are gaussx's: integrix adds no Gaussian class and builds no sigma points.
- A point-based rule evaluates the kernel once per point, so no N² × N² array is built; a rule without points (Taylor) goes through `gaussx.mean_expectation`.
- `compute_psi_statistics` raises `ValueError` when the kernel has no closed form and no `integrator` is given.
- These moved from gaussx (integrix#121). The uncertain-input GP predictions built on them live in pyrox-gp.
