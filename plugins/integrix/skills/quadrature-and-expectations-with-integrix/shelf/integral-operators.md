# Integral operators

Role: ① primitive (`role-ladder`, `references/primitive.md`).
Unit: integrals.

Open this when a kernel is summed against a rule at many points: a Green's function applied to a source, a kernel layer of a neural operator, a smoother, or a kernel mean at many nodes, (𝒦f)(xᵢ) ≈ ∑ⱼ k(xᵢ, sⱼ) wⱼ f(sⱼ); or a causal operator with memory, (𝒱f)(t) = ∫ k(t, s) f(s) ds up to t, such as a Hawkes intensity.

## Names

All of them live in `integrix.operator`. The kernel is any `integrix.expect.KernelLike` (`pairwise(x, x′)` at one pair of points), and the rule is a functax rule.

| Name | What it is |
|---|---|
| `IntegralOperator(kernel, rule, targets, chunk=1024)` | 𝒦 from the N node values to the M targets, applied in blocks of `chunk` targets so K is never formed; `__call__(values)` batches over leading axes, returns the values' dtype, and recomputes each block on the backward pass, so reverse mode keeps the same memory; forward mode and Hessians work. |
| `IntegralOperator.adjoint(residual)` | The transpose (K W)ᵀ r, gⱼ = wⱼ ∑ᵢ k(xᵢ, sⱼ) rᵢ. |
| `IntegralOperator.weighted_adjoint(residual, target_weights)` | The L² adjoint on a target rule, gⱼ = ∑ᵢ k(xᵢ, sⱼ) vᵢ rᵢ. |
| `IntegralOperator.operator()` | 𝒦 as a `lineax.FunctionLinearOperator`, for solves and their gradients. |
| `VolterraOperator(scale, decay)` | (𝒱f)(t) = ∫_{t₀}^t α e^(−β(t − s)) f(s) ds as an associative scan of its one-state recursion, exact between irregular times for piecewise-linear samples, O(T) work with pairwise sums, β ≥ 0; `.atoms(times, masses)` applies it to point masses just before each time. |
| `causal_quadrature(kernel, times, values)` | The dense O(T²) causal trapezoid quadrature for any kernel, the fallback when the kernel has no recursive form. |
| `convolution(kernel, grid, *, boundary="constant")` | 𝒦 on a regular grid by FFT for a kernel with `is_translation_invariant = True` (`"constant"` or `"wrap"`); any other kernel gets a dense `IntegralOperator`. |

## Use it

```python
import jax.numpy as jnp
from functax.quad import gauss_legendre, trapezoid

from integrix.expect import Box, kernel_mean
from integrix.operator import (
    IntegralOperator,
    VolterraOperator,
    causal_quadrature,
    convolution,
)


class RBF:
    is_translation_invariant = True

    def pairwise(self, x, x_prime):
        return jnp.exp(-0.5 * jnp.sum((x - x_prime) ** 2) / 0.2**2)


# 𝒦 1 under U[0, 1] is the kernel mean
targets = jnp.linspace(0.0, 1.0, 50)[:, None]
operator = IntegralOperator(RBF(), gauss_legendre(32, (0.0, 1.0)), targets, chunk=16)
box = Box(jnp.array([0.0]), jnp.array([1.0]))
assert jnp.allclose(
    operator(jnp.ones(32)), kernel_mean(RBF(), box, targets), atol=1e-12
)

# the dot-product test of the transpose
values = jnp.cos(jnp.arange(32.0))
residual = jnp.sin(jnp.arange(50.0))
assert jnp.allclose(
    jnp.dot(operator(values), residual), jnp.dot(values, operator.adjoint(residual))
)

# on a regular grid the FFT form equals the dense operator
grid = trapezoid(jnp.linspace(0.0, 1.0, 65))
fft = convolution(RBF(), grid)
dense = IntegralOperator(RBF(), grid, grid.nodes[:, None])
assert jnp.allclose(fft.mv(jnp.cos(grid.nodes)), dense(jnp.cos(grid.nodes)), atol=1e-12)

# an exponential Hawkes intensity λ(t⁻) = μ + ∑_{τⱼ < t} α e^(−β(t − τⱼ)) at the events
events = jnp.array([0.3, 0.9, 2.6])
excitation = VolterraOperator(0.8, 1.7).atoms(events, jnp.ones(3))
assert jnp.allclose(excitation[1], 0.8 * jnp.exp(-1.7 * 0.6))

# the scan against the dense causal quadrature, on samples of f
times = jnp.linspace(0.0, 4.0, 401)


class Exponential:
    def pairwise(self, t, s):
        return 1.5 * jnp.exp(-0.8 * jnp.sum(t - s))


scan = VolterraOperator(1.5, 0.8)(times, jnp.sin(times))
dense = causal_quadrature(Exponential(), times, jnp.sin(times))
assert jnp.allclose(scan, dense, atol=1e-4)
```

## Rules

- `kernel.features(x)`, when a kernel has it, switches to the low-rank path φ(x)ᵀ (Φ_sᵀ (w ⊙ f)); it must return exact features, k(x, x′) = φ(x)ᵀ φ(x′).
- A rule with grid-shaped weights (`cell_area`) is read in row-major order: values carry one flat axis of N entries.
- `adjoint` is the plain transpose, which is what reverse mode needs; `weighted_adjoint` is the L² adjoint between the two rules' inner products (W⁻¹ (K W)ᵀ V).
- Wrap `IntegralOperator` in `eqx.filter_jit`, not `jax.jit` on a bound method: the module holds arrays.
- `VolterraOperator.atoms` returns left limits: the mass at tₖ itself is not included, so merging query times with zero mass reads λ(t⁻) anywhere.
- The discretisation is the quadrature method; integrix never calls it `nystrom`, which is kernellib's landmark approximation.
