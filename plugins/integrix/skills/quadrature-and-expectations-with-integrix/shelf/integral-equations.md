# Integral equations of the second kind

Role: ② strategy (`role-ladder`, `references/strategy.md`).
Unit: integrals.

Open this when the unknown appears both outside and inside an integral, u(x) − λ ∫ k(x, s) u(s) dμ(s) = f(x): a radiative-transfer source function, a renewal equation, a boundary integral equation, or a smoothing problem written as an integral equation.

## Names

All of them live in `integrix.operator`.

| Name | What it is |
|---|---|
| `solve_second_kind(kernel, rule, rhs, coupling, *, solver=None, symmetric=False, positive_definite=False)` | Solves u − λ𝒦u = f at the rule's nodes by the quadrature method, matrix-free with GMRES (CG only when `positive_definite`), with implicit gradients through lineax. |
| `SecondKindSolution` | The result: `operator`, `coupling`, `values` at the nodes and `rhs`; `.at(points)` is the Nyström interpolant u(x) = f(x) + λ ∑ⱼ k(x, sⱼ) wⱼ uⱼ. |

## Use it

```python
import jax
import jax.numpy as jnp
from functax.quad import gauss_legendre

from integrix.operator import SecondKindSolution, solve_second_kind


class Gaussian:
    def pairwise(self, x, s):
        return jnp.exp(-jnp.sum((x - s) ** 2))


def cosine(x):
    return jnp.cos(jnp.pi * x[0])


# u − ½ ∫₀¹ exp(−(x − s)²) u(s) ds = cos πx, with 8 and 32 Gauss–Legendre nodes
coarse = solve_second_kind(Gaussian(), gauss_legendre(8, (0.0, 1.0)), cosine, 0.5)
fine = solve_second_kind(Gaussian(), gauss_legendre(32, (0.0, 1.0)), cosine, 0.5)
assert isinstance(coarse, SecondKindSolution)
points = jnp.linspace(0.0, 1.0, 11)[:, None]
assert jnp.allclose(coarse.at(points), fine.at(points), atol=1e-10)

# the kernel is symmetric and positive, and λ < 0 keeps the system definite: CG
definite = solve_second_kind(
    Gaussian(),
    gauss_legendre(8, (0.0, 1.0)),
    cosine,
    -0.5,
    symmetric=True,
    positive_definite=True,
)
assert definite.values.shape == (8,)

# gradients through the solve, in λ
slope = jax.grad(
    lambda lam: (
        solve_second_kind(Gaussian(), gauss_legendre(8, (0.0, 1.0)), cosine, lam)
        .at(points)
        .sum()
    )
)(0.5)
assert jnp.isfinite(slope)
```

## Rules

- `rhs` maps one point (D,) to a scalar, as `KernelLike.pairwise` does; `at` takes points as rows (P, D).
- `positive_definite=True` without `symmetric=True` raises `ValidationError` (a `ValueError`): CG applies only to the symmetrised system, and only when it is definite, which holds for a positive semi-definite kernel when λ ≤ 0 or λ < 1/ρ(W^(1/2) K W^(1/2)). A symmetric system that is not promised definite is solved by GMRES.
- A solve that fails raises `integrix.ConvergenceError` (a `RuntimeError`) when called eagerly; under `jax.jit` the same failure raises through `equinox.error_if`.
- With a Gauss rule and a smooth kernel the interpolant converges spectrally; the trapezoid rule converges at second order.
- The first-kind equation 𝒦u = f is ill-posed; regularise it with argminax or vardax.
