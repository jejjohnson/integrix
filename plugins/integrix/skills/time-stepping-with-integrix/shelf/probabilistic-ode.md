# Probabilistic ODE solvers

Role: ① primitive (`role-ladder`, `references/primitive.md`).
Unit: marches.

Open this when a solver needs the state and its first q time derivatives at the start of an initial-value problem, as an ODE filter or a Taylor-series method does, and only the state is given.

## Names

It lives in `integrix.march`.

| Name | What it is |
|---|---|
| `taylor_coefficients(vector_field, x0, t0, *, order, args=None)` | The `(order + 1, D_x)` array `[x₀; x⁽¹⁾(t₀); …; x⁽q⁾(t₀)]` for `ẋ = f(t, x, args)`, by Taylor mode (`jax.experimental.jet`), one call per order. Row `k` is the derivative itself, not divided by `k!`. |

## Use it

```python
import jax.numpy as jnp

from integrix.march import taylor_coefficients


def lorenz63(t, x, args):
    sigma, rho, beta = 10.0, 28.0, 8.0 / 3.0
    return jnp.stack(
        [sigma * (x[1] - x[0]), x[0] * (rho - x[2]) - x[1], x[0] * x[1] - beta * x[2]]
    )


derivs = taylor_coefficients(lorenz63, jnp.ones(3), 0.0, order=4)  # (5, 3)
assert jnp.allclose(derivs[1], lorenz63(0.0, jnp.ones(3), None))
```

## Rules

- The vector field takes `(t, x, args)`, as `integrix.march.run` and diffrax do, and `x0` is a vector.
- Rows are derivatives, not Taylor coefficients: divide row `k` by `k!` for the coefficient.
- The cost is `order` calls of `jet`, each polynomial in the order. Without `jax.experimental.jet` it falls back to nested `jax.jvp`, whose cost grows exponentially with the order.
- It runs under `jit` and `grad`; the result keeps `x0`'s dtype.
