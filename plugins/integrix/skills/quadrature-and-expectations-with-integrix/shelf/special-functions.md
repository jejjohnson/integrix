# Special functions

Role: ① primitive (`role-ladder`, `references/primitive.md`).
Unit: integrals.

Open this when (eˣ − 1)/x appears: the quantile of a generalised Pareto law, a mean transmittance over a layer, an exponential time step.

## Names

| Name | What it is |
|---|---|
| `integrix.special.exprel(x)` | (eˣ − 1)/x = ∫₀¹ e^{xs} ds, elementwise, in the dtype of `x`; 1 at 0, 0 at −∞ and +∞ at +∞. |

## Use it

```python
import jax
import jax.numpy as jnp

from integrix.special import exprel

# the mean transmittance (1 − e^−τ)/τ of a layer of optical depth τ
optical_depth = jnp.array([0.0, 1e-9, 0.1, 5.0])
mean_transmittance = exprel(-optical_depth)
assert mean_transmittance[0] == 1.0 and bool(jnp.all(mean_transmittance <= 1.0))

# the gradient is finite at 0
assert jax.grad(exprel)(0.0) == 0.5
```

## Rules

- Never write `jnp.expm1(x) / x` with a `where` of your own: the gradient at 0 is NaN unless both branches get a safe argument.
- The name and the limits are those of `scipy.special.exprel`.
