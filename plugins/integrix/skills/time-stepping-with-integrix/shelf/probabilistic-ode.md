# Probabilistic ODE solvers

Role: ④ algorithm (`role-ladder`, `references/algorithm.md`).
Unit: marches.

Open this when an ODE's solution needs an error estimate from the time stepping (a forecast with error bars, a step size to trust, an ODE inside a likelihood), or when a solver needs the state and its first q time derivatives at the start and only the state is given.

## Names

They live in `integrix.march`.

| Name | What it is |
|---|---|
| `ODEFilter(num_derivatives=4, linearisation="ek1", strategy="filter", calibration="mle", covariance="dense", output_scale=1.0)` | An `AbstractStepper` for `run`: Gaussian filtering of `ξ = [x; ẋ; …; x⁽q⁾]` under a q-times integrated Wiener prior, conditioned on `ẋ − f(t, x) = 0` at each step. `linearisation` is `"ek1"`, `"ek0"` or `"diagonal_ek1"`; `strategy` is `"filter"` or `"smoother"`; `calibration` is `"mle"`, `"dynamic"` or `"none"`; `covariance` is `"dense"`, `"isotropic"` (EK0 only) or `"blockdiag"` (EK0 or diagonal EK1). |
| `ODEFilter.solution(states)` | The posterior from `run`'s saved states: the final MLE scale at every step, and the RTS pass for the smoother. |
| `ODEFilterState` | `mean` (`(q + 1) D_x`, derivative first, so `mean[..., :D_x]` is x), `chol` (in the shape `structure` says), `output_scale`, `num_steps`; `cov` (always dense) and `std` properties; for the smoother, the backward chain `gain`, `offset`, `chol_backward` of `p(ξ_k−1 ∣ ξ_k)`. |
| `taylor_coefficients(vector_field, x0, t0, *, order, args=None)` | The `(order + 1, D_x)` array `[x₀; x⁽¹⁾(t₀); …; x⁽q⁾(t₀)]` for `ẋ = f(t, x, args)`, by Taylor mode (`jax.experimental.jet`), one call per order. Row `k` is the derivative itself, not divided by `k!`. |

## Use it

```python
import diffrax as dfx
import jax.numpy as jnp

from integrix.march import ODEFilter, run, taylor_coefficients


def lorenz63(t, x, args):
    sigma, rho, beta = 10.0, 28.0, 8.0 / 3.0
    return jnp.stack(
        [sigma * (x[1] - x[0]), x[0] * (rho - x[2]) - x[1], x[0] * x[1] - beta * x[2]]
    )


x0 = jnp.ones(3)
derivs = taylor_coefficients(lorenz63, x0, 0.0, order=4)  # (5, 3)
assert jnp.allclose(derivs[1], lorenz63(0.0, x0, None))

# a Gaussian over the solution: mean (K, 12), std (K, 12)
solver = ODEFilter(num_derivatives=3)
states = run(solver, lorenz63, 0.0, x0, 0.01, 100, saveat=dfx.SaveAt(steps=True))
posterior = solver.solution(states)
x_mean, x_std = posterior.mean[:, :3], posterior.std[:, :3]
assert x_mean.shape == (100, 3)
assert bool(jnp.all(x_std > 0.0))

# the smoother keeps p(ξ_k−1 | ξ_k) of every step for a likelihood
smoother = ODEFilter(num_derivatives=3, strategy="smoother")
chain = smoother.solution(
    run(smoother, lorenz63, 0.0, x0, 0.01, 100, saveat=dfx.SaveAt(steps=True))
)
assert chain.gain.shape == (100, 12, 12)
```

## Rules

- The vector field takes `(t, x, args)`, as `integrix.march.run` and diffrax do, and `x0` is a vector.
- `run` returns the forward march; call `solver.solution(states)` on the saved steps for the posterior. With `"mle"` the running scale of a step is the estimate up to it, and `solution` sets the final one everywhere; the smoother needs `saveat=SaveAt(steps=True)`.
- `"ek1"` handles stiff and strongly nonlinear fields; `"ek0"` is cheaper but loses stability at the steps where an explicit method does.
- For a large state, `covariance="isotropic"` (EK0, one shared factor) or `"blockdiag"` (EK0 or diagonal EK1, a factor and a calibrated scale per dimension) costs O(D_x) a step instead of the dense O(D_x³); `chol` then holds a (q + 1)-square factor or one per dimension.
- The mean converges at order q + 1 on smooth problems (the tests measure it for EK0 and EK1); `order` reports q.
- The `"mle"` standard deviation errs on the safe side at fixed steps: normalised errors average to zero, with variance below one. `"dynamic"` re-estimates the scale each step and passes it no gradient.
- Rows of `taylor_coefficients` are derivatives, not Taylor coefficients: divide row `k` by `k!` for the coefficient. Without `jax.experimental.jet` it falls back to nested `jax.jvp`, whose cost grows exponentially with the order.
- Everything runs under `jit` and `grad` (through `args` too) and keeps `x0`'s dtype. Covariances are never formed: each step is gaussx's square-root predict and update in coordinates scaled by the step.
