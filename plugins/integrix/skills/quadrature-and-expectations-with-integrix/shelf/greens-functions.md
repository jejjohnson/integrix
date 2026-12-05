# Green's functions

Role: ① primitive (`role-ladder`, `references/primitive.md`).
Unit: integrals.

Open this when a source field must be turned into the field it drives through a free-space Green's function: a potential from a charge or vorticity distribution (−∇²), a screened response or a Matérn-type smoother (κ² − ∇²), or a diffused field after a time t (∂_t − K∇²).

## Names

All of them live in `integrix.green`. Each kernel is a `KernelLike` with `pairwise(x, x′)` and `cell_average(cell_size)`.

| Name | What it is |
|---|---|
| `PoissonGreen(dim)` | G = −(1/2π) ln r in 2-D, 1/(4π r) in 3-D; infinite at r = 0, with exact cell averages over a rectangle or a box. |
| `ScreenedPoissonGreen(dim, inverse_length)` | G = K₀(κr)/(2π) in 2-D, e^(−κr)/(4π r) in 3-D; its cell average is the Poisson one plus the bounded remainder at r = 0, good to O((κh)²). |
| `HeatGreen(dim, diffusivity, time)` | G = (4πKt)^(−D/2) e^(−r²/(4Kt)) in any dimension, with an exact (erf) cell average. |
| `green_operator(kernel, rule, targets=None, *, cell_size=None)` | The `IntegralOperator` u(xᵢ) = ∑ⱼ G(xᵢ, sⱼ) wⱼ fⱼ, targets on the nodes by default, with the cell average where a target coincides with a node. |

## Use it

```python
import jax.numpy as jnp
from functax.quad import Rule

from integrix.green import HeatGreen, PoissonGreen, ScreenedPoissonGreen, green_operator

# a 32 × 32 grid of cells on [−1, 1]², a Gaussian source of unit mass
cells, side = 32, 2.0 / 32
centres = -1.0 + side * (jnp.arange(cells) + 0.5)
x, y = jnp.meshgrid(centres, centres, indexing="ij")
grid = Rule(jnp.stack([x, y], -1), jnp.full((cells, cells), side**2))
source = jnp.exp(-(x**2 + y**2) / (2 * 0.15**2)) / (2 * jnp.pi * 0.15**2)

# −∇²u = f, with the cell average on the diagonal
poisson = green_operator(PoissonGreen(2), grid, cell_size=jnp.array([side, side]))
potential = poisson(source.reshape(-1))
assert potential.shape == (cells * cells,) and bool(jnp.all(jnp.isfinite(potential)))

# the screened response is smaller than the free one everywhere
screened = green_operator(
    ScreenedPoissonGreen(2, 4.0), grid, cell_size=jnp.array([side, side])
)
assert bool(jnp.all(screened(source.reshape(-1)) < potential + 1.0))

# the heat kernel keeps the mass of what it diffuses
diffuse = green_operator(HeatGreen(2, 0.1, 0.05), grid)
assert jnp.allclose(jnp.sum(diffuse(source.reshape(-1))) * side**2, 1.0, atol=1e-3)
```

## Rules

- `cell_size` is needed whenever a singular kernel meets a target on a node; without it that entry is infinite.
- Singular quadrature stops at the diagonal cell average: every other entry is the point value G(xᵢ, sⱼ). With targets on the nodes and a smooth source the result is second order in the cell size; a target within a cell of a node but not on it loses that order.
- The kernels have no physics parameters beyond a length, a diffusivity and a time; the Gaussian plume kernel is plumax's.
- Pass a kernel's parameters as arrays to differentiate through them: they are leaves of the kernel module.
