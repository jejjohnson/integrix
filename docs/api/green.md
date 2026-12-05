# Green's functions

For a linear differential operator $\mathcal{L}$ the Green's function solves $\mathcal{L} G(\cdot, \vect{x}') = \delta(\cdot - \vect{x}')$, and the response to a source $f$ is the integral operator $u(\vect{x}) = \int G(\vect{x}, \vect{x}') f(\vect{x}') \mathrm{d}\vect{x}'$. In free space, with $r = \lVert \vect{x} - \vect{x}' \rVert$, integrix ships three.

| Operator | D | $G(r)$ | Name |
| --- | --- | --- | --- |
| $-\nabla^2$ | 2 | $-\frac{1}{2\pi} \ln r$ | `PoissonGreen(2)` |
| $-\nabla^2$ | 3 | $\frac{1}{4\pi r}$ | `PoissonGreen(3)` |
| $\kappa^2 - \nabla^2$ | 2 | $\frac{1}{2\pi} K_0(\kappa r)$ | `ScreenedPoissonGreen(2, κ)` |
| $\kappa^2 - \nabla^2$ | 3 | $\frac{1}{4\pi r} e^{-\kappa r}$ | `ScreenedPoissonGreen(3, κ)` |
| $\partial_t - K \nabla^2$ | D | $(4\pi K t)^{-D/2} e^{-r^2 / (4 K t)}$ | `HeatGreen(D, K, t)` |

$K_0$ is the modified Bessel function of the second kind. The screened-Poisson rows are the Matérn link: the field with $(\kappa^2 - \nabla^2) x = w$ for white noise $w$, which gaussx's `spde_precision` discretises, has covariance $G \star G$.

Each kernel is a `KernelLike` with a `cell_average`, the kernel averaged over a cell centred on the source. `green_operator` builds the `IntegralOperator` $u(\vect{x}_i) = \sum_j G(\vect{x}_i, \vect{s}_j) w_j f_j$ and, given `cell_size`, puts the cell average where a target coincides with a node, where a singular kernel is infinite. The cell averages are exact for the Poisson kernel (over a rectangle in 2-D, $\langle \ln r \rangle = \ln h - \frac{1}{2} \ln 2 - \frac{3}{2} + \frac{\pi}{4}$ for a square of side $h$, and over a box in 3-D) and for the heat kernel (a product of error functions); for the screened kernel they add the bounded remainder at $r = 0$ to the Poisson average, which is accurate to $O((\kappa h)^2)$.

Singular quadrature stops at that diagonal cell average (geostack's open question GS-O3): every other entry is the point value of the kernel. With targets on the nodes and a smooth source, a manufactured 2-D Poisson solution converges at second order in the cell size; a target within a cell of a node but not on it sees the singularity unaveraged and loses that order, which the tests show. Kernels with physics parameters, such as the Gaussian plume, stay with their physics in plumax. The design is [`missing_operators.md`](https://github.com/jejjohnson/geostack/blob/main/docs/design/missing_operators.md) in geostack.

::: integrix.green
