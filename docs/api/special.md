# Special functions

`exprel` is the integral $\int_0^1 e^{x s} \mathrm{d}s = (e^x - 1) / x$. The closed form is 0/0 at $x = 0$ and loses its digits near it, so quantiles of the generalised Pareto law, mean transmittances and exponential time steps each need the same series; this is the one copy. The name and the limits are those of `scipy.special.exprel`.

::: integrix.special
