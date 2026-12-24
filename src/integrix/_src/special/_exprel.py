"""The relative error exponential, (eˣ − 1)/x."""

from __future__ import annotations

import jax.numpy as jnp
from jax.typing import ArrayLike
from jaxtyping import Array, Float


__all__ = ["exprel"]


# below it the series to x⁴/120 is exact to rounding: the first term left out
# is x⁵/720, which is 1.4e-18 at 1e-3
_SERIES_THRESHOLD = 1e-3


def exprel(x: Float[ArrayLike, "*shape"]) -> Float[Array, "*shape"]:
    """The relative error exponential (eˣ − 1)/x, stable near x = 0.

    exprel(x) = (eˣ − 1)/x = ∫₀¹ e^{xs} ds = ∑ₖ xᵏ/(k + 1)!,

    the sum over k = 0, 1, 2, …, with the limits exprel(0) = 1, exprel(−∞) = 0
    and exprel(+∞) = +∞. The name and the convention are SciPy's.

    Algorithm:
        1. For |x| < 10⁻³, sum the series to x⁴/120.
        2. Elsewhere divide ``expm1(x)`` by x, which is accurate to rounding.
        3. Each branch is evaluated on a safe argument where it is not used, so
           the gradient, exprel′(0) = ½, never sees 0/0.

    Args:
        x: x, real, of any shape.

    Returns:
        exprel(x), in the dtype of ``x``.

    References:
        SciPy, ``scipy.special.exprel``.

    Examples:
        >>> import jax
        >>> import jax.numpy as jnp
        >>> from integrix.special import exprel
        >>> exprel(jnp.array([-jnp.inf, 0.0, jnp.inf])).tolist()
        [0.0, 1.0, inf]
        >>> bool(jnp.isclose(exprel(1.0), jnp.e - 1.0))
        True

        The gradient is finite where the closed form is 0/0:

        >>> bool(jnp.isclose(jax.grad(exprel)(0.0), 0.5))
        True
    """
    x = jnp.asarray(x)
    is_small = jnp.abs(x) < _SERIES_THRESHOLD
    is_infinite = jnp.isposinf(x)

    # --- the closed form ---
    # x, or 1 where this branch is not used, so it never sees 0/0 or ∞/∞
    safe = jnp.where(is_small | is_infinite, 1.0, x)
    # (eˣ − 1)/x
    closed = jnp.expm1(safe) / safe

    # --- the series ---
    near = jnp.where(is_small, x, 0.0)
    # 1/6 + x/24 + x²/120
    tail = 1.0 / 6.0 + near * (1.0 / 24.0 + near / 120.0)
    # 1 + x/2 + x²/6 + x³/24 + x⁴/120
    series = 1.0 + near * (0.5 + near * tail)

    value = jnp.where(is_small, series, closed)
    return jnp.where(is_infinite, jnp.inf, value)
