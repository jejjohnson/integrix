"""The square root that keeps its gradient finite at zero."""

from __future__ import annotations

import jax.numpy as jnp
from jaxtyping import Array, Float


def safe_sqrt(squared: Float[Array, "*dims"]) -> Float[Array, "*dims"]:
    """√max(s, 0) with a zero gradient where s ≤ 0, and NaN where s is NaN.

    The plain square root has an infinite derivative at zero, so an error or a
    residual that is exactly zero would give a NaN gradient, 0 · ∞; the inactive
    branch takes √1 instead.

    Args:
        squared: The squared value s, which round-off can make negative.

    Returns:
        √s where s > 0, and 0 elsewhere.

    Examples:
        >>> import jax
        >>> import jax.numpy as jnp
        >>> from integrix._src._sqrt import safe_sqrt
        >>> float(safe_sqrt(jnp.asarray(4.0))), float(jax.grad(safe_sqrt)(0.0))
        (2.0, 0.0)
    """
    positive = squared > 0
    root = jnp.sqrt(jnp.where(positive, squared, 1.0))
    # 0 · s, not 0, so that a NaN passes through
    return jnp.where(positive, root, 0.0 * squared)
