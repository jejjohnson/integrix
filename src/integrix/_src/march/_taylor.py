"""`taylor_coefficients`: an initial-value problem's first q time derivatives at t₀.

An ODE filter starts from the state and its first q derivatives, and only the
state is given. Every higher derivative follows from the ODE; Taylor-mode
automatic differentiation (`jax.experimental.jet`) gets all q in q calls, and
nested forward mode (`jax.jvp`) is the fallback for when ``jet`` is missing.
"""

from __future__ import annotations

import operator
from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
from jaxtyping import Array, Float, ScalarLike

from integrix._src.march._loop import state_time_dtype
from integrix.exceptions import ValidationError


try:
    from jax.experimental import jet as _jet
except ImportError:  # pragma: no cover - present in every supported JAX
    _jet = None


__all__ = ["taylor_coefficients"]


def taylor_coefficients(
    vector_field: Callable[..., Float[Array, " state"]],
    x0: Float[Array, " state"],
    t0: ScalarLike,
    *,
    order: int,
    args: Any = None,
) -> Float[Array, "derivative state"]:
    """The state and its first q time derivatives at t₀, by Taylor mode.

        ẋ = f(t, x, args),    x(t₀) = x₀
        x⁽¹⁾ = f,    x⁽²⁾ = ∂ₜf + J_f f,    …,    x⁽ᵏ⁺¹⁾ = dᵏ/dtᵏ f(t, x(t))

    Row k of the result is the k-th derivative x⁽ᵏ⁾(t₀) itself, not the
    Taylor coefficient x⁽ᵏ⁾(t₀) / k!.

    Algorithm:
        1. Start from [x₀, f(t₀, x₀)].
        2. For k = 1, …, q − 1, propagate the truncated series of (t, x)
           through f with `jax.experimental.jet`: the series of t is
           (1, 0, …), that of x is the derivatives found so far, and the
           last output term is the next derivative x⁽ᵏ⁺¹⁾.
        3. Without ``jet``, differentiate x⁽ᵏ⁾(t, x) along (1, f) with nested
           `jax.jvp`, at a cost that grows exponentially with q.

    Args:
        vector_field: The right-hand side f(t, x, args), diffrax's
            convention, as `integrix.march.run` takes it.
        x0: The initial state x₀, a vector.
        t0: The initial time t₀.
        order: The number of derivatives q ≥ 0.
        args: Passed to the vector field.

    Returns:
        The (q + 1) × D_x array [x₀; x⁽¹⁾(t₀); …; x⁽q⁾(t₀)] in x₀'s dtype.

    Raises:
        ValidationError: If ``order`` is not a non-negative Python integer
            or ``x0`` is not a vector.

    Examples:
        For ẋ = x every derivative equals x₀:

        >>> import jax.numpy as jnp
        >>> derivs = taylor_coefficients(
        ...     lambda t, x, args: x, jnp.array([1.0, 2.0]), 0.0, order=3
        ... )
        >>> derivs.shape
        (4, 2)
        >>> bool(jnp.allclose(derivs, jnp.array([1.0, 2.0])))
        True

        A time-dependent field, ẋ = t: x⁽¹⁾(0) = 0, x⁽²⁾ = 1, x⁽³⁾ = 0:

        >>> derivs = taylor_coefficients(
        ...     lambda t, x, args: t * jnp.ones_like(x), jnp.zeros(1), 0.0, order=3
        ... )
        >>> derivs[:, 0].tolist()
        [0.0, 0.0, 1.0, 0.0]
    """
    try:
        order = operator.index(order)
    except TypeError as err:
        raise ValidationError(
            f"'order' must be a Python integer, got {type(order).__name__}"
        ) from err
    if order < 0:
        raise ValidationError(f"'order' must be non-negative, got {order}")
    state = jnp.asarray(x0)
    if state.ndim != 1:
        raise ValidationError(f"'x0' must be a vector, got shape {state.shape}")
    time = jnp.asarray(t0, dtype=state_time_dtype(state))

    def field(t: Float[Array, ""], x: Float[Array, " state"]) -> Float[Array, " state"]:
        return jnp.asarray(vector_field(t, x, args), dtype=state.dtype)

    if _jet is None:  # pragma: no cover - present in every supported JAX
        return _taylor_jvp(field, state, time, order)
    return _taylor_jet(_jet.jet, field, state, time, order)


def _taylor_jet(
    jet: Callable[..., Any],
    field: Callable[[Float[Array, ""], Float[Array, " state"]], Float[Array, " state"]],
    x0: Float[Array, " state"],
    t0: Float[Array, ""],
    order: int,
) -> Float[Array, "derivative state"]:
    """The q derivatives by Taylor mode, one call of ``jet`` per order."""
    derivatives = [x0]
    if order == 0:
        return jnp.stack(derivatives)
    # x⁽¹⁾ = f(t₀, x₀)
    derivatives.append(field(t0, x0))
    for k in range(1, order):
        # the series of t is (1, 0, …, 0), k terms
        time_series = [jnp.ones_like(t0)] + [jnp.zeros_like(t0)] * (k - 1)
        # x⁽ᵏ⁺¹⁾ = dᵏ/dtᵏ f(t, x(t)), the last output term
        _, out_series = jet(field, (t0, x0), (time_series, derivatives[1 : k + 1]))
        derivatives.append(out_series[-1])
    return jnp.stack(derivatives)


def _taylor_jvp(
    field: Callable[[Float[Array, ""], Float[Array, " state"]], Float[Array, " state"]],
    x0: Float[Array, " state"],
    t0: Float[Array, ""],
    order: int,
) -> Float[Array, "derivative state"]:
    """The q derivatives by nested forward mode, exponential in q."""

    def derivative(k: int) -> Callable[..., Float[Array, " state"]]:
        # x⁽ᵏ⁾ as a function of (t, x)
        if k == 0:
            return lambda t, x: x
        lower = derivative(k - 1)

        def next_derivative(t, x):
            # x⁽ᵏ⁾ = ∂ₜ x⁽ᵏ⁻¹⁾ + J x⁽ᵏ⁻¹⁾ f
            _, tangent = jax.jvp(lower, (t, x), (jnp.ones_like(t), field(t, x)))
            return tangent

        return next_derivative

    return jnp.stack([derivative(k)(t0, x0) for k in range(order + 1)])
