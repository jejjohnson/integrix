"""Volterra operators, (𝒱f)(t) = ∫ k(t, s) f(s) ds up to the present.

`VolterraOperator` runs the exponential kernel k(t, s) = α e^(−β(t − s)) as a
one-state scan, exact between irregular times for piecewise-linear samples
and for point masses (a Hawkes intensity); `causal_quadrature` is the dense
O(T²) fallback for any other kernel.
"""

from __future__ import annotations

import math

import einx
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from functax.quad import trapezoid
from jax.core import Tracer
from jaxtyping import Array, Float, Shaped

from integrix._src._axes import as_inexact, working_dtype
from integrix._src.expect._bayes_quad import KernelLike, _gram
from integrix._src.scan._cumulative import cumulative
from integrix.exceptions import ValidationError


__all__ = [
    "VolterraOperator",
    "causal_quadrature",
]

# Below this βΔ the weights are summed from their Taylor series, since the
# closed forms lose digits to cancellation; 16 terms reach ε at z = ½.
_SERIES_LIMIT = 0.5
_SERIES_TERMS = 16


def _series(
    z: Float[Array, "*shape"], coefficients: tuple[float, ...]
) -> Float[Array, "*shape"]:
    """∑ₙ cₙ (−z)ⁿ by Horner's rule."""
    total = jnp.zeros_like(z)
    for coefficient in reversed(coefficients):
        total = coefficient - z * total
    return total


# φ₁(z) = (1 − e⁻ᶻ)/z = ∑ₙ (−z)ⁿ/(n + 1)!
_PHI1 = tuple(1 / math.factorial(n + 1) for n in range(_SERIES_TERMS))
# φ₂(z) = (1 − e⁻ᶻ − z e⁻ᶻ)/z² = ∑ₙ (−z)ⁿ (n + 1)/(n + 2)!
_PHI2 = tuple((n + 1) / math.factorial(n + 2) for n in range(_SERIES_TERMS))


def _exponential_weights(
    decay: Float[Array, ""], widths: Float[Array, " interval"]
) -> tuple[
    Float[Array, " interval"], Float[Array, " interval"], Float[Array, " interval"]
]:
    """The decay and the two end weights of one interval of the exponential kernel.

    For f linear on [tₖ₋₁, tₖ] with width Δ and z = βΔ,

        ∫ e^(−β(tₖ − s)) f(s) ds = Δ φ₂(z) fₖ₋₁ + Δ (φ₁(z) − φ₂(z)) fₖ,

    with φ₁(z) = (1 − e⁻ᶻ)/z and φ₂(z) = (1 − e⁻ᶻ − z e⁻ᶻ)/z², both summed
    from their series for small z.

    Args:
        decay: β, non-negative.
        widths: The interval widths Δ, non-negative.

    Returns:
        e⁻ᶻ, the weight of the left sample and the weight of the right one.
    """
    z = decay * widths
    small = z < _SERIES_LIMIT
    # each branch sees an argument it can evaluate, so neither makes a NaN gradient
    z_small = jnp.where(small, z, 0.0)
    z_large = jnp.where(small, 1.0, z)
    decayed_large = jnp.exp(-z_large)
    phi1_large = -jnp.expm1(-z_large) / z_large
    phi2_large = (1.0 - decayed_large - z_large * decayed_large) / z_large**2
    phi1 = jnp.where(small, _series(z_small, _PHI1), phi1_large)
    phi2 = jnp.where(small, _series(z_small, _PHI2), phi2_large)
    decayed = jnp.exp(-z)
    return decayed, widths * phi2, widths * (phi1 - phi2)


def _check_series(times: Array, values: Array, name: str) -> None:
    """Check that the times are a vector and the values follow them."""
    if times.ndim != 1 or times.shape[0] == 0:
        raise ValidationError(
            f"'times' must be a non-empty vector, got shape {times.shape}"
        )
    if values.ndim == 0 or values.shape[-1] != times.shape[0]:
        raise ValidationError(
            f"'{name}' must have {times.shape[0]} entries along its last axis, "
            f"got shape {values.shape}"
        )


class VolterraOperator(eqx.Module):
    """The causal integral operator with an exponential kernel, as a one-state scan.

        (𝒱f)(t) = ∫_{t₀}^t α e^(−β(t − s)) f(s) ds,    dy/dt = −β y + α f

    Each interval carries y with the exact solution of the ODE over it, so
    the times may be irregular and there is no Euler step; the steps are
    affine, y ↦ a y + b, and compose by an associative scan whose work is
    linear in the number of times T and whose sums are pairwise.

    Algorithm:
        1. For each interval [tₖ₋₁, tₖ] of width Δ, z = βΔ: the decay e⁻ᶻ and
           the end weights Δ φ₂(z), Δ (φ₁(z) − φ₂(z)) of the samples, exact
           when f is linear on the interval.
        2. Compose yₖ = e⁻ᶻ yₖ₋₁ + α (Δ φ₂ fₖ₋₁ + Δ (φ₁ − φ₂) fₖ) from y₀ = 0
           with `jax.lax.associative_scan`.

    Attributes:
        scale: α.
        decay: β, non-negative.

    Raises:
        ValidationError: If α or β is not a scalar, or β is negative (checked
            here when concrete, and under `jax.jit` by `equinox.error_if`).

    Examples:
        With β = 0 the operator is α times the running trapezoid integral:

        >>> import jax.numpy as jnp
        >>> times = jnp.array([0.0, 0.5, 2.0])
        >>> flat = VolterraOperator(2.0, 0.0)
        >>> bool(jnp.allclose(flat(times, jnp.ones(3)), 2.0 * times))
        True

        A constant input relaxes to α/β:

        >>> relax = VolterraOperator(3.0, 1.5)
        >>> late = relax(jnp.array([0.0, 40.0]), jnp.ones(2))
        >>> bool(jnp.allclose(late[-1], 2.0))
        True
    """

    scale: Float[Array, ""] = eqx.field(converter=jnp.asarray)
    decay: Float[Array, ""] = eqx.field(converter=jnp.asarray)

    def __check_init__(self) -> None:
        """Check that α and β are scalars and, when concrete, that β ≥ 0."""
        if self.scale.ndim != 0 or self.decay.ndim != 0:
            raise ValidationError(
                "'scale' and 'decay' must be scalars, got shapes "
                f"{self.scale.shape} and {self.decay.shape}"
            )
        # Compare a concrete β in NumPy: under `jax.jit` a comparison on a concrete
        # JAX array is staged, and `bool` of it raises.
        if not isinstance(self.decay, Tracer) and bool(np.asarray(self.decay) < 0):
            raise ValidationError(
                f"'decay' must be non-negative, got {float(self.decay)}"
            )

    def __call__(
        self, times: Float[Array, " time"], values: Shaped[Array, "*batch time"]
    ) -> Float[Array, "*batch time"]:
        """Apply 𝒱 to samples of f, linear between the times.

        Args:
            times: The times tₖ, ascending (irregular is fine).
            values: The samples fₖ = f(tₖ).

        Returns:
            (𝒱f)(tₖ), zero at t₀, in the values' floating dtype (integer and
            boolean values take that of the times and the coefficients).

        Raises:
            ValidationError: If the times are not a non-empty vector or the
                values do not have one entry per time along their last axis.
        """
        times = jnp.asarray(times)
        values = jnp.asarray(values)
        _check_series(times, values, "values")
        dtype = self._dtype(times, values)
        widths = (times[1:] - times[:-1]).astype(dtype)
        decay = _checked_decay(self.decay).astype(dtype)
        _, left, right = _exponential_weights(decay, widths)
        scale = self.scale.astype(dtype)
        samples = einx.id("... time -> time ...", values.astype(dtype))
        # bₖ = α (wₗ fₖ₋₁ + wᵣ fₖ)
        before = _scale_rows(left, samples[:-1])
        after = _scale_rows(right, samples[1:])
        increments = scale * (before + after)
        # yₖ = e⁻ᶻ yₖ₋₁ + bₖ from y₀ = 0, with −z = −βΔ
        states = _affine_prefix(-decay * widths, increments)
        return einx.id("time ... -> ... time", states)

    def atoms(
        self, times: Float[Array, " time"], masses: Shaped[Array, "*batch time"]
    ) -> Float[Array, "*batch time"]:
        """Apply 𝒱 to point masses, just before each time.

            (𝒱μ)(tₖ⁻) = ∑_{j<k} α e^(−β(tₖ − tⱼ)) mⱼ,    μ = ∑ⱼ mⱼ δ_{tⱼ}

        With unit masses at the events of a point process this is the
        excitation of an exponential Hawkes intensity, λ(t) = μ₀ + (𝒱N)(t⁻).
        Times without an event carry a zero mass, so the intensity can be read
        anywhere by merging those times in.

        Args:
            times: The times tⱼ, ascending.
            masses: The masses mⱼ at them (a boolean event mask works).

        Returns:
            The left limits (𝒱μ)(tₖ⁻); the mass at tₖ itself is not included,
            and equal times count in index order. The dtype is the masses'
            floating dtype, or that of the times and coefficients.

        Raises:
            ValidationError: If the times are not a non-empty vector or the
                masses do not have one entry per time along their last axis.
        """
        times = jnp.asarray(times)
        masses = jnp.asarray(masses)
        _check_series(times, masses, "masses")
        dtype = self._dtype(times, masses)
        widths = (times[1:] - times[:-1]).astype(dtype)
        decay = _checked_decay(self.decay).astype(dtype)
        exponents = -decay * widths
        decayed = jnp.exp(exponents)
        weights = einx.id("... time -> time ...", masses.astype(dtype))
        # bₖ = e^(−β(tₖ − tₖ₋₁)) α mₖ₋₁
        scaled = self.scale.astype(dtype) * weights[:-1]
        increments = _scale_rows(decayed, scaled)
        # yₖ = e^(−β(tₖ − tₖ₋₁)) yₖ₋₁ + bₖ from y₀ = 0
        states = _affine_prefix(exponents, increments)
        return einx.id("time ... -> ... time", states)

    def _dtype(self, times: Array, values: Array) -> jnp.dtype:
        """The values' floating dtype, else that of the times, α and β."""
        coefficients = jnp.result_type(
            as_inexact(times).dtype,
            as_inexact(self.scale).dtype,
            as_inexact(self.decay).dtype,
        )
        return working_dtype(values.dtype, coefficients)


def _scale_rows(
    factors: Float[Array, " row"], rows: Float[Array, " row *batch"]
) -> Float[Array, " row *batch"]:
    """Each row of ``rows`` times its factor.

    A `jax.vmap` rather than an einx pattern, since the associative scan calls
    it on empty slices, whose sizes einx cannot solve for.
    """
    return jax.vmap(jnp.multiply)(factors, rows)


def _checked_decay(decay: Float[Array, ""]) -> Float[Array, ""]:
    """β, with an error under `jax.jit` if it is negative."""
    return eqx.error_if(decay, decay < 0, "'decay' must be non-negative")


def _affine_prefix(
    exponents: Float[Array, " interval"], increments: Float[Array, " interval *batch"]
) -> Float[Array, " time *batch"]:
    """yₖ = e^(lₖ) yₖ₋₁ + bₖ from y₀ = 0, by an associative scan.

    The steps y ↦ e^l y + b compose as (l₁, b₁) then (l₂, b₂) = (l₁ + l₂,
    e^(l₂) b₁ + b₂), so `jax.lax.associative_scan` builds every yₖ in
    O(log T) depth and each sum is a tree of O(log T) roundings rather than a
    chain of T. The decays are kept as exponents l = −βΔ and summed, not
    multiplied: a factor e^(−βΔ) close to 1 loses most of its digits in
    float32, and a product of many of them would compound that loss.

    Args:
        exponents: The exponents lₖ = −βΔₖ, one per interval.
        increments: The increments bₖ, one per interval.

    Returns:
        y₀ = 0, y₁, …, y_T.
    """

    def compose(
        earlier: tuple[Array, Array], later: tuple[Array, Array]
    ) -> tuple[Array, Array]:
        earlier_exponent, earlier_offset = earlier
        later_exponent, later_offset = later
        # (l₁, b₁) then (l₂, b₂) = (l₁ + l₂, e^(l₂) b₁ + b₂)
        carried = _scale_rows(jnp.exp(later_exponent), earlier_offset)
        return earlier_exponent + later_exponent, carried + later_offset

    _, states = jax.lax.associative_scan(compose, (exponents, increments))
    start = jnp.zeros((1, *increments.shape[1:]), dtype=increments.dtype)
    return jnp.concatenate([start, states])


def causal_quadrature(
    kernel: KernelLike,
    times: Float[Array, " time"],
    values: Float[Array, "*batch time"],
) -> Float[Array, "*batch time"]:
    """(𝒱f)(tₖ) = ∫_{t₀}^{tₖ} k(tₖ, s) f(s) ds for any kernel, by the trapezoid rule.

    The dense fallback of `VolterraOperator` for a kernel with no recursive
    form: each output is a running trapezoid integral of k(tₖ, tⱼ) fⱼ over
    j ≤ k, so time and memory are O(T²).

    Args:
        kernel: k, any `KernelLike`; times enter it as points of one
            coordinate.
        times: The times tₖ, ascending.
        values: The samples fₖ = f(tₖ).

    Returns:
        (𝒱f)(tₖ), zero at t₀.

    Raises:
        ValidationError: If the times are not a non-empty vector or the values
            do not have one entry per time along their last axis.

    Examples:
        The exponential kernel agrees with the scan to the trapezoid's order:

        >>> import jax.numpy as jnp
        >>> class Exponential:
        ...     def pairwise(self, t, s):
        ...         return 2.0 * jnp.exp(-0.5 * jnp.sum(t - s))
        >>> times = jnp.linspace(0.0, 3.0, 301)
        >>> values = jnp.sin(times)
        >>> dense = causal_quadrature(Exponential(), times, values)
        >>> scan = VolterraOperator(2.0, 0.5)(times, values)
        >>> bool(jnp.allclose(dense, scan, atol=1e-4))
        True
    """
    times = jnp.asarray(times)
    values = jnp.asarray(values)
    _check_series(times, values, "values")
    points = einx.id("time -> time 1", times)
    # Kₖⱼ = k(tₖ, tⱼ)
    gram = _gram(kernel, points, points)
    integrand = einx.multiply("row col, ... col -> ... row col", gram, values)
    running = cumulative(trapezoid(times), integrand)
    return jnp.diagonal(running, axis1=-2, axis2=-1)
