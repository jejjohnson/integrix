"""Probability measures Π to integrate a kernel against: boxes, a sphere, samples.

Each is a probability measure, so a kernel mean ∫ k(x, xₙ) dΠ(x) is an
average, not a volume. A Gaussian measure is a `gaussx_infer.GaussianState`;
integrix adds no Gaussian class.
"""

from __future__ import annotations

from collections.abc import Callable

import equinox as eqx
import jax.numpy as jnp
from jaxtyping import Array, Float

from integrix.exceptions import ValidationError


__all__ = ["Box", "Empirical", "Sphere", "WeightedBox"]


def _check_limits(lower: Array, upper: Array) -> None:
    """Check that the limits of a box are two vectors of one length.

    Args:
        lower: The lower corner l.
        upper: The upper corner u.

    Raises:
        ValidationError: If either is not one-dimensional or they differ in
            length.
    """
    if lower.ndim != 1 or lower.shape != upper.shape:
        raise ValidationError(
            "'lower' and 'upper' must be vectors of one length, got shapes "
            f"{lower.shape} and {upper.shape}"
        )


class Box(eqx.Module):
    """The uniform probability measure on a box [l, u] ⊂ ℝᴰ.

        dΠ(x) = dx / ∏_d (u_d − l_d),    x ∈ [l, u]

    Attributes:
        lower: The lower corner l.
        upper: The upper corner u, each entry above the matching l_d.

    Raises:
        ValidationError: If the corners are not vectors of one length.

    Examples:
        >>> import jax.numpy as jnp
        >>> band = Box(jnp.array([0.0]), jnp.array([2.0]))
        >>> band.lower.shape
        (1,)
    """

    lower: Float[Array, " dim"] = eqx.field(converter=jnp.asarray)
    upper: Float[Array, " dim"] = eqx.field(converter=jnp.asarray)

    def __check_init__(self) -> None:
        """Check the corners' shapes."""
        _check_limits(self.lower, self.upper)


class WeightedBox(eqx.Module):
    """A probability measure on a box with a density, normalised over the box.

        dΠ(x) = ρ(x) dx / ∫_[l, u] ρ(x′) dx′,    x ∈ [l, u]

    The density ρ need not be normalised: integrix divides by its integral
    over the box, computed with the same rule as the kernel means.

    Attributes:
        density: ρ, mapping one point (D,) to a non-negative scalar.
        lower: The lower corner l.
        upper: The upper corner u.

    Raises:
        ValidationError: If the corners are not vectors of one length.

    Examples:
        A spectral response on a band of wavelengths:

        >>> import jax.numpy as jnp
        >>> response = lambda x: jnp.exp(-0.5 * ((x[0] - 1.0) / 0.3) ** 2)
        >>> band = WeightedBox(response, jnp.array([0.0]), jnp.array([2.0]))
        >>> band.upper.shape
        (1,)
    """

    density: Callable[[Float[Array, " dim"]], Float[Array, ""]]
    lower: Float[Array, " dim"] = eqx.field(converter=jnp.asarray)
    upper: Float[Array, " dim"] = eqx.field(converter=jnp.asarray)

    def __check_init__(self) -> None:
        """Check the corners' shapes."""
        _check_limits(self.lower, self.upper)


class Sphere(eqx.Module):
    """The uniform probability measure on the sphere of radius R in ℝ³.

        dΠ(x) = dA(x) / (4π R²),    |x| = R

    Points are Cartesian (x, y, z), so a kernel on ℝ³ sees chordal distances.

    Attributes:
        radius: R, positive.

    Examples:
        >>> sphere = Sphere(6371.0)
        >>> float(sphere.radius)
        6371.0
    """

    radius: Float[Array, ""] = eqx.field(converter=jnp.asarray)

    def __check_init__(self) -> None:
        """Check that the radius is a scalar."""
        if self.radius.ndim != 0:
            raise ValidationError(
                f"'radius' must be a scalar, got shape {self.radius.shape}"
            )


class Empirical(eqx.Module):
    """A weighted empirical measure: Π = ∑ₛ wₛ δ(x − xₛ) / ∑ₛ wₛ.

    Kernel means against it are finite sums, so they are exact.

    Attributes:
        samples: The atoms xₛ, one row each.
        weights: Their non-negative weights wₛ, normalised by their sum;
            ``None`` weighs every atom equally.

    Raises:
        ValidationError: If ``samples`` is not (S, D) or ``weights`` is not
            (S,).
        EquinoxRuntimeError: If ``weights`` has a negative or non-finite
            entry or sums to zero (checked with ``eqx.error_if``, so the check
            holds under ``jit``).

    Examples:
        >>> import jax.numpy as jnp
        >>> cloud = Empirical(jnp.zeros((4, 2)))
        >>> cloud.weights.shape
        (4,)
    """

    samples: Float[Array, "sample dim"] = eqx.field(converter=jnp.asarray)
    weights: Float[Array, " sample"] = eqx.field(default=None)

    def __post_init__(self) -> None:
        """Fill in equal weights when none are given, and check given ones."""
        if self.weights is None:
            self.weights = jnp.ones(self.samples.shape[:1], self.samples.dtype)
            return
        weights = jnp.asarray(self.weights)
        # A probability measure needs finite wₛ ≥ 0 with ∑ wₛ > 0.
        invalid = ~(
            jnp.all(jnp.isfinite(weights))
            & jnp.all(weights >= 0)
            & (jnp.sum(weights) > 0)
        )
        self.weights = eqx.error_if(
            weights,
            invalid,
            "'weights' must be finite and non-negative with a positive sum",
        )

    def __check_init__(self) -> None:
        """Check the shapes of the atoms and their weights."""
        if self.samples.ndim != 2:
            raise ValidationError(
                f"'samples' must be (S, D), got shape {self.samples.shape}"
            )
        if self.weights.shape != self.samples.shape[:1]:
            raise ValidationError(
                "'weights' must have one entry per sample, got shape "
                f"{self.weights.shape} for {self.samples.shape[0]} samples"
            )
