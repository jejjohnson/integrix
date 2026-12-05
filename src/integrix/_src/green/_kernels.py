"""Free-space Green's kernels for −∇², κ² − ∇² and ∂_t − K∇², and `green_operator`.

Each kernel is a `KernelLike` (``pairwise`` at one pair of points) with a
``cell_average``, the kernel averaged over a cell centred on the source,
which `green_operator` puts in place of the singular value where a target
coincides with a node.
"""

from __future__ import annotations

import math

import einx
import equinox as eqx
import jax.numpy as jnp
from jax.scipy.special import erf
from jaxtyping import Array, Bool, Float

from integrix._src.expect._bayes_quad import KernelLike
from integrix._src.operator._integral import IntegralOperator, _rule_arrays
from integrix._typing import RuleLike
from integrix.exceptions import ValidationError


__all__ = [
    "HeatGreen",
    "PoissonGreen",
    "ScreenedPoissonGreen",
    "green_operator",
]

_EULER_GAMMA = 0.5772156649015329

# K₀(x) = ∫₀^∞ exp(−x cosh t) dt by the trapezoid rule, which converges
# geometrically for this analytic, doubly exponentially decaying integrand;
# step 1/4 on [0, 40] covers x down to 10⁻¹⁵.
_K0_SMALL_STEP = 0.25
_K0_SMALL_NODES = 161
# For x > 1, w = √(2x) sinh(t/2) gives
# K₀(x) = e⁻ˣ √(2/x) ∫₀^∞ e^(−w²) / √(1 + w²/(2x)) dw,
# smooth on a strip of half-width √2 at least; step 1/5 on [0, 6.4].
_K0_LARGE_STEP = 0.2
_K0_LARGE_NODES = 33


def _bessel_k0(x: Float[Array, "*shape"]) -> Float[Array, "*shape"]:
    """The modified Bessel function of the second kind K₀(x), for x > 0.

    JAX has no K₀, so it is integrated: for x ≤ 1 from its integral
    representation in t, for x > 1 in the variable w = √(2x) sinh(t/2) whose
    integrand is a Gaussian times a slowly varying factor. Both are trapezoid
    sums, accurate to a few ulps in float64.

    Args:
        x: The argument, positive.

    Returns:
        K₀(x); +∞ at x = 0.
    """
    x = jnp.asarray(x)
    dtype = jnp.result_type(x.dtype, jnp.float32)
    small = x <= 1.0
    zero = x <= 0.0
    # each branch sees an argument it can evaluate, so neither makes a NaN gradient
    x_small = jnp.where(small & ~zero, x, 1.0)
    x_large = jnp.where(small, 2.0, x)

    # --- x ≤ 1: ∑ₙ h wₙ exp(−x cosh tₙ), half weight at t = 0 ---
    t = jnp.arange(_K0_SMALL_NODES, dtype=dtype) * _K0_SMALL_STEP
    t_weights = (
        jnp.full(_K0_SMALL_NODES, _K0_SMALL_STEP, dtype=dtype).at[0].multiply(0.5)
    )
    small_terms = jnp.exp(-einx.multiply("..., node -> ... node", x_small, jnp.cosh(t)))
    small_value = einx.dot("... node, node -> ...", small_terms, t_weights)

    # --- x > 1: e⁻ˣ √(2/x) ∑ₙ h wₙ exp(−wₙ²) / √(1 + wₙ²/(2x)) ---
    w = jnp.arange(_K0_LARGE_NODES, dtype=dtype) * _K0_LARGE_STEP
    w_weights = (
        jnp.full(_K0_LARGE_NODES, _K0_LARGE_STEP, dtype=dtype).at[0].multiply(0.5)
    )
    factor = jnp.sqrt(1.0 + einx.divide("node, ... -> ... node", w**2, 2.0 * x_large))
    large_terms = einx.divide("node, ... node -> ... node", jnp.exp(-(w**2)), factor)
    large_sum = einx.dot("... node, node -> ...", large_terms, w_weights)
    large_value = jnp.exp(-x_large) * jnp.sqrt(2.0 / x_large) * large_sum

    value = jnp.where(small, small_value, large_value)
    return jnp.where(zero, jnp.inf, value)


def _distance(
    x: Float[Array, " dim"], x_prime: Float[Array, " dim"]
) -> tuple[Float[Array, ""], Bool[Array, ""]]:
    """The distance r = ‖x − x′‖ with a zero gradient at r = 0.

    Args:
        x: The first point.
        x_prime: The second point.

    Returns:
        A safe distance (1 where r = 0, so a kernel evaluated on it stays
        finite) and a mask, true where r > 0.
    """
    squared = jnp.sum((x - x_prime) ** 2)
    positive = squared > 0.0
    safe = jnp.sqrt(jnp.where(positive, squared, 1.0))
    return safe, positive


def _check_dim(dim: int, allowed: tuple[int, ...]) -> None:
    """Check a kernel's dimension against the ones it has a closed form for."""
    if isinstance(dim, bool) or dim not in allowed:
        raise ValidationError(f"'dim' must be one of {allowed}, got {dim!r}")


def _check_cell(cell_size: Array, dim: int) -> None:
    """Check that a cell has one positive side length per dimension."""
    if cell_size.shape != (dim,):
        raise ValidationError(
            f"'cell_size' must have shape ({dim},), got {cell_size.shape}"
        )


def _mean_log_distance_rectangle(cell_size: Float[Array, " 2"]) -> Float[Array, ""]:
    """⟨ln r⟩ over an a × b rectangle centred on the origin.

    With A = a/2 and B = b/2, ∫₀ᴬ∫₀ᴮ ln(x² + y²) dy dx = AB (ln(A² + B²) − 3) +
    A² atan(B/A) + B² atan(A/B), and the four quadrants are alike, so

        ⟨ln r⟩ = ½ (ln(A² + B²) − 3 + (A/B) atan(B/A) + (B/A) atan(A/B)).
    """
    half_a = cell_size[0] / 2
    half_b = cell_size[1] / 2
    squared = half_a**2 + half_b**2
    across = (half_a / half_b) * jnp.arctan(half_b / half_a)
    along = (half_b / half_a) * jnp.arctan(half_a / half_b)
    return 0.5 * (jnp.log(squared) - 3.0 + across + along)


def _mean_inverse_distance_box(cell_size: Float[Array, " 3"]) -> Float[Array, ""]:
    """⟨1/r⟩ over an a × b × c box centred on the origin.

    With A, B, C the half sides and R = √(A² + B² + C²), the octant integral
    is I = BC ln((A + R)/√(B² + C²)) + AC ln((B + R)/√(A² + C²)) +
    AB ln((C + R)/√(A² + B²)) − ½ A² atan(BC/(AR)) − ½ B² atan(AC/(BR)) −
    ½ C² atan(AB/(CR)), and ⟨1/r⟩ = I/(ABC).
    """
    half_a = cell_size[0] / 2
    half_b = cell_size[1] / 2
    half_c = cell_size[2] / 2
    radius = jnp.sqrt(half_a**2 + half_b**2 + half_c**2)
    log_terms = (
        half_b * half_c * jnp.log((half_a + radius) / jnp.hypot(half_b, half_c))
        + half_a * half_c * jnp.log((half_b + radius) / jnp.hypot(half_a, half_c))
        + half_a * half_b * jnp.log((half_c + radius) / jnp.hypot(half_a, half_b))
    )
    angle_terms = (
        half_a**2 * jnp.arctan(half_b * half_c / (half_a * radius))
        + half_b**2 * jnp.arctan(half_a * half_c / (half_b * radius))
        + half_c**2 * jnp.arctan(half_a * half_b / (half_c * radius))
    )
    octant = log_terms - 0.5 * angle_terms
    return octant / (half_a * half_b * half_c)


class PoissonGreen(eqx.Module):
    """The free-space Green's function of −∇² in two or three dimensions.

        G(r) = −(1/2π) ln r  (D = 2),    G(r) = 1/(4π r)  (D = 3),    r = ‖x − x′‖

    so u = ∫ G(x, x′) f(x′) dx′ solves −∇²u = f with u decaying (D = 3) or
    growing like −(1/2π) ln r times the total source (D = 2).

    Attributes:
        dim: D, 2 or 3.

    Raises:
        ValidationError: If ``dim`` is not 2 or 3.

    Examples:
        >>> import jax.numpy as jnp
        >>> green = PoissonGreen(3)
        >>> value = green.pairwise(jnp.zeros(3), jnp.array([0.0, 0.0, 2.0]))
        >>> bool(jnp.allclose(value, 1 / (8 * jnp.pi)))
        True

        On the diagonal it is infinite; the cell average is finite:

        >>> bool(jnp.isinf(green.pairwise(jnp.zeros(3), jnp.zeros(3))))
        True
        >>> bool(jnp.isfinite(green.cell_average(jnp.ones(3))))
        True
    """

    dim: int = eqx.field(static=True)

    def __check_init__(self) -> None:
        """Check the dimension."""
        _check_dim(self.dim, (2, 3))

    def pairwise(
        self, x: Float[Array, " dim"], x_prime: Float[Array, " dim"]
    ) -> Float[Array, ""]:
        """G(x, x′), +∞ where x = x′.

        Args:
            x: The field point.
            x_prime: The source point.

        Returns:
            The kernel value.
        """
        distance, positive = _distance(x, x_prime)
        if self.dim == 2:
            # G = −(1/2π) ln r
            value = -jnp.log(distance) / (2 * math.pi)
        else:
            # G = 1/(4π r)
            value = 1.0 / (4 * math.pi * distance)
        return jnp.where(positive, value, jnp.inf)

    def cell_average(self, cell_size: Float[Array, " dim"]) -> Float[Array, ""]:
        """G averaged over a cell centred on the source, in closed form.

        For D = 2 it is −(1/2π) ⟨ln r⟩ over an a × b rectangle, and for
        D = 3 it is ⟨1/r⟩/(4π) over an a × b × c box; for a square of side
        h, ⟨ln r⟩ = ln h − ½ ln 2 − 3/2 + π/4.

        Args:
            cell_size: The cell's side lengths, one per dimension.

        Returns:
            (1/|cell|) ∫_cell G(x, 0) dx.

        Raises:
            ValidationError: If ``cell_size`` does not have one entry per
                dimension.
        """
        cell_size = jnp.asarray(cell_size)
        _check_cell(cell_size, self.dim)
        if self.dim == 2:
            return -_mean_log_distance_rectangle(cell_size) / (2 * math.pi)
        return _mean_inverse_distance_box(cell_size) / (4 * math.pi)


class ScreenedPoissonGreen(eqx.Module):
    """The free-space Green's function of κ² − ∇² in two or three dimensions.

        G(r) = K₀(κr)/(2π)  (D = 2),    G(r) = e^(−κr)/(4π r)  (D = 3)

    with K₀ the modified Bessel function of the second kind. The field x with
    (κ² − ∇²) x = w for white noise w has covariance G ⋆ G, the Matérn link
    that gaussx's ``spde_precision`` discretises.

    Attributes:
        dim: D, 2 or 3.
        inverse_length: κ, an inverse length, positive.

    Raises:
        ValidationError: If ``dim`` is not 2 or 3.

    Examples:
        >>> import jax.numpy as jnp
        >>> from scipy.special import k0
        >>> green = ScreenedPoissonGreen(2, 3.0)
        >>> value = green.pairwise(jnp.zeros(2), jnp.array([0.5, 0.0]))
        >>> bool(jnp.allclose(value, k0(1.5) / (2 * jnp.pi), rtol=1e-13))
        True
    """

    dim: int = eqx.field(static=True)
    inverse_length: Float[Array, ""] = eqx.field(converter=jnp.asarray)

    def __check_init__(self) -> None:
        """Check the dimension."""
        _check_dim(self.dim, (2, 3))

    def pairwise(
        self, x: Float[Array, " dim"], x_prime: Float[Array, " dim"]
    ) -> Float[Array, ""]:
        """G(x, x′), +∞ where x = x′.

        Args:
            x: The field point.
            x_prime: The source point.

        Returns:
            The kernel value.
        """
        distance, positive = _distance(x, x_prime)
        scaled = self.inverse_length * distance
        if self.dim == 2:
            # G = K₀(κr)/(2π)
            value = _bessel_k0(scaled) / (2 * math.pi)
        else:
            # G = e^(−κr)/(4π r)
            value = jnp.exp(-scaled) / (4 * math.pi * distance)
        return jnp.where(positive, value, jnp.inf)

    def cell_average(self, cell_size: Float[Array, " dim"]) -> Float[Array, ""]:
        """G averaged over a cell centred on the source, to O((κh)²).

        G is the Poisson kernel plus a bounded remainder: K₀(κr) =
        −ln(κr/2) − γ + O((κr)² ln κr) in 2-D, with γ Euler's constant, and
        e^(−κr)/r = 1/r − κ + O(κ² r) in 3-D. The singular part is averaged
        exactly (`PoissonGreen.cell_average`) and the remainder is taken at
        r = 0, so the error is O((κh)² ln κh) in 2-D and O(κ² h) in 3-D for a
        cell of size h; it suits cells smaller than the screening length 1/κ.

        Args:
            cell_size: The cell's side lengths, one per dimension.

        Returns:
            (1/|cell|) ∫_cell G(x, 0) dx, approximately.

        Raises:
            ValidationError: If ``cell_size`` does not have one entry per
                dimension.
        """
        singular = PoissonGreen(self.dim).cell_average(cell_size)
        if self.dim == 2:
            # K₀(κr)/(2π) + (1/2π) ln r → (−ln(κ/2) − γ)/(2π) as r → 0
            remainder = (-jnp.log(self.inverse_length / 2) - _EULER_GAMMA) / (
                2 * math.pi
            )
        else:
            # (e^(−κr) − 1)/(4π r) → −κ/(4π) as r → 0
            remainder = -self.inverse_length / (4 * math.pi)
        return singular + remainder


class HeatGreen(eqx.Module):
    """The heat kernel, the Green's function of ∂_t − K∇² at time t.

        G(r) = (4πKt)^(−D/2) exp(−r²/(4Kt))

    It integrates to 1 over ℝᴰ and is a semigroup: ∫ G_t(x, z) G_s(z, y) dz =
    G_(t+s)(x, y).

    Attributes:
        dim: D, at least 1.
        diffusivity: K, positive.
        time: t, positive.

    Raises:
        ValidationError: If ``dim`` is not a positive int.

    Examples:
        >>> import jax.numpy as jnp
        >>> green = HeatGreen(1, 0.5, 2.0)
        >>> value = green.pairwise(jnp.zeros(1), jnp.zeros(1))
        >>> bool(jnp.allclose(value, 1 / jnp.sqrt(4 * jnp.pi)))
        True
    """

    dim: int = eqx.field(static=True)
    diffusivity: Float[Array, ""] = eqx.field(converter=jnp.asarray)
    time: Float[Array, ""] = eqx.field(converter=jnp.asarray)

    def __check_init__(self) -> None:
        """Check the dimension."""
        if isinstance(self.dim, bool) or not isinstance(self.dim, int) or self.dim < 1:
            raise ValidationError(f"'dim' must be a positive int, got {self.dim!r}")

    def pairwise(
        self, x: Float[Array, " dim"], x_prime: Float[Array, " dim"]
    ) -> Float[Array, ""]:
        """G(x, x′) at the kernel's time.

        Args:
            x: The field point.
            x_prime: The source point.

        Returns:
            The kernel value.
        """
        spread = 4 * self.diffusivity * self.time
        squared = jnp.sum((x - x_prime) ** 2)
        # (4πKt)^(−D/2) exp(−r²/(4Kt))
        return jnp.exp(-squared / spread) / (math.pi * spread) ** (self.dim / 2)

    def cell_average(self, cell_size: Float[Array, " dim"]) -> Float[Array, ""]:
        """G averaged over a box centred on the source, in closed form.

            ⟨G⟩ = ∏_d erf(a_d / (4 √(Kt))) / a_d

        Args:
            cell_size: The box's side lengths a_d, one per dimension.

        Returns:
            (1/|cell|) ∫_cell G(x, 0) dx.

        Raises:
            ValidationError: If ``cell_size`` does not have one entry per
                dimension.
        """
        cell_size = jnp.asarray(cell_size)
        _check_cell(cell_size, self.dim)
        width = 4 * jnp.sqrt(self.diffusivity * self.time)
        return jnp.prod(erf(cell_size / width) / cell_size)


class _CellAveraged(eqx.Module):
    """A kernel with its cell average in place of its value at coincident points.

    Attributes:
        kernel: The kernel k.
        diagonal: The value used where x = x′.
    """

    kernel: KernelLike
    diagonal: Float[Array, ""]

    def pairwise(
        self, x: Float[Array, " dim"], x_prime: Float[Array, " dim"]
    ) -> Float[Array, ""]:
        """k(x, x′) off the diagonal and the cell average on it."""
        coincident = jnp.all(x == x_prime)
        # a stand-in point one unit away keeps the unused branch finite
        safe_prime = jnp.where(coincident, x + 1.0, x_prime)
        value = self.kernel.pairwise(x, safe_prime)
        return jnp.where(coincident, self.diagonal, value)


def green_operator(
    kernel: KernelLike,
    rule: RuleLike,
    targets: Float[Array, "target dim"] | None = None,
    *,
    cell_size: Float[Array, " dim"] | None = None,
) -> IntegralOperator:
    """The Green's operator u(xᵢ) = ∑ⱼ G(xᵢ, sⱼ) wⱼ fⱼ, cell averages on the diagonal.

    Where a target coincides with a node a singular kernel is infinite, so
    with ``cell_size`` the entry takes the kernel's ``cell_average`` instead:
    wⱼ ⟨G⟩_cell ≈ ∫_cell G, exact when the node's weight is its cell's
    volume. Singular quadrature stops there (geostack's GS-O3): every other
    entry is the point value G(xᵢ, sⱼ). With a smooth source on a regular
    grid and targets on the nodes the result is second order in the cell
    size; a target closer to a node than a cell but not on it sees the
    singularity unaveraged and loses that order.

    Args:
        kernel: G, any `KernelLike`; ``cell_average`` is needed with
            ``cell_size``.
        rule: The nodes sⱼ and weights wⱼ, the cell centres and volumes of a
            grid (functax's ``cell_area``) for a field of sources.
        targets: The target points xᵢ; the rule's nodes when omitted.
        cell_size: The side lengths of the cell around each node, for the
            diagonal; without it the kernel is used as it is.

    Returns:
        The operator, an `IntegralOperator`.

    Raises:
        ValidationError: If ``cell_size`` is given and the kernel has no
            ``cell_average``.

    Examples:
        The Poisson operator on a square grid, targets on the nodes:

        >>> import jax.numpy as jnp
        >>> from functax.quad import Rule
        >>> centres = (jnp.arange(4) + 0.5) / 4
        >>> x, y = jnp.meshgrid(centres, centres, indexing="ij")
        >>> grid = Rule(jnp.stack([x, y], -1), jnp.full((4, 4), 1 / 16))
        >>> cell = jnp.array([0.25, 0.25])
        >>> operator = green_operator(PoissonGreen(2), grid, cell_size=cell)
        >>> potential = operator(jnp.ones(16))
        >>> potential.shape, bool(jnp.all(jnp.isfinite(potential)))
        ((16,), True)
    """
    nodes, _ = _rule_arrays(rule)
    if targets is None:
        targets = nodes
    if cell_size is not None:
        cell_average = getattr(kernel, "cell_average", None)
        if not callable(cell_average):
            raise ValidationError(
                "'cell_size' needs a kernel with 'cell_average', got "
                f"{type(kernel).__name__}"
            )
        diagonal = jnp.asarray(cell_average(jnp.asarray(cell_size)))
        kernel = _CellAveraged(kernel, diagonal)
    return IntegralOperator(kernel, rule, targets)
