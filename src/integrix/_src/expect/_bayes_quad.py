"""Bayesian quadrature: an integral with a posterior standard deviation.

A GP prior on the integrand g, conditioned on its values at N nodes, makes
the integral I = ∫ g dΠ Gaussian. Its moments need two integrals of the
kernel against the measure: the kernel means zₙ = ∫ k(x, xₙ) dΠ(x) and the
initial error ∬ k(x, x′) dΠ(x) dΠ(x′). A kernel may supply them in closed
form through the kernel-mean protocol; otherwise integrix integrates them.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import NamedTuple, Protocol, runtime_checkable

import einx
import gaussx_infer
import jax
import jax.numpy as jnp
import lineax as lx
import numpy as np
from functax.quad import gauss_legendre, sphere_gauss_legendre
from jax.core import Tracer
from jaxtyping import Array, Float

from integrix._src.expect._expectation import Expectation
from integrix._src.expect._kernel_expectations import AnalyticalPsiStatistics
from integrix._src.expect._measures import Box, Empirical, Sphere, WeightedBox
from integrix._src.rule._rule import integrate
from integrix.exceptions import ValidationError


__all__ = [
    "KernelLike",
    "bayes_quad",
    "initial_error",
    "kernel_mean",
    "rule_error",
]

# The Gaussian is integrated in whitened coordinates ξ = L⁻¹(x − μ) over
# [−9, 9]ᴰ; the mass outside is at most 2 D Φ(−9) ≈ 2D × 10⁻¹⁹.
_TRUNCATION = 9.0
# Nodes whose kernel means are integrated at once: bounds the memory of the
# (2m)ᴰ-point tensor rule each node needs.
_BATCH_SIZE = 16

type Measure = gaussx_infer.GaussianState | Box | WeightedBox | Sphere | Empirical


@runtime_checkable
class KernelLike(Protocol):
    """A kernel: anything with ``pairwise(x, x′)`` returning k(x, x′).

    kernellib's pointwise kernels satisfy it structurally. A kernel may also
    define closed forms, looked up by name and called with plain arrays; a
    method that raises `NotImplementedError` (a ν or a dimension it does not
    cover) falls back to numerical integration:

    - ``gaussian_kernel_mean(mean, cov, nodes)``: (D,), (D, D), (N, D) → (N,)
    - ``gaussian_initial_error(mean, cov)``: (D,), (D, D) → ()
    - ``box_kernel_mean(lower, upper, nodes)``: (D,), (D,), (N, D) → (N,)
    - ``box_initial_error(lower, upper)``: (D,), (D,) → ()

    The box methods integrate against the uniform probability measure, so
    they return averages, not volumes. A kernel with `AnalyticalPsiStatistics`
    supplies Gaussian kernel means through ``psi1``.

    `integrix.operator` looks up three more optional extras by name:

    - ``features(x)``: (P, D) → (P, R) features with k(x, x′) = φ(x)ᵀ φ(x′),
      which `IntegralOperator` uses for its low-rank path.
    - ``cell_average(cell_size)``: (D,) → (), the kernel averaged over a cell
      of that size centred on the source, used in place of k(x, x) where a
      singular kernel meets a coincident point.
    - ``is_translation_invariant``: an attribute, ``True`` when k(x, x′)
      depends only on x − x′, which lets `convolution` use the FFT.

    Examples:
        >>> import jax.numpy as jnp
        >>> class Linear:
        ...     def pairwise(self, x, x_prime):
        ...         return jnp.dot(x, x_prime)
        >>> float(Linear().pairwise(jnp.ones(2), jnp.ones(2)))
        2.0
    """

    def pairwise(
        self, x: Float[Array, " dim"], x_prime: Float[Array, " dim"]
    ) -> Float[Array, ""]:
        """Evaluate k(x, x′) at one pair of points.

        Args:
            x: The first point.
            x_prime: The second point.

        Returns:
            The kernel value.
        """
        ...


class _Chart(NamedTuple):
    """A measure written as a density on a box in rule coordinates ξ.

    Attributes:
        lower: The lower corner of the box in ξ.
        upper: The upper corner of the box in ξ.
        to_points: The map from ξ (P, D) to points x (P, D).
        density: dΠ/dξ at ξ (P, D), returning (P,).
        to_chart: The map from points x (N, D) to ξ, where the splits go.
    """

    lower: Array
    upper: Array
    to_points: Callable[[Array], Array]
    density: Callable[[Array], Array]
    to_chart: Callable[[Array], Array]


def _safe_sqrt(squared: Float[Array, ""]) -> Float[Array, ""]:
    """√max(s, 0) with a zero gradient where s ≤ 0.

    The plain square root has an infinite derivative at zero, so an error
    that is exactly zero (a rule that matches an empirical measure) would
    give a NaN gradient; the inactive branch takes √1 instead.

    Args:
        squared: The squared error s, which round-off can make negative.

    Returns:
        The error √s where s > 0, and 0 elsewhere.
    """
    positive = squared > 0.0
    return jnp.where(positive, jnp.sqrt(jnp.where(positive, squared, 1.0)), 0.0)


def _gram(
    kernel: KernelLike,
    left: Float[Array, "row dim"],
    right: Float[Array, "col dim"],
) -> Float[Array, "row col"]:
    """The kernel matrix K_rc = k(x_r, x_c).

    Args:
        kernel: The kernel.
        left: The row points.
        right: The column points.

    Returns:
        The kernel matrix.
    """

    def row(x: Float[Array, " dim"]) -> Float[Array, " col"]:
        return jax.vmap(lambda x_prime: kernel.pairwise(x, x_prime))(right)

    return jax.vmap(row)(left)


def _base_rule(rule: object) -> tuple[Array, Array]:
    """The nodes and weights of a one-dimensional rule on [−1, 1].

    Args:
        rule: A rule with ``nodes`` and ``weights`` on [−1, 1], or ``None``
            for 32-point Gauss–Legendre.

    Returns:
        The nodes and weights as JAX arrays, traced if the rule is.

    Raises:
        ValidationError: If the rule is not one-dimensional or its weights
            do not sum to 2, the length of [−1, 1], to within 100 ε of
            their dtype; the sum is checked only when the weights are concrete.
    """
    if rule is None:
        rule = gauss_legendre(32)
    nodes = getattr(rule, "nodes", None)
    weights = getattr(rule, "weights", None)
    if nodes is None or weights is None:
        raise ValidationError(
            "'rule' must be a one-dimensional rule with 'nodes' and 'weights' "
            f"on [-1, 1], got {type(rule).__name__}"
        )
    nodes = jnp.asarray(nodes)
    weights = jnp.asarray(weights)
    if nodes.ndim != 1 or nodes.shape != weights.shape:
        raise ValidationError(
            "'rule' must be a one-dimensional rule with 'nodes' and 'weights' "
            f"on [-1, 1], got {type(rule).__name__}"
        )
    if isinstance(weights, Tracer):
        return nodes, weights
    # A float32 rule's sum is off by a few ulps, so the tolerance scales with ε.
    tolerance = max(1e-8, 100 * float(jnp.finfo(weights.dtype).eps))
    if abs(float(weights.sum()) - 2.0) > tolerance:
        raise ValidationError(
            "'rule' must be a rule on [-1, 1] (weights summing to 2), got a "
            f"weight sum of {float(weights.sum())}"
        )
    return nodes, weights


def _tensor_rule(
    lower: Float[Array, " dim"],
    upper: Float[Array, " dim"],
    split: Float[Array, " dim"],
    base: tuple[Array, Array],
) -> tuple[Float[Array, "point dim"], Float[Array, " point"]]:
    """The base rule on [l_d, s_d] and [s_d, u_d], tensored over dimensions.

    Splitting at s puts a kernel's kink at a node on the boundary of every
    piece, so Gauss–Legendre keeps its fast convergence on Matérn kernels.

    Args:
        lower: The lower corner l.
        upper: The upper corner u.
        split: The split point s, clipped into the box.
        base: The rule's nodes and weights on [−1, 1].

    Returns:
        The (2m)ᴰ points and their weights, which sum to the box's volume.
    """
    base_nodes, base_weights = base
    nodes = jnp.asarray(base_nodes, lower.dtype)
    weights = jnp.asarray(base_weights, lower.dtype)
    split = jnp.clip(split, lower, upper)
    # each piece [a, b] maps ξ ↦ (a + b)/2 + (b − a)/2 ξ, with weights (b − a)/2 ω
    left_points = einx.add(
        "dim, dim node -> dim node",
        0.5 * (lower + split),
        einx.multiply("dim, node -> dim node", 0.5 * (split - lower), nodes),
    )
    right_points = einx.add(
        "dim, dim node -> dim node",
        0.5 * (split + upper),
        einx.multiply("dim, node -> dim node", 0.5 * (upper - split), nodes),
    )
    left_weights = einx.multiply(
        "dim, node -> dim node", 0.5 * (split - lower), weights
    )
    right_weights = einx.multiply(
        "dim, node -> dim node", 0.5 * (upper - split), weights
    )
    points_1d = einx.id("dim a, dim b -> dim (a + b)", left_points, right_points)
    weights_1d = einx.id("dim a, dim b -> dim (a + b)", left_weights, right_weights)
    # every combination of one 1-D node per dimension (static indices)
    dim, size = points_1d.shape
    combos = jnp.asarray(np.indices((size,) * dim).reshape(dim, -1))
    points = einx.get_at("dim [node], dim point -> point dim", points_1d, combos)
    point_weights = einx.get_at(
        "dim [node], dim point -> dim point", weights_1d, combos
    )
    return points, einx.prod("[dim] point", point_weights)


def _chart(measure: Measure, base: tuple[Array, Array]) -> _Chart:
    """Write a Gaussian or a box measure as a density on a box.

    Args:
        measure: The measure.
        base: The rule's nodes and weights on [−1, 1].

    Returns:
        The chart.

    Raises:
        ValidationError: If the measure is a sphere or an empirical measure,
            which are integrated by their points.
    """
    if isinstance(measure, gaussx_infer.GaussianState):
        mean = measure.mean
        # Σ = L Lᵀ
        factor = jnp.linalg.cholesky(measure.cov.as_matrix())
        dim = mean.shape[0]
        bound = jnp.full((dim,), _TRUNCATION, mean.dtype)

        def to_points(xi: Float[Array, "point dim"]) -> Float[Array, "point dim"]:
            # x = μ + L ξ
            scaled = einx.dot("point col, row col -> point row", xi, factor)
            return einx.add("dim, point dim -> point dim", mean, scaled)

        def density(xi: Float[Array, "point dim"]) -> Float[Array, " point"]:
            # φ(ξ) = (2π)^{−D/2} exp(−½ |ξ|²)
            squared = einx.sum("point [dim]", xi**2)
            return jnp.exp(-0.5 * squared) / (2.0 * jnp.pi) ** (dim / 2)

        def to_chart(x: Float[Array, "node dim"]) -> Float[Array, "node dim"]:
            # ξ = L⁻¹ (x − μ), one triangular solve per node
            centred = einx.subtract("node dim, dim -> node dim", x, mean)
            lower = lx.MatrixLinearOperator(factor, lx.lower_triangular_tag)
            whiten = lambda c: lx.linear_solve(lower, c, lx.Triangular()).value
            return jax.vmap(whiten)(centred)

        return _Chart(-bound, bound, to_points, density, to_chart)

    if not isinstance(measure, Box | WeightedBox):
        raise ValidationError(
            f"{type(measure).__name__} is integrated by its points, not on a chart"
        )
    lower, upper = measure.lower, measure.upper
    identity = lambda x: x
    if isinstance(measure, Box):
        volume = einx.prod("[dim]", upper - lower)
        return _Chart(
            lower,
            upper,
            identity,
            lambda x: jnp.full(x.shape[:1], 1.0 / volume, x.dtype),
            identity,
        )
    # Z = ∫ ρ dx over the box, by the same rule split at the centre
    points, weights = _tensor_rule(lower, upper, 0.5 * (lower + upper), base)
    densities = jax.vmap(measure.density)(points)
    normaliser = integrate(weights, densities).value
    return _Chart(
        lower,
        upper,
        identity,
        lambda x: jax.vmap(measure.density)(x) / normaliser,
        identity,
    )


def _chart_means(
    kernel: KernelLike,
    chart: _Chart,
    base: tuple[Array, Array],
    splits: Float[Array, "node dim"],
    nodes: Float[Array, "node dim"],
) -> Float[Array, " node"]:
    """Kernel means on a chart, each with the rule split at its node.

    Args:
        kernel: The kernel.
        chart: The measure as a density on a box.
        base: The rule's nodes and weights on [−1, 1].
        splits: Each node in chart coordinates.
        nodes: The nodes xₙ.

    Returns:
        zₙ = ∫ k(x, xₙ) dΠ(x).
    """

    def one(split_and_node: tuple[Array, Array]) -> Float[Array, ""]:
        split, node = split_and_node
        xi, weights = _tensor_rule(chart.lower, chart.upper, split, base)
        # wₚ dΠ/dξ(ξₚ)
        masses = weights * chart.density(xi)
        values = jax.vmap(lambda x: kernel.pairwise(x, node))(chart.to_points(xi))
        # zₙ = ∑ₚ wₚ ρ(ξₚ) k(x(ξₚ), xₙ), summed pairwise
        return integrate(masses, values).value

    return jax.lax.map(one, (splits, nodes), batch_size=_BATCH_SIZE)


def _atoms(
    measure: Measure, rule: object
) -> tuple[Float[Array, "atom dim"], Float[Array, " atom"]] | None:
    """The points and probability weights of a measure that is a finite sum.

    Args:
        measure: The measure.
        rule: The rule passed by the caller.

    Returns:
        The atoms and their weights summing to one, or ``None`` for a
        measure integrated on a chart.

    Raises:
        ValidationError: If a sphere's rule is not a sphere rule, or a gaussx
            integrator has no points.
    """
    if isinstance(measure, Empirical):
        weights = measure.weights / jnp.sum(measure.weights)
        return measure.samples, weights
    if isinstance(measure, Sphere):
        rule = sphere_gauss_legendre(32) if rule is None else rule
        unit_nodes = jnp.asarray(getattr(rule, "nodes", None))
        if unit_nodes.ndim != 2 or unit_nodes.shape[1] != 3:
            raise ValidationError(
                "a Sphere needs a sphere rule with (Q, 3) unit-vector nodes, "
                f"got {type(rule).__name__}"
            )
        weights = jnp.asarray(getattr(rule, "weights", None), unit_nodes.dtype)
        return measure.radius * unit_nodes, weights / jnp.sum(weights)
    if isinstance(rule, gaussx_infer.AbstractIntegrator):
        if not isinstance(measure, gaussx_infer.GaussianState):
            raise ValidationError(
                "a gaussx integrator integrates only against a GaussianState"
            )
        try:
            points, mean_weights, _ = rule.points_and_weights(measure)
        except NotImplementedError as error:
            raise ValidationError(
                f"{type(rule).__name__} has no points to integrate a kernel with"
            ) from error
        return points, mean_weights
    return None


def _check_nodes(measure: Measure, nodes: Array) -> None:
    """Check that the nodes are (N, D) in the measure's dimension.

    Args:
        measure: The measure.
        nodes: The nodes.

    Raises:
        ValidationError: If they are not.
    """
    if isinstance(measure, gaussx_infer.GaussianState):
        dim = measure.mean.shape[0]
    elif isinstance(measure, Sphere):
        dim = 3
    elif isinstance(measure, Empirical):
        dim = measure.samples.shape[1]
    else:
        dim = measure.lower.shape[0]
    if nodes.ndim != 2 or nodes.shape[1] != dim:
        raise ValidationError(
            f"'nodes' must be (N, {dim}) for this measure, got shape {nodes.shape}"
        )


def _closed_form(kernel: object, name: str, *args: Array) -> Array | None:
    """Call a kernel's closed form by name, or return ``None`` without one.

    Args:
        kernel: The kernel.
        name: The method's name in the kernel-mean protocol.
        *args: Its array arguments.

    Returns:
        The method's value, or ``None`` if the kernel has no such method or
        it raised `NotImplementedError`.
    """
    method = getattr(kernel, name, None)
    if method is None:
        return None
    try:
        return method(*args)
    except NotImplementedError:
        return None


def kernel_mean(
    kernel: KernelLike,
    measure: Measure,
    nodes: Float[Array, "node dim"],
    *,
    rule: object = None,
) -> Float[Array, " node"]:
    """Kernel means zₙ = ∫ k(x, xₙ) dΠ(x), in closed form when the kernel has one.

    Algorithm:
        1. A Gaussian or a box: the kernel's closed form when it defines the
           matching method of `KernelLike` (or, for a Gaussian, `psi1` of
           `AnalyticalPsiStatistics`).
        2. An empirical measure, a sphere, or a Gaussian with a gaussx
           integrator: the weighted sum over its points.
        3. Otherwise, a box in the measure's coordinates (whitened and cut at
           ±9 for a Gaussian), with the rule on [l_d, xₙ_d] and [xₙ_d, u_d] in
           each dimension, so a kernel's kink at xₙ sits on the pieces' edges.

    Each node costs (2m)ᴰ kernel evaluations for an m-point rule in step 3, so
    this suits the few dimensions of a band or a field point.

    Args:
        kernel: The kernel k.
        measure: The probability measure Π: a `gaussx_infer.GaussianState`, `Box`,
            `WeightedBox`, `Sphere` or `Empirical`.
        nodes: The nodes xₙ.
        rule: For step 3, a one-dimensional rule on [−1, 1] (32-point
            Gauss–Legendre by default); for a Gaussian, a gaussx integrator
            instead; for a sphere, a functax sphere rule
            (``sphere_gauss_legendre(32)`` by default).

    Returns:
        The kernel means z.

    Raises:
        ValidationError: If the nodes do not match the measure's dimension or
            the rule does not suit the measure.

    Examples:
        The RBF mean against the uniform measure on [−1, 1]:

        >>> import jax.numpy as jnp
        >>> from jax.scipy.special import erf
        >>> class RBF:
        ...     def pairwise(self, x, x_prime):
        ...         return jnp.exp(-0.5 * jnp.sum((x - x_prime) ** 2))
        >>> box = Box(jnp.array([-1.0]), jnp.array([1.0]))
        >>> z = kernel_mean(RBF(), box, jnp.array([[0.0]]))
        >>> exact = jnp.sqrt(jnp.pi / 2) * erf(1 / jnp.sqrt(2.0))
        >>> bool(jnp.allclose(z, exact, rtol=1e-12))
        True

        An empirical measure gives an exact average:

        >>> cloud = Empirical(jnp.array([[0.0], [1.0]]))
        >>> kernel_mean(RBF(), cloud, jnp.array([[0.0]])).shape
        (1,)
    """
    nodes = jnp.asarray(nodes)
    _check_nodes(measure, nodes)
    if isinstance(measure, gaussx_infer.GaussianState):
        cov = measure.cov.as_matrix()
        closed = _closed_form(kernel, "gaussian_kernel_mean", measure.mean, cov, nodes)
        if closed is not None:
            return closed
        if isinstance(kernel, AnalyticalPsiStatistics):
            return kernel.psi1(measure, nodes)
    if isinstance(measure, Box):
        closed = _closed_form(
            kernel, "box_kernel_mean", measure.lower, measure.upper, nodes
        )
        if closed is not None:
            return closed

    atoms = _atoms(measure, rule)
    if atoms is not None:
        points, weights = atoms
        # zₙ = ∑ₚ wₚ k(xₚ, xₙ), summed pairwise over the atoms
        return integrate(weights, _gram(kernel, points, nodes), axis=0).value

    base = _base_rule(rule)
    chart = _chart(measure, base)
    return _chart_means(kernel, chart, base, chart.to_chart(nodes), nodes)


def initial_error(
    kernel: KernelLike,
    measure: Measure,
    *,
    rule: object = None,
) -> Float[Array, ""]:
    """The initial error ∬ k(x, x′) dΠ(x) dΠ(x′), the variance of I before any node.

    Algorithm:
        1. A Gaussian or a box: the kernel's closed form when it defines the
           matching method of `KernelLike`.
        2. An empirical measure, a sphere, or a Gaussian with a gaussx
           integrator: wᵀ K w over its points.
        3. Otherwise, ∫ z(x′) dΠ(x′): the outer integral with the rule split at
           the box's centre, and each inner kernel mean z(x′) by
           `kernel_mean`'s rule split at x′.

    Args:
        kernel: The kernel k.
        measure: The probability measure Π.
        rule: As in `kernel_mean`.

    Returns:
        The initial error, a scalar.

    Raises:
        ValidationError: If the rule does not suit the measure.

    Examples:
        A constant kernel has initial error equal to the constant:

        >>> import jax.numpy as jnp
        >>> class Constant:
        ...     def pairwise(self, x, x_prime):
        ...         return jnp.asarray(2.0)
        >>> box = Box(jnp.zeros(2), jnp.ones(2))
        >>> bool(jnp.allclose(initial_error(Constant(), box), 2.0))
        True
    """
    if isinstance(measure, gaussx_infer.GaussianState):
        cov = measure.cov.as_matrix()
        closed = _closed_form(kernel, "gaussian_initial_error", measure.mean, cov)
        if closed is not None:
            return closed
    if isinstance(measure, Box):
        closed = _closed_form(kernel, "box_initial_error", measure.lower, measure.upper)
        if closed is not None:
            return closed

    atoms = _atoms(measure, rule)
    if atoms is not None:
        points, weights = atoms
        # wᵀ K w
        return einx.dot(
            "row, row col, col ->", weights, _gram(kernel, points, points), weights
        )

    base = _base_rule(rule)
    chart = _chart(measure, base)
    centre = 0.5 * (chart.lower + chart.upper)
    outer, outer_weights = _tensor_rule(chart.lower, chart.upper, centre, base)
    # vₚ dΠ/dξ(ξₚ)
    outer_masses = outer_weights * chart.density(outer)
    inner = _chart_means(kernel, chart, base, outer, chart.to_points(outer))
    # ∬ k dΠ dΠ = ∑ₚ vₚ z(xₚ), summed pairwise
    return integrate(outer_masses, inner).value


def _moments(
    kernel: KernelLike,
    measure: Measure,
    nodes: Float[Array, "node dim"],
    rule: object,
) -> tuple[Float[Array, "row col"], Float[Array, " node"], Float[Array, ""]]:
    """The kernel matrix, the kernel means and the initial error.

    Args:
        kernel: The kernel.
        measure: The measure.
        nodes: The nodes.
        rule: As in `kernel_mean`.

    Returns:
        K, z and ∬ k dΠ dΠ.
    """
    nodes = jnp.asarray(nodes)
    means = kernel_mean(kernel, measure, nodes, rule=rule)
    prior_variance = initial_error(kernel, measure, rule=rule)
    return _gram(kernel, nodes, nodes), means, prior_variance


def bayes_quad(
    kernel: KernelLike,
    measure: Measure,
    nodes: Float[Array, "node dim"],
    values: Float[Array, " node"],
    *,
    rule: object = None,
    jitter: float = 1e-10,
) -> Expectation:
    """Bayesian quadrature: I = ∫ g dΠ with its posterior mean and standard deviation.

        𝔼[I ∣ g] = zᵀ K⁻¹ g
        𝕍[I ∣ g] = ∬ k dΠ dΠ − zᵀ K⁻¹ z

    with g ~ GP(0, k), its values g at the nodes, K the kernel matrix and z
    the kernel means (`kernel_mean`).

    Algorithm:
        1. K, z and the initial error ∬ k dΠ dΠ (`initial_error`).
        2. The joint covariance of (g, I): [[K + ε k̄ I, z], [zᵀ, ∬ k dΠ dΠ]],
           with the jitter ε scaled by the mean prior variance k̄ of K's
           diagonal.
        3. Condition on the first N entries with `gaussx_infer.conditional`.

    Args:
        kernel: The kernel k of the prior on g.
        measure: The probability measure Π.
        nodes: The nodes xₙ.
        values: The integrand's values gₙ = g(xₙ).
        rule: As in `kernel_mean`.
        jitter: ε, relative to the mean of K's diagonal. Smooth kernels make
            K ill-conditioned, so the default adds 10⁻¹⁰ of it; 0 adds none.

    Returns:
        An `Expectation` whose ``value`` is 𝔼[I ∣ g], ``standard_error`` is
        √𝕍[I ∣ g] (clipped at zero) and ``n_samples`` is N.

    Raises:
        ValidationError: If ``values`` is not (N,) for N nodes, or as
            `kernel_mean`.

    References:
        Briol, F.-X., Oates, C. J., Girolami, M., Osborne, M. A. and
        Sejdinovic, D. (2019). Probabilistic integration: a role in
        statistical computation? Statistical Science 34(1), 1–22.

    Examples:
        Under a Brownian-motion kernel min(x, x′) on [0, 1] the posterior mean
        is the trapezoid rule through g(0) = 0:

        >>> import jax.numpy as jnp
        >>> class Brownian:
        ...     def pairwise(self, x, x_prime):
        ...         return jnp.minimum(x, x_prime)[0]
        >>> box = Box(jnp.array([0.0]), jnp.array([1.0]))
        >>> nodes = jnp.array([[0.25], [0.5], [1.0]])
        >>> values = jnp.array([1.0, 0.5, 2.0])
        >>> result = bayes_quad(Brownian(), box, nodes, values, jitter=0.0)
        >>> trapezoid = (
        ...     0.25 * (0 + 1) / 2 + 0.25 * (1 + 0.5) / 2 + 0.5 * (0.5 + 2) / 2
        ... )
        >>> bool(jnp.allclose(result.value, trapezoid))
        True
        >>> result.standard_error.shape, result.n_samples
        ((), 3)
    """
    values = jnp.asarray(values)
    nodes = jnp.asarray(nodes)
    if values.shape != nodes.shape[:1]:
        raise ValidationError(
            f"'values' must have one entry per node, got shape {values.shape} "
            f"for {nodes.shape[0]} nodes"
        )
    gram, means, prior_variance = _moments(kernel, measure, nodes, rule)
    count = nodes.shape[0]
    # K + ε k̄ I
    scale = jitter * jnp.mean(jnp.diagonal(gram))
    noisy_gram = gram + scale * jnp.eye(count, dtype=gram.dtype)
    # the joint covariance of (g, I)
    joint = jnp.block(
        [
            [noisy_gram, einx.id("node -> node 1", means)],
            [einx.id("node -> 1 node", means), einx.id(" -> 1 1", prior_variance)],
        ]
    )
    covariance = lx.MatrixLinearOperator(joint, lx.positive_semidefinite_tag)
    posterior_mean, posterior_cov = gaussx_infer.conditional(
        jnp.zeros(count + 1, joint.dtype),
        covariance,
        jnp.arange(count),
        values,
    )
    variance = posterior_cov.as_matrix()[0, 0]
    return Expectation(
        value=posterior_mean[0],
        standard_error=_safe_sqrt(variance),
        n_samples=count,
    )


def rule_error(
    kernel: KernelLike,
    measure: Measure,
    nodes: Float[Array, "node dim"],
    weights: Float[Array, " node"],
    *,
    rule: object = None,
) -> Float[Array, ""]:
    """The worst-case error of a rule over the unit ball of the kernel's RKHS.

        e(w)² = ∬ k dΠ dΠ − 2 wᵀ z + wᵀ K w

    the maximum mean discrepancy between Π and the rule ∑ₙ wₙ δ(x − xₙ). With
    the Bayesian-quadrature weights w = K⁻¹ z it equals √𝕍[I ∣ g].

    Args:
        kernel: The kernel k.
        measure: The probability measure Π.
        nodes: The rule's nodes xₙ.
        weights: Its weights wₙ, for an average against Π (they sum to about
            one for a probability measure).
        rule: As in `kernel_mean`, for the integrals the error needs.

    Returns:
        e(w), clipped at zero before the square root.

    Raises:
        ValidationError: If ``weights`` is not (N,) for N nodes, or as
            `kernel_mean`.

    Examples:
        The midpoint rule on [0, 1] under a Brownian-motion kernel:

        >>> import jax.numpy as jnp
        >>> class Brownian:
        ...     def pairwise(self, x, x_prime):
        ...         return jnp.minimum(x, x_prime)[0]
        >>> box = Box(jnp.array([0.0]), jnp.array([1.0]))
        >>> error = rule_error(
        ...     Brownian(), box, jnp.array([[0.5]]), jnp.array([1.0])
        ... )
        >>> bool(error > 0)
        True
    """
    weights = jnp.asarray(weights)
    nodes = jnp.asarray(nodes)
    if weights.shape != nodes.shape[:1]:
        raise ValidationError(
            f"'weights' must have one entry per node, got shape {weights.shape} "
            f"for {nodes.shape[0]} nodes"
        )
    gram, means, prior_variance = _moments(kernel, measure, nodes, rule)
    # wᵀ K w
    quadratic = einx.dot("row, row col, col ->", weights, gram, weights)
    # 2 wᵀ z
    cross = 2.0 * einx.dot("node, node ->", weights, means)
    squared = prior_variance - cross + quadratic
    return _safe_sqrt(squared)
