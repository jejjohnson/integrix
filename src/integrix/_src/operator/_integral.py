"""The discretised integral operator (𝒦f)(xᵢ) ≈ ∑ⱼ k(xᵢ, sⱼ) wⱼ f(sⱼ) and its FFT form.

`IntegralOperator` sums a `KernelLike` kernel against a functax rule at a set
of target points, in blocks of targets so that the kernel matrix is never
formed; `convolution` applies a translation-invariant kernel on a regular
grid by FFT.
"""

from __future__ import annotations

from typing import Any

import einx
import equinox as eqx
import jax
import jax.numpy as jnp
import lineax as lx
from jax.core import Tracer
from jaxtyping import Array, Float

from integrix._src.expect._bayes_quad import KernelLike, _gram
from integrix._typing import RuleLike
from integrix.exceptions import ValidationError


__all__ = [
    "IntegralOperator",
    "convolution",
]

_BOUNDARIES = ("constant", "wrap")


def _rule_arrays(
    rule: RuleLike,
) -> tuple[Float[Array, "node dim"], Float[Array, " node"]]:
    """The nodes of a rule as rows of coordinates, and its weights as a vector.

    A rule's weights may keep the shape of a grid (functax's ``cell_area``),
    and its nodes may be scalars (a 1-D rule) or carry a trailing axis of D
    coordinates; both are flattened in the weights' (row-major) order.

    Args:
        rule: A rule with ``nodes`` and ``weights``.

    Returns:
        The nodes sⱼ, one row per node, and the weights wⱼ.

    Raises:
        ValidationError: If the rule has no ``nodes``, or its nodes do not
            have the weights' shape with or without a trailing axis.
    """
    nodes = getattr(rule, "nodes", None)
    if nodes is None:
        raise ValidationError(
            f"'rule' must have 'nodes' and 'weights', got {type(rule).__name__}"
        )
    nodes = jnp.asarray(nodes)
    weights = jnp.asarray(rule.weights)
    rank = weights.ndim
    if nodes.shape[:rank] != weights.shape or nodes.ndim > rank + 1:
        raise ValidationError(
            f"'rule' nodes must have the weights' shape {weights.shape}, with or "
            f"without a trailing coordinate axis, got shape {nodes.shape}"
        )
    names = " ".join(f"g{axis}" for axis in range(rank))
    flat_weights = einx.id(f"{names} -> ({names})", weights)
    if nodes.ndim == rank:
        flat_nodes = einx.id(f"{names} -> ({names}) 1", nodes)
    else:
        flat_nodes = einx.id(f"{names} d -> ({names}) d", nodes)
    return flat_nodes, flat_weights


def _target_blocks(
    targets: Float[Array, "target dim"], chunk: int
) -> Float[Array, "block chunk dim"]:
    """The targets padded to whole blocks of ``chunk`` rows.

    The padding repeats the last target, so a kernel evaluated on it stays
    finite; the padded rows are cut from every result.

    Args:
        targets: The target points xᵢ.
        chunk: Targets per block.

    Returns:
        The targets in blocks.
    """
    num_targets = targets.shape[0]
    num_blocks = -(-num_targets // chunk)
    padding = num_blocks * chunk - num_targets
    padded = jnp.pad(targets, ((0, padding), (0, 0)), mode="edge")
    return einx.id("(block chunk) d -> block chunk d", padded, chunk=chunk)


def _has_features(kernel: object) -> bool:
    """Whether a kernel offers the low-rank ``features(x)`` extra."""
    return callable(getattr(kernel, "features", None))


class IntegralOperator(eqx.Module):
    """The discretised integral operator, applied without forming K.

        (𝒦f)(xᵢ) ≈ ∑ⱼ k(xᵢ, sⱼ) wⱼ f(sⱼ),    i = 1, …, M,  j = 1, …, N

    The kernel k comes through integrix's `KernelLike` protocol, the nodes
    sⱼ and weights wⱼ from a rule (functax's ``Rule``), and the targets xᵢ
    are any M points. A rule whose weights keep a grid's shape is read in
    row-major order, so values carry one flat axis of N entries.

    Algorithm:
        1. Low-rank path, when the kernel has ``features(x)`` returning
           φ(x) of shape (P, R): (𝒦f)(x) = φ(x)ᵀ (Φ_sᵀ (w ⊙ f)).
        2. Otherwise map over blocks of ``chunk`` targets with
           `jax.lax.map`, evaluate k(xᵢ, sⱼ) for the block and contract it
           with w ⊙ f over the nodes, so memory is O(chunk × N), never
           O(M × N).

    On the dense path ``__call__`` has a custom VJP: the cotangent of the
    values is `adjoint`, and the cotangent of the operator's own arrays (a
    kernel's parameters, the targets, the rule) is taken through the same
    blocks recomputed, so the backward pass keeps the forward pass's memory.

    Attributes:
        kernel: k, any `KernelLike` (``pairwise(x, x′)`` at one pair of
            points).
        rule: The nodes sⱼ and weights wⱼ.
        targets: The target points xᵢ, one row each.
        chunk: Targets per block on the dense path.

    Raises:
        ValidationError: If the targets are not a matrix, their dimension
            differs from the nodes', or ``chunk`` is not positive.

    Examples:
        𝒦 applied to the constant 1 under the uniform measure on [0, 1] is
        the kernel mean, ∫₀¹ k(x, s) ds:

        >>> import jax.numpy as jnp
        >>> from functax.quad import gauss_legendre
        >>> from jax.scipy.special import erf
        >>> class RBF:
        ...     def pairwise(self, x, x_prime):
        ...         return jnp.exp(-0.5 * jnp.sum((x - x_prime) ** 2) / 0.2**2)
        >>> targets = jnp.linspace(0.0, 1.0, 5)[:, None]
        >>> op = IntegralOperator(RBF(), gauss_legendre(32, (0.0, 1.0)), targets)
        >>> scale = 0.2 * jnp.sqrt(2.0)
        >>> exact = (
        ...     0.2
        ...     * jnp.sqrt(jnp.pi / 2)
        ...     * (erf((1 - targets[:, 0]) / scale) + erf(targets[:, 0] / scale))
        ... )
        >>> bool(jnp.allclose(op(jnp.ones(32)), exact, atol=1e-12))
        True

        Leading axes of the values are batch axes:

        >>> op(jnp.ones((3, 32))).shape
        (3, 5)
    """

    kernel: KernelLike
    rule: RuleLike
    targets: Float[Array, "target dim"] = eqx.field(converter=jnp.asarray)
    chunk: int = eqx.field(static=True, default=1024)

    def __check_init__(self) -> None:
        """Check the targets' shape against the nodes, and the block size."""
        if self.targets.ndim != 2:
            raise ValidationError(
                "'targets' must be a matrix with one row per point, got shape "
                f"{self.targets.shape}"
            )
        nodes, _ = _rule_arrays(self.rule)
        if nodes.shape[1] != self.targets.shape[1]:
            raise ValidationError(
                f"'targets' must have the nodes' dimension {nodes.shape[1]}, got "
                f"{self.targets.shape[1]}"
            )
        if isinstance(self.chunk, bool) or self.chunk < 1:
            raise ValidationError(f"'chunk' must be a positive int, got {self.chunk!r}")

    @property
    def num_nodes(self) -> int:
        """N, the number of nodes of the rule."""
        return int(jnp.size(jnp.asarray(self.rule.weights)))

    def _check_last_axis(self, array: Array, name: str, size: int) -> None:
        """Check that an argument has ``size`` entries along its last axis."""
        if array.ndim == 0 or array.shape[-1] != size:
            raise ValidationError(
                f"'{name}' must have {size} entries along its last axis, got "
                f"shape {array.shape}"
            )

    def __call__(
        self, values: Float[Array, "*batch node"]
    ) -> Float[Array, "*batch target"]:
        """Apply 𝒦: (𝒦f)(xᵢ) ≈ ∑ⱼ k(xᵢ, sⱼ) wⱼ fⱼ.

        Args:
            values: The values fⱼ = f(sⱼ) at the nodes.

        Returns:
            (𝒦f)(xᵢ) at the targets.

        Raises:
            ValidationError: If the values do not have N entries along their
                last axis.
        """
        values = jnp.asarray(values)
        self._check_last_axis(values, "values", self.num_nodes)
        if _has_features(self.kernel):
            return _low_rank_apply(self, values)
        return _dense_apply_vjp((self, values))

    def adjoint(
        self, residual: Float[Array, "*batch target"]
    ) -> Float[Array, "*batch node"]:
        """The transpose (K W)ᵀ r: gⱼ = wⱼ ∑ᵢ k(xᵢ, sⱼ) rᵢ.

        This is the Euclidean adjoint, ⟨𝒦f, r⟩ = ⟨f, 𝒦ᵀr⟩ with plain dot
        products on both sides, and the reverse-mode derivative of
        ``__call__`` in the values.

        Args:
            residual: The residual rᵢ at the targets.

        Returns:
            The adjoint gⱼ at the nodes.

        Raises:
            ValidationError: If the residual does not have M entries along its
                last axis.
        """
        residual = jnp.asarray(residual)
        self._check_last_axis(residual, "residual", self.targets.shape[0])
        _, weights = _rule_arrays(self.rule)
        kernel_sum = _transpose_sum(self, residual)
        return einx.multiply("... node, node -> ... node", kernel_sum, weights)

    def weighted_adjoint(
        self,
        residual: Float[Array, "*batch target"],
        target_weights: Float[Array, " target"],
    ) -> Float[Array, "*batch node"]:
        """The L² adjoint on a target rule: gⱼ = ∑ᵢ k(xᵢ, sⱼ) vᵢ rᵢ.

        With weights vᵢ on the targets, ⟨𝒦f, r⟩_v = ∑ᵢ vᵢ rᵢ (𝒦f)ᵢ equals
        ⟨f, g⟩_w = ∑ⱼ wⱼ fⱼ gⱼ: the operator with the transposed kernel
        k*(s, x) = k(x, s), integrated against the target rule. In matrix
        form it is W⁻¹ (K W)ᵀ V.

        Args:
            residual: The residual rᵢ at the targets.
            target_weights: The weights vᵢ of a rule on the targets.

        Returns:
            The L² adjoint gⱼ at the nodes.

        Raises:
            ValidationError: If the residual or the target weights do not have
                M entries along their last axis.
        """
        residual = jnp.asarray(residual)
        target_weights = jnp.asarray(target_weights)
        num_targets = self.targets.shape[0]
        self._check_last_axis(residual, "residual", num_targets)
        if target_weights.shape != (num_targets,):
            raise ValidationError(
                f"'target_weights' must have shape ({num_targets},), got "
                f"{target_weights.shape}"
            )
        weighted = einx.multiply(
            "... target, target -> ... target", residual, target_weights
        )
        return _transpose_sum(self, weighted)

    def operator(self) -> lx.FunctionLinearOperator:
        """𝒦 as a lineax operator from the N node values to the M targets.

        Its ``mv`` is ``__call__`` without the custom VJP, so lineax can
        transpose it and differentiate a solve through it.

        Returns:
            The operator, on vectors of the rule's dtype.
        """
        _, weights = _rule_arrays(self.rule)
        structure = jax.ShapeDtypeStruct((self.num_nodes,), weights.dtype)
        return lx.FunctionLinearOperator(self._plain_apply, structure)

    def _plain_apply(self, values: Float[Array, " node"]) -> Float[Array, " target"]:
        """``__call__`` without validation or the custom VJP."""
        if _has_features(self.kernel):
            return _low_rank_apply(self, values)
        return _dense_apply(self, values)


def _low_rank_apply(
    operator: IntegralOperator, values: Float[Array, "*batch node"]
) -> Float[Array, "*batch target"]:
    """φ(x)ᵀ (Φ_sᵀ (w ⊙ f)) for a kernel with features."""
    nodes, weights = _rule_arrays(operator.rule)
    target_features = operator.kernel.features(operator.targets)  # ty: ignore[unresolved-attribute]
    node_features = operator.kernel.features(nodes)  # ty: ignore[unresolved-attribute]
    # gⱼ = wⱼ fⱼ
    weighted = einx.multiply("... node, node -> ... node", values, weights)
    # c = Φ_sᵀ (w ⊙ f)
    coefficients = einx.dot(
        "node feature, ... node -> ... feature", node_features, weighted
    )
    # (𝒦f)ᵢ = φ(xᵢ)ᵀ c
    return einx.dot(
        "target feature, ... feature -> ... target", target_features, coefficients
    )


def _dense_apply(
    operator: IntegralOperator,
    values: Float[Array, "*batch node"],
    *,
    remat: bool = False,
) -> Float[Array, "*batch target"]:
    """∑ⱼ k(xᵢ, sⱼ) wⱼ fⱼ over blocks of targets, K never formed whole.

    Args:
        operator: The operator.
        values: The values fⱼ.
        remat: Recompute each block's kernel matrix on the backward pass
            (`jax.checkpoint`), so reverse mode keeps O(chunk × N) memory.

    Returns:
        (𝒦f)(xᵢ) at the targets.
    """
    nodes, weights = _rule_arrays(operator.rule)
    num_targets = operator.targets.shape[0]
    # gⱼ = wⱼ fⱼ
    weighted = einx.multiply("... node, node -> ... node", values, weights)
    blocks = _target_blocks(operator.targets, operator.chunk)

    def block_apply(block: Float[Array, "chunk dim"]) -> Float[Array, "*batch chunk"]:
        gram = _gram(operator.kernel, block, nodes)
        return einx.dot("chunk node, ... node -> ... chunk", gram, weighted)

    mapped = jax.checkpoint(block_apply) if remat else block_apply
    stacked = jax.lax.map(mapped, blocks)
    padded = einx.id("block ... chunk -> ... (block chunk)", stacked)
    return padded[..., :num_targets]


def _transpose_sum(
    operator: IntegralOperator, residual: Float[Array, "*batch target"]
) -> Float[Array, "*batch node"]:
    """∑ᵢ k(xᵢ, sⱼ) rᵢ, scanned over blocks of targets.

    Args:
        operator: The operator.
        residual: The residual rᵢ at the targets.

    Returns:
        The kernel-weighted sum at each node.
    """
    nodes, _ = _rule_arrays(operator.rule)
    if _has_features(operator.kernel):
        target_features = operator.kernel.features(operator.targets)  # ty: ignore[unresolved-attribute]
        node_features = operator.kernel.features(nodes)  # ty: ignore[unresolved-attribute]
        # c = Φ_xᵀ r
        coefficients = einx.dot(
            "target feature, ... target -> ... feature", target_features, residual
        )
        # gⱼ = φ(sⱼ)ᵀ c
        return einx.dot(
            "node feature, ... feature -> ... node", node_features, coefficients
        )

    blocks = _target_blocks(operator.targets, operator.chunk)
    num_blocks, chunk = blocks.shape[:2]
    padding = num_blocks * chunk - residual.shape[-1]
    pad_width = [(0, 0)] * (residual.ndim - 1) + [(0, padding)]
    # padded targets carry a zero residual, so they add nothing
    padded = jnp.pad(residual, pad_width)
    residual_blocks = einx.id(
        "... (block chunk) -> block ... chunk", padded, chunk=chunk
    )
    dtype = jnp.result_type(residual.dtype, nodes.dtype)
    initial = jnp.zeros((*residual.shape[:-1], nodes.shape[0]), dtype=dtype)

    def step(
        total: Float[Array, "*batch node"],
        block_and_residual: tuple[
            Float[Array, "chunk dim"], Float[Array, "*batch chunk"]
        ],
    ) -> tuple[Float[Array, "*batch node"], None]:
        block, block_residual = block_and_residual
        gram = _gram(operator.kernel, block, nodes)
        return total + einx.dot(
            "chunk node, ... chunk -> ... node", gram, block_residual
        ), None

    total, _ = jax.lax.scan(step, initial, (blocks, residual_blocks))
    return total


@eqx.filter_custom_vjp
def _dense_apply_vjp(
    operator_and_values: tuple[IntegralOperator, Float[Array, "*batch node"]],
) -> Float[Array, "*batch target"]:
    """The dense apply, with `IntegralOperator.adjoint` as its backward pass."""
    operator, values = operator_and_values
    return _dense_apply(operator, values)


@_dense_apply_vjp.def_fwd
def _dense_apply_fwd(
    perturbed: Any,
    operator_and_values: tuple[IntegralOperator, Float[Array, "*batch node"]],
) -> tuple[Float[Array, "*batch target"], None]:
    """The forward pass; nothing is saved, the backward pass recomputes."""
    del perturbed
    operator, values = operator_and_values
    return _dense_apply(operator, values), None


@_dense_apply_vjp.def_bwd
def _dense_apply_bwd(
    residuals: None,
    cotangent: Float[Array, "*batch target"],
    perturbed: Any,
    operator_and_values: tuple[IntegralOperator, Float[Array, "*batch node"]],
) -> tuple[Any, Float[Array, "*batch node"] | None]:
    """Cotangents of the operator's arrays and of the values.

    The values get 𝒦ᵀ r̄ from `IntegralOperator.adjoint`; the operator's own
    arrays, only when some are differentiated, get the VJP of the blocked
    apply with each block recomputed.
    """
    del residuals
    operator, values = operator_and_values
    operator_perturbed, values_perturbed = perturbed
    values_cotangent = operator.adjoint(cotangent) if values_perturbed else None
    if not any(jax.tree.leaves(operator_perturbed)):
        operator_cotangent = jax.tree.map(lambda _: None, operator_perturbed)
        return operator_cotangent, values_cotangent

    def apply(op: IntegralOperator) -> Float[Array, "*batch target"]:
        return _dense_apply(op, values, remat=True)

    _, pullback = eqx.filter_vjp(apply, operator)
    (full_cotangent,) = pullback(cotangent)
    operator_cotangent = jax.tree.map(
        lambda is_perturbed, grad: grad if is_perturbed else None,
        operator_perturbed,
        full_cotangent,
    )
    return operator_cotangent, values_cotangent


def _grid_spacing(
    nodes: Float[Array, "*grid dim"], grid_shape: tuple[int, ...]
) -> Float[Array, " dim"]:
    """The spacing hₐ of a regular, axis-aligned grid of nodes.

    Args:
        nodes: The nodes, with a trailing axis of D = len(grid_shape)
            coordinates.
        grid_shape: The grid's shape (n₁, …, n_D).

    Returns:
        The spacing along each axis.

    Raises:
        ValidationError: If an axis has fewer than two nodes, or (for
            concrete nodes) the nodes are not origin + index × h.
    """
    if min(grid_shape) < 2:
        raise ValidationError(
            f"'grid' must have at least two nodes along each axis, got {grid_shape}"
        )
    rank = len(grid_shape)
    origin = nodes[(0,) * rank]
    steps = []
    for axis in range(rank):
        index = tuple(1 if other == axis else 0 for other in range(rank))
        steps.append(nodes[index][axis] - origin[axis])
    spacing = jnp.stack(steps)
    if isinstance(nodes, Tracer):
        return spacing
    indices = jnp.stack(
        jnp.meshgrid(*(jnp.arange(n) for n in grid_shape), indexing="ij"), -1
    )
    expected = origin + indices * spacing
    if not bool(
        jnp.allclose(
            nodes, expected, rtol=1e-10, atol=1e-12 * float(jnp.max(jnp.abs(spacing)))
        )
    ):
        raise ValidationError(
            "'grid' must have regular, axis-aligned nodes origin + index × h"
        )
    return spacing


def convolution(
    kernel: KernelLike, grid: RuleLike, *, boundary: str = "constant"
) -> IntegralOperator | lx.FunctionLinearOperator:
    """𝒦 on a regular grid by FFT, for a translation-invariant kernel.

        (𝒦f)(xᵢ) ≈ ∑ⱼ k(xᵢ − sⱼ, 0) wⱼ fⱼ,    xᵢ, sⱼ on the grid

    With targets on the grid's own nodes, a kernel that depends only on
    x − s makes 𝒦 a discrete convolution of k with w ⊙ f, which an FFT
    applies in O(N log N). A kernel declares this with the attribute
    ``is_translation_invariant = True``; any other kernel falls back to a
    dense `IntegralOperator` on the grid's nodes.

    Algorithm:
        1. Read the grid shape (n₁, …, n_D) from the rule's weights and the
           spacing hₐ from its nodes.
        2. Evaluate k(Δ, 0) at the offsets Δ = o h: o ∈ {−(nₐ − 1), …, nₐ − 1}
           per axis for ``"constant"`` (zero outside the grid), or the
           minimum image of o ∈ {0, …, nₐ − 1} on the period nₐ hₐ for
           ``"wrap"``.
        3. Multiply the FFTs of the taps and of w ⊙ f, zero-padded to a
           linear convolution for ``"constant"`` and circular for ``"wrap"``,
           and keep the grid's own nodes.

    Args:
        kernel: k, any `KernelLike`.
        grid: A rule on a regular, axis-aligned grid: weights in the grid's
            shape (n₁, …, n_D) and nodes of shape (n₁, …, n_D, D), or of
            shape (n,) on a 1-D grid.
        boundary: ``"constant"`` (the sum stops at the grid's edge) or
            ``"wrap"`` (the grid is one period of a periodic domain).

    Returns:
        A lineax operator on arrays of the grid's shape, or, for a kernel
        that is not translation invariant, an `IntegralOperator` from the
        flattened grid to itself.

    Raises:
        ValidationError: If ``boundary`` is unknown, the grid is not regular,
            or a kernel without translation invariance is asked to wrap.

    Examples:
        The FFT path matches the dense operator on the grid:

        >>> import jax.numpy as jnp
        >>> from functax.quad import trapezoid
        >>> class Gaussian:
        ...     is_translation_invariant = True
        ...
        ...     def pairwise(self, x, x_prime):
        ...         return jnp.exp(-0.5 * jnp.sum((x - x_prime) ** 2) / 0.1**2)
        >>> grid = trapezoid(jnp.linspace(0.0, 1.0, 9))
        >>> fft = convolution(Gaussian(), grid)
        >>> dense = IntegralOperator(Gaussian(), grid, grid.nodes[:, None])
        >>> values = jnp.cos(grid.nodes)
        >>> bool(jnp.allclose(fft.mv(values), dense(values), atol=1e-12))
        True

        A kernel without the attribute gets the dense operator:

        >>> class Plain:
        ...     def pairwise(self, x, x_prime):
        ...         return jnp.sum(x * x_prime)
        >>> type(convolution(Plain(), grid)).__name__
        'IntegralOperator'
    """
    if boundary not in _BOUNDARIES:
        raise ValidationError(
            f"'boundary' must be one of {_BOUNDARIES}, got {boundary!r}"
        )
    weights = jnp.asarray(grid.weights)
    flat_nodes, _ = _rule_arrays(grid)
    grid_shape = tuple(weights.shape)
    rank = len(grid_shape)
    if not getattr(kernel, "is_translation_invariant", False):
        if boundary != "constant":
            raise ValidationError(
                f"boundary={boundary!r} needs a translation-invariant kernel; "
                "a general kernel only has the 'constant' boundary"
            )
        return IntegralOperator(kernel, grid, flat_nodes)
    if flat_nodes.shape[1] != rank:
        raise ValidationError(
            f"'grid' nodes must have one coordinate per grid axis ({rank}), got "
            f"{flat_nodes.shape[1]}"
        )
    grid_nodes = jnp.reshape(flat_nodes, (*grid_shape, rank))
    spacing = _grid_spacing(grid_nodes, grid_shape)

    # --- the taps k(Δ, 0) at every offset the sum needs ---
    if boundary == "constant":
        offset_axes = [jnp.arange(-(n - 1), n) for n in grid_shape]
        fft_shape = tuple(3 * n - 2 for n in grid_shape)
    else:
        offset_axes = [jnp.arange(n) - n * (jnp.arange(n) > n // 2) for n in grid_shape]
        fft_shape = grid_shape
    offsets = jnp.stack(jnp.meshgrid(*offset_axes, indexing="ij"), -1)
    names = " ".join(f"g{axis}" for axis in range(rank))
    flat_offsets = einx.id(f"{names} d -> ({names}) d", offsets)
    # Δ = o ⊙ h
    displacements = einx.multiply("point d, d -> point d", flat_offsets, spacing)
    origin = jnp.zeros((1, rank), dtype=displacements.dtype)
    flat_taps = einx.id("point 1 -> point", _gram(kernel, displacements, origin))
    taps = jnp.reshape(flat_taps, offsets.shape[:-1])
    axes = tuple(range(rank))
    taps_spectrum = jnp.fft.rfftn(taps, s=fft_shape, axes=axes)

    def apply(values: Float[Array, "*grid"]) -> Float[Array, "*grid"]:
        # gⱼ = wⱼ fⱼ
        weighted = values * weights
        spectrum = jnp.fft.rfftn(weighted, s=fft_shape, axes=axes) * taps_spectrum
        full = jnp.fft.irfftn(spectrum, s=fft_shape, axes=axes)
        if boundary == "wrap":
            return full
        # output i reads the full linear convolution at i + (n − 1)
        window = tuple(slice(n - 1, 2 * n - 1) for n in grid_shape)
        return full[window]

    structure = jax.ShapeDtypeStruct(grid_shape, weights.dtype)
    return lx.FunctionLinearOperator(apply, structure)
