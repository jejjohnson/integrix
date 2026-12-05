"""Kernel expectations Ψ₀, Ψ₁ and Ψ₂ under a Gaussian measure.

These are integrals of a kernel against an uncertain input x ~ 𝒩(μ_x, Σ_x),
the Gaussian-measure case of integrix's kernel means. They moved here from
gaussx (integrix#121); gaussx keeps the Gaussian (`gaussx_infer.GaussianState`) and
the sigma-point rules (`gaussx_infer.AbstractIntegrator`) that integrate them, and
integrix imports both.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Protocol, cast, runtime_checkable

import einx
import jax
import jax.numpy as jnp
from gaussx_infer import AbstractIntegrator, GaussianState, mean_expectation
from jaxtyping import Array, Float

from integrix.exceptions import ValidationError


__all__ = [
    "AnalyticalPsiStatistics",
    "compute_psi_statistics",
    "kernel_expectations",
]


def _points_and_weights_or_none(
    integrator: AbstractIntegrator,
    state: GaussianState,
) -> tuple[Float[Array, "P D"], Float[Array, " P"], Float[Array, " P"]] | None:
    """The rule's points and weights, or ``None`` if it is not point-based.

    Args:
        integrator: The gaussx integration rule.
        state: The input Gaussian 𝒩(μ_x, Σ_x).

    Returns:
        Tuple ``(points, w_m, w_c)`` from ``integrator.points_and_weights``,
        or ``None`` if that raises `NotImplementedError`.
    """
    try:
        return integrator.points_and_weights(state)
    except NotImplementedError:
        return None


def kernel_expectations(
    kernel_fn: Callable[[Float[Array, " D"], Float[Array, " D"]], Float[Array, ""]],
    state: GaussianState,
    X_train: Float[Array, "N_train D"],
    integrator: AbstractIntegrator,
) -> tuple[Float[Array, ""], Float[Array, " N_train"], Float[Array, "N_train N_train"]]:
    """Kernel expectations Ψ₀, Ψ₁ and Ψ₂ for an uncertain input.

        Ψ₀ = 𝔼[k(x, x)]
        Ψ₁ᵢ = 𝔼[k(x, xᵢ)]
        Ψ₂ᵢⱼ = 𝔼[k(x, xᵢ) k(x, xⱼ)],    x ~ 𝒩(μ_x, Σ_x)

    These are the core quantities for GP inference with uncertain inputs. For
    a point-based rule with points χₚ and mean weights wₚ they are computed
    directly from the kernel evaluations K_pi = k(χₚ, xᵢ):

        Ψ₀ = ∑ₚ wₚ k(χₚ, χₚ)
        Ψ₁ᵢ = ∑ₚ wₚ K_pi
        Ψ₂ᵢⱼ = ∑ₚ wₚ K_pi K_pj

    so no N² × N² output covariance or per-point outer product is ever built.
    Integrators without points (e.g. Taylor) go through `gaussx_infer.mean_expectation`
    on the flattened outer product.

    Algorithm:
        1. Ask the rule for its points χₚ and mean weights wₚ.
        2. With points, evaluate k on them once and take the weighted sums.
        3. Without points, take `gaussx_infer.mean_expectation` of k(x, x), of the
           kernel row and of its flattened outer product.

    Args:
        kernel_fn: Kernel k(x, x′), scalar-valued.
        state: Uncertain input 𝒩(μ_x, Σ_x).
        X_train: Training inputs X, whose rows are the xᵢ.
        integrator: A gaussx integration rule.

    Returns:
        Tuple ``(Ψ₀, Ψ₁, Ψ₂)`` of Ψ statistics.

    Examples:
        A constant kernel has Ψ₀ = 1 and all-ones Ψ₁ and Ψ₂:

        >>> import jax.numpy as jnp
        >>> import lineax as lx
        >>> import gaussx_infer
        >>> covariance = lx.DiagonalLinearOperator(jnp.ones(2))
        >>> state = gaussx_infer.GaussianState(jnp.zeros(2), covariance)
        >>> X_train = jnp.zeros((3, 2))
        >>> kernel_fn = lambda x, x_prime: jnp.ones(())
        >>> rule = gaussx_infer.CubatureIntegrator()
        >>> psi_0, psi_1, psi_2 = kernel_expectations(
        ...     kernel_fn, state, X_train, rule
        ... )
        >>> bool(jnp.allclose(psi_0, 1.0)), psi_1.shape, psi_2.shape
        (True, (3,), (3, 3))

        A rule without points returns the same shapes:

        >>> taylor = gaussx_infer.TaylorIntegrator()
        >>> _, psi_1, psi_2 = kernel_expectations(kernel_fn, state, X_train, taylor)
        >>> psi_1.shape, psi_2.shape
        ((3,), (3, 3))
    """

    def kernel_row(x: Float[Array, " D"]) -> Float[Array, " N_train"]:
        def kernel_at_input(x_train: Float[Array, " D"]) -> Float[Array, ""]:
            return kernel_fn(x, x_train)

        # k(x, xᵢ)
        return jax.vmap(kernel_at_input)(X_train)

    def kernel_self(x: Float[Array, " D"]) -> Float[Array, ""]:
        return kernel_fn(x, x)

    # The patterns that an empty X_train reaches keep their axis names: einx
    # prints the pattern in its AxisSizeError.
    rule = _points_and_weights_or_none(integrator, state)
    if rule is not None:
        points, mean_weights, _ = rule
        # k(χₚ, χₚ)
        self_kernels = jax.vmap(kernel_self)(points)
        # K_pi = k(χₚ, xᵢ)
        kernel_rows = jax.vmap(kernel_row)(points)
        # Ψ₀ = ∑ₚ wₚ k(χₚ, χₚ)
        self_kernel_mean = einx.dot("p, p ->", mean_weights, self_kernels)
        # Ψ₁ᵢ = ∑ₚ wₚ K_pi
        cross_kernel_mean = einx.dot("p, p i -> i", mean_weights, kernel_rows)
        # wₚ K_pi
        weighted_rows = einx.multiply("p, p i -> p i", mean_weights, kernel_rows)
        # Ψ₂ᵢⱼ = ∑ₚ wₚ K_pi K_pj
        kernel_outer_mean = einx.dot(
            "p row, p col -> row col", weighted_rows, kernel_rows
        )
        return self_kernel_mean, cross_kernel_mean, kernel_outer_mean

    def vector_kernel_self(x: Float[Array, " D"]) -> Float[Array, " 1"]:
        return jnp.atleast_1d(kernel_fn(x, x))

    # Ψ₀ = 𝔼[k(x, x)]
    self_kernel_expectation = mean_expectation(vector_kernel_self, state, integrator)
    self_kernel_mean = self_kernel_expectation[0]

    # Ψ₁ᵢ = 𝔼[k(x, xᵢ)]
    cross_kernel_mean = mean_expectation(kernel_row, state, integrator)

    train_size = X_train.shape[0]

    def flat_kernel_outer(x: Float[Array, " D"]) -> Float[Array, " NN"]:
        # k(x, xᵢ)
        row = kernel_row(x)
        # k(x, xᵢ) k(x, xⱼ)
        outer = jnp.outer(row, row)
        return einx.id("row col -> (row col)", outer)

    # Ψ₂ᵢⱼ = 𝔼[k(x, xᵢ) k(x, xⱼ)], flattened
    flat_outer_mean = mean_expectation(flat_kernel_outer, state, integrator)
    kernel_outer_mean = einx.id(
        "(row col) -> row col", flat_outer_mean, row=train_size, col=train_size
    )

    return self_kernel_mean, cross_kernel_mean, kernel_outer_mean


@runtime_checkable
class AnalyticalPsiStatistics(Protocol):
    """Protocol for kernels with closed-form Ψ statistics.

        Ψ₀ = 𝔼[k(x, x)]
        Ψ₁ᵢ = 𝔼[k(x, xᵢ)]
        Ψ₂ᵢⱼ = 𝔼[k(x, xᵢ) k(x, xⱼ)],    x ~ 𝒩(μ_x, Σ_x)

    Ψ statistics are required for uncertain-input GP models (e.g., BGPLVM). A
    kernel implementing this protocol provides analytical formulae instead of
    requiring numerical integration.

    Examples:
        The check is structural, so a class needs all three methods:

        >>> import jax.numpy as jnp
        >>> class ConstantKernel:
        ...     def psi0(self, state):
        ...         return jnp.ones(())
        ...
        ...     def psi1(self, state, X_train):
        ...         return jnp.ones(X_train.shape[0])
        ...
        ...     def psi2(self, state, X_train):
        ...         return jnp.ones((X_train.shape[0], X_train.shape[0]))
        >>> isinstance(ConstantKernel(), AnalyticalPsiStatistics)
        True
        >>> isinstance(lambda x, x_prime: 1.0, AnalyticalPsiStatistics)
        False
    """

    def psi0(self, state: GaussianState) -> Float[Array, ""]:
        """Compute Ψ₀ = 𝔼[k(x, x)].

        Args:
            state: Input Gaussian 𝒩(μ_x, Σ_x).

        Returns:
            The scalar statistic Ψ₀.
        """
        ...

    def psi1(
        self,
        state: GaussianState,
        X_train: Float[Array, "M D"],
    ) -> Float[Array, " M"]:
        """Compute Ψ₁ᵢ = 𝔼[k(x, xᵢ)].

        Args:
            state: Input Gaussian 𝒩(μ_x, Σ_x).
            X_train: Training or inducing inputs, whose rows are the xᵢ.

        Returns:
            The vector statistic Ψ₁.
        """
        ...

    def psi2(
        self,
        state: GaussianState,
        X_train: Float[Array, "M D"],
    ) -> Float[Array, "M M"]:
        """Compute Ψ₂ᵢⱼ = 𝔼[k(x, xᵢ) k(x, xⱼ)].

        Args:
            state: Input Gaussian 𝒩(μ_x, Σ_x).
            X_train: Training or inducing inputs, whose rows are the xᵢ.

        Returns:
            The matrix statistic Ψ₂.
        """
        ...


def compute_psi_statistics(
    kernel: object,
    state: GaussianState,
    X_train: Float[Array, "M D"],
    *,
    integrator: AbstractIntegrator | None = None,
) -> tuple[Float[Array, ""], Float[Array, " M"], Float[Array, "M M"]]:
    """Compute Ψ statistics, dispatching to analytical or numerical.

        Ψ₀ = 𝔼[k(x, x)]
        Ψ₁ᵢ = 𝔼[k(x, xᵢ)]
        Ψ₂ᵢⱼ = 𝔼[k(x, xᵢ) k(x, xⱼ)],    x ~ 𝒩(μ_x, Σ_x)

    If ``kernel`` implements `AnalyticalPsiStatistics`, uses the closed-form
    methods and ignores ``integrator``. Otherwise, falls back to numerical
    integration via the provided integrator, with ``kernel`` called as k(x, x′).

    Args:
        kernel: Kernel object, optionally implementing
            `AnalyticalPsiStatistics`.
        state: Input Gaussian 𝒩(μ_x, Σ_x).
        X_train: Training or inducing inputs, whose rows are the xᵢ.
        integrator: Numerical integrator for fallback. Required if ``kernel``
            does not implement analytical Ψ statistics.

    Returns:
        Tuple ``(Ψ₀, Ψ₁, Ψ₂)`` of Ψ statistics.

    Raises:
        ValidationError: If ``kernel`` has no analytical Ψ statistics and no
            integrator is provided (also a `ValueError`).

    Examples:
        A plain callable falls back to the integrator:

        >>> import jax.numpy as jnp
        >>> import lineax as lx
        >>> import gaussx_infer
        >>> covariance = lx.DiagonalLinearOperator(jnp.ones(2))
        >>> state = gaussx_infer.GaussianState(jnp.zeros(2), covariance)
        >>> X_train = jnp.zeros((3, 2))
        >>> kernel = lambda x, x_prime: jnp.ones(())
        >>> rule = gaussx_infer.CubatureIntegrator()
        >>> _, psi_1, psi_2 = compute_psi_statistics(
        ...     kernel, state, X_train, integrator=rule
        ... )
        >>> psi_1.shape, psi_2.shape
        ((3,), (3, 3))

        And fails without one:

        >>> compute_psi_statistics(kernel, state, X_train)
        ... # doctest: +NORMALIZE_WHITESPACE
        Traceback (most recent call last):
        ...
        integrix.exceptions.ValidationError: Kernel does not implement
        AnalyticalPsiStatistics and no integrator was provided. Either implement
        the protocol on the kernel or pass an integrator for numerical
        computation.
    """
    if isinstance(kernel, AnalyticalPsiStatistics):
        # Ψ₀ = 𝔼[k(x, x)]
        psi0 = kernel.psi0(state)
        # Ψ₁ᵢ = 𝔼[k(x, xᵢ)]
        psi1 = kernel.psi1(state, X_train)
        # Ψ₂ᵢⱼ = 𝔼[k(x, xᵢ) k(x, xⱼ)]
        psi2 = kernel.psi2(state, X_train)
        return psi0, psi1, psi2

    if integrator is None:
        msg = (
            "Kernel does not implement AnalyticalPsiStatistics and no "
            "integrator was provided. Either implement the protocol on "
            "the kernel or pass an integrator for numerical computation."
        )
        raise ValidationError(msg)

    # --- numerical fallback: one implementation, `kernel_expectations` ---
    kernel_fn = cast(Callable, kernel)
    return kernel_expectations(kernel_fn, state, X_train, integrator)
