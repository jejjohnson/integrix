"""Fredholm equations of the second kind, u − λ𝒦u = f, by the quadrature method.

`solve_second_kind` collocates the equation at a rule's nodes and solves the
N × N system with lineax, matrix-free; `SecondKindSolution.at` extends the
nodal solution to any point through the equation itself (the Nyström
interpolant).
"""

from __future__ import annotations

from collections.abc import Callable

import einx
import equinox as eqx
import jax
import jax.numpy as jnp
import lineax as lx
from jax.core import Tracer
from jaxtyping import Array, Float

from integrix._src.expect._bayes_quad import KernelLike
from integrix._src.operator._integral import IntegralOperator, _rule_arrays
from integrix._typing import RuleLike
from integrix.exceptions import ConvergenceError, ValidationError


__all__ = [
    "SecondKindSolution",
    "solve_second_kind",
]


class SecondKindSolution(eqx.Module):
    """The solution of u − λ𝒦u = f at a rule's nodes, and its Nyström interpolant.

        u(x) = f(x) + λ ∑ⱼ k(x, sⱼ) wⱼ uⱼ

    Attributes:
        operator: 𝒦 with its targets on the rule's nodes.
        coupling: λ.
        values: The solution uⱼ at the nodes.
        rhs: f, mapping one point (D,) to a scalar.

    Examples:
        >>> import jax.numpy as jnp
        >>> from functax.quad import gauss_legendre
        >>> class Product:
        ...     def pairwise(self, x, s):
        ...         return jnp.sum(x * s)
        >>> rule = gauss_legendre(8, (0.0, 1.0))
        >>> solution = solve_second_kind(Product(), rule, lambda x: x[0], 1.0)
        >>> points = jnp.array([[0.2], [0.9]])
        >>> bool(jnp.allclose(solution.at(points), 1.5 * points[:, 0]))
        True
    """

    operator: IntegralOperator
    coupling: Float[Array, ""] = eqx.field(converter=jnp.asarray)
    values: Float[Array, " node"]
    rhs: Callable[[Float[Array, " dim"]], Float[Array, ""]]

    def at(self, points: Float[Array, "point dim"]) -> Float[Array, " point"]:
        """The Nyström interpolant u(x) = f(x) + λ ∑ⱼ k(x, sⱼ) wⱼ uⱼ.

        It equals the nodal solution at the nodes and converges at the rule's
        order everywhere else.

        Args:
            points: The points x, one row each, in the nodes' dimension.

        Returns:
            u at the points.

        Raises:
            ValidationError: If the points are not a matrix in the nodes'
                dimension.
        """
        interpolate = IntegralOperator(
            self.operator.kernel,
            self.operator.rule,
            points,
            chunk=self.operator.chunk,
        )
        forcing = jax.vmap(self.rhs)(interpolate.targets)
        return forcing + self.coupling * interpolate(self.values)


def _default_solver(
    dtype: jnp.dtype, *, positive_definite: bool
) -> lx.AbstractLinearSolver:
    """CG on a promise of definiteness, GMRES otherwise, at 1000 ε of the dtype."""
    tolerance = 1000 * float(jnp.finfo(dtype).eps)
    if positive_definite:
        return lx.CG(rtol=tolerance, atol=tolerance)
    return lx.GMRES(rtol=tolerance, atol=tolerance)


def solve_second_kind(
    kernel: KernelLike,
    rule: RuleLike,
    rhs: Callable[[Float[Array, " dim"]], Float[Array, ""]],
    coupling: float | Float[Array, ""],
    *,
    solver: lx.AbstractLinearSolver | None = None,
    symmetric: bool = False,
    positive_definite: bool = False,
) -> SecondKindSolution:
    """Solve u − λ𝒦u = f by the quadrature method; `.at(x)` is the Nyström interpolant.

        uᵢ − λ ∑ⱼ k(sᵢ, sⱼ) wⱼ uⱼ = f(sᵢ),    i = 1, …, N

    By the Fredholm alternative a unique solution exists for every f unless
    1/λ is an eigenvalue of 𝒦, and with a Gauss rule and a smooth kernel the
    quadrature method converges at the rule's (spectral) order.

    A symmetric kernel makes the symmetrised system symmetric but not
    definite: once λ passes 1/ρ(W^(1/2) K W^(1/2)) it is indefinite yet
    invertible, and CG can break down on it. CG is therefore chosen only on
    the caller's promise of definiteness, which holds for a positive
    semi-definite kernel when λ ≤ 0 or λ < 1/ρ(W^(1/2) K W^(1/2)).

    Algorithm:
        1. Build 𝒦 with targets on the nodes (`IntegralOperator`).
        2. Form I − λKW, or I − λW^(1/2) K W^(1/2) when ``symmetric`` (the
           weights must then be positive), as a matrix-free lineax operator.
        3. Solve with CG when ``positive_definite`` (which requires
           ``symmetric``), otherwise GMRES, both to 1000 ε of the dtype;
           gradients in f, λ and the kernel's arrays are implicit, through
           `lineax.linear_solve`.

    Args:
        kernel: k, any `KernelLike`.
        rule: The nodes sⱼ and weights wⱼ (functax's ``Rule``).
        rhs: f, mapping one point (D,) to a scalar.
        coupling: λ.
        solver: A lineax solver to use in place of the default.
        symmetric: The kernel is symmetric, k(x, s) = k(s, x), so the
            symmetrised system is solved.
        positive_definite: The symmetrised system I − λW^(1/2) K W^(1/2) is
            positive definite, so CG applies.

    Returns:
        The solution at the nodes, with its interpolant.

    Raises:
        ValidationError: If ``positive_definite`` is set without
            ``symmetric`` (also a `ValueError`).
        ConvergenceError: If the solve fails (a breakdown, stagnation or the
            step limit), when the arrays are concrete; under `jax.jit` the
            same failure raises through `equinox.error_if`.

    Examples:
        The rank-one kernel x s with λ = 1 and f = x has u = 1.5 x:

        >>> import jax.numpy as jnp
        >>> from functax.quad import gauss_legendre
        >>> class Product:
        ...     def pairwise(self, x, s):
        ...         return jnp.sum(x * s)
        >>> rule = gauss_legendre(8, (0.0, 1.0))
        >>> solution = solve_second_kind(Product(), rule, lambda x: x[0], 1.0)
        >>> nodes = jnp.asarray(rule.nodes)
        >>> bool(jnp.allclose(solution.values, 1.5 * nodes, atol=1e-15))
        True

        A symmetric positive kernel with a small λ takes CG:

        >>> class Gaussian:
        ...     def pairwise(self, x, s):
        ...         return jnp.exp(-jnp.sum((x - s) ** 2))
        >>> cosine = lambda x: jnp.cos(jnp.pi * x[0])
        >>> definite = solve_second_kind(
        ...     Gaussian(),
        ...     rule,
        ...     cosine,
        ...     0.5,
        ...     symmetric=True,
        ...     positive_definite=True,
        ... )
        >>> general = solve_second_kind(Gaussian(), rule, cosine, 0.5)
        >>> bool(jnp.allclose(definite.values, general.values, atol=1e-12))
        True
    """
    if positive_definite and not symmetric:
        raise ValidationError(
            "'positive_definite' needs 'symmetric': CG applies only to the "
            "symmetrised system I - λ W^(1/2) K W^(1/2)"
        )
    nodes, weights = _rule_arrays(rule)
    coupling = jnp.asarray(coupling)
    operator = IntegralOperator(kernel, rule, nodes)
    kernel_operator = operator.operator()
    structure = kernel_operator.in_structure()
    forcing = jax.vmap(rhs)(nodes)
    root_weights = jnp.sqrt(weights)

    if symmetric:
        if not isinstance(weights, Tracer) and bool(jnp.any(weights <= 0)):
            raise ValidationError("'symmetric' needs a rule with positive weights")

        # z ↦ z − λ W^(1/2) K W^(1/2) z, with K W^(1/2) z = (K W)(W^(−1/2) z)
        def matvec(scaled: Float[Array, " node"]) -> Float[Array, " node"]:
            unscaled = einx.divide("node, node -> node", scaled, root_weights)
            applied = kernel_operator.mv(unscaled)
            return scaled - coupling * einx.multiply(
                "node, node -> node", root_weights, applied
            )

        tags = [lx.symmetric_tag]
        if positive_definite:
            tags.append(lx.positive_semidefinite_tag)
        system = lx.FunctionLinearOperator(matvec, structure, tags=tags)
        vector = einx.multiply("node, node -> node", root_weights, forcing)
    else:
        # u ↦ u − λ K W u
        def matvec(values: Float[Array, " node"]) -> Float[Array, " node"]:
            return values - coupling * kernel_operator.mv(values)

        system = lx.FunctionLinearOperator(matvec, structure)
        vector = forcing

    if solver is None:
        solver = _default_solver(vector.dtype, positive_definite=positive_definite)
    solution = lx.linear_solve(system, vector, solver, throw=False)
    failed = solution.result != lx.RESULTS.successful
    if isinstance(failed, Tracer):
        unknowns = eqx.error_if(
            solution.value,
            failed,
            f"the second-kind solve with {type(solver).__name__} did not converge",
        )
    elif bool(failed):
        raise ConvergenceError(
            f"the second-kind solve with {type(solver).__name__} did not converge "
            f"({solution.result})"
        )
    else:
        unknowns = solution.value
    if symmetric:
        # u = W^(−1/2) z
        unknowns = einx.divide("node, node -> node", unknowns, root_weights)
    return SecondKindSolution(operator, coupling, unknowns, rhs)
