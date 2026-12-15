"""Tests for `integrix.operator.solve_second_kind` (#137).

The oracles are the design page's §5 numbers: the rank-one kernel x s with
λ = 1 and f = x (exact u = 1.5 x), and the spectral convergence of the
Gauss–Legendre quadrature method on k = exp(−(x − s)²), λ = ½, f = cos πx,
against the trapezoid rule; plus a symmetric indefinite system that only
GMRES may solve, and implicit gradients against finite differences.
"""

import jax
import jax.numpy as jnp
import lineax as lx
import numpy as np
import pytest
from _harness import assert_grad_matches_fd
from functax.quad import Rule, gauss_legendre, trapezoid

from integrix.exceptions import ConvergenceError, ValidationError
from integrix.operator import SecondKindSolution, solve_second_kind


class Product:
    """k(x, s) = x s, rank one."""

    def pairwise(self, x, s):
        return jnp.sum(x * s)


class Gaussian:
    """k(x, s) = exp(−(x − s)²)."""

    def pairwise(self, x, s):
        return jnp.exp(-jnp.sum((x - s) ** 2))


class Constant:
    """k(x, s) = 1."""

    def pairwise(self, x, s):
        return jnp.ones_like(jnp.sum(x * s))


def _cosine(x):
    return jnp.cos(jnp.pi * x[0])


def test_rank_one_kernel_is_solved_to_rounding() -> None:
    rule = gauss_legendre(8, (0.0, 1.0))
    solution = solve_second_kind(Product(), rule, lambda x: x[0], 1.0)
    assert isinstance(solution, SecondKindSolution)
    nodes = jnp.asarray(rule.nodes)
    np.testing.assert_allclose(solution.values, 1.5 * nodes, rtol=0, atol=1e-15)


# errors below this are rounding, not the method's
_ROUNDING = 1e-14

# the design page's §5 errors of the interpolant against N = 64, max over 101 points
MEASURED = {
    "gauss_legendre": {4: 4e-5, 8: 5e-12, 16: 2e-16},
    "trapezoid": {4: 4e-3, 8: 8e-4, 16: 2e-4},
}


def _rule(name: str, count: int) -> Rule:
    if name == "gauss_legendre":
        return gauss_legendre(count, (0.0, 1.0))
    return trapezoid(jnp.linspace(0.0, 1.0, count))


@pytest.mark.parametrize("name", ["gauss_legendre", "trapezoid"])
def test_interpolant_converges_as_the_prototype_measured(name: str) -> None:
    points = jnp.linspace(0.0, 1.0, 101)[:, None]
    reference = solve_second_kind(Gaussian(), _rule("gauss_legendre", 64), _cosine, 0.5)
    expected = reference.at(points)
    for count, measured in MEASURED[name].items():
        solution = solve_second_kind(Gaussian(), _rule(name, count), _cosine, 0.5)
        error = float(jnp.max(jnp.abs(solution.at(points) - expected)))
        # within a factor of 1.5 of the measured error (the issue's gate); at
        # rounding level (N = 16 with Gauss–Legendre) only the upper bound holds
        assert error <= 1.5 * measured, (count, error)
        if measured > _ROUNDING:
            assert error >= measured / 1.5, (count, error)


def test_interpolant_equals_the_nodal_values_at_the_nodes() -> None:
    rule = gauss_legendre(6, (0.0, 1.0))
    solution = solve_second_kind(Gaussian(), rule, _cosine, 0.5)
    nodes = jnp.asarray(rule.nodes)[:, None]
    np.testing.assert_allclose(solution.at(nodes), solution.values, rtol=1e-13)


def test_symmetric_indefinite_system_is_solved_by_gmres_never_cg(monkeypatch) -> None:
    # constant kernel, two weights of ½, λ = 2: I − λ W^½ K W^½ has eigenvalues 1 and −1
    def no_cg(*args, **kwargs):
        raise AssertionError("CG was chosen for an indefinite system")

    monkeypatch.setattr(lx, "CG", no_cg)
    rule = Rule(jnp.array([0.25, 0.75]), jnp.array([0.5, 0.5]))
    solution = solve_second_kind(
        Constant(), rule, lambda x: 0.5 + 2.0 * x[0], 2.0, symmetric=True
    )
    # u = f + c with c = λ ∑ wⱼ uⱼ, so c = −(f₁ + f₂) = −3
    np.testing.assert_allclose(solution.values, jnp.array([-2.0, -1.0]), atol=1e-13)


def test_positive_definite_needs_symmetric() -> None:
    rule = gauss_legendre(4)
    with pytest.raises(ValueError, match="'positive_definite' needs 'symmetric'"):
        solve_second_kind(Gaussian(), rule, _cosine, 0.5, positive_definite=True)
    with pytest.raises(ValidationError):
        solve_second_kind(Gaussian(), rule, _cosine, 0.5, positive_definite=True)


def test_cg_and_gmres_agree_on_a_definite_system() -> None:
    rule = gauss_legendre(12, (0.0, 1.0))
    definite = solve_second_kind(
        Gaussian(), rule, _cosine, -0.7, symmetric=True, positive_definite=True
    )
    general = solve_second_kind(Gaussian(), rule, _cosine, -0.7)
    np.testing.assert_allclose(definite.values, general.values, atol=1e-12)


def test_failed_solve_raises_convergence_error() -> None:
    # one GMRES step cannot solve a well-spread system
    rule = gauss_legendre(12, (0.0, 1.0))
    solver = lx.GMRES(rtol=1e-14, atol=1e-14, max_steps=1, restart=1)
    with pytest.raises(ConvergenceError, match="did not converge"):
        solve_second_kind(Gaussian(), rule, _cosine, 0.9, solver=solver)


@pytest.mark.slow
def test_gradients_in_f_and_lambda_match_finite_differences() -> None:
    rule = gauss_legendre(8, (0.0, 1.0))
    points = jnp.array([[0.1], [0.55], [0.93]])

    def interpolant(params):
        amplitude, coupling = params
        solution = solve_second_kind(
            Gaussian(), rule, lambda x: amplitude * _cosine(x) + x[0], coupling
        )
        return solution.at(points)

    assert_grad_matches_fd(interpolant, (jnp.asarray(1.3), jnp.asarray(0.4)))


def test_interpolant_has_forward_mode_derivatives() -> None:
    # jacfwd of the interpolant in its points equals central differences
    rule = gauss_legendre(8, (0.0, 1.0))
    solution = solve_second_kind(Gaussian(), rule, _cosine, 0.5)
    points = jnp.array([[0.2], [0.7]])
    jacobian = jax.jacfwd(solution.at)(points)
    step = 1e-6
    difference = (solution.at(points + step) - solution.at(points - step)) / (2 * step)
    np.testing.assert_allclose(jnp.diagonal(jacobian[:, :, 0]), difference, rtol=1e-7)


def test_solve_runs_under_jit() -> None:
    rule = gauss_legendre(8, (0.0, 1.0))

    @jax.jit
    def values(coupling):
        return solve_second_kind(Gaussian(), rule, _cosine, coupling).values

    eager = solve_second_kind(Gaussian(), rule, _cosine, 0.5).values
    np.testing.assert_allclose(values(0.5), eager, rtol=1e-13)
