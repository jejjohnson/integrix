"""Tests for `integrix.operator.IntegralOperator` and `convolution` (#135).

The oracles are `integrix.expect.kernel_mean` (𝒦 applied to 1 under the
uniform measure on [0, 1]), the dense matrix K W, the dot-product tests of
both adjoints, and the low-rank path against the dense one for a kernel with
exact features.
"""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from _harness import assert_grad_matches_fd, assert_traces
from functax.quad import Rule, gauss_legendre, trapezoid
from jaxtyping import TypeCheckError

from integrix.exceptions import ValidationError
from integrix.expect import Box, kernel_mean
from integrix.operator import IntegralOperator, convolution


class RBF(eqx.Module):
    """k(x, x′) = exp(−½ |x − x′|² / ℓ²)."""

    lengthscale: jax.Array = eqx.field(converter=jnp.asarray, default=0.2)
    is_translation_invariant = True

    def pairwise(self, x, x_prime):
        squared = jnp.sum((x - x_prime) ** 2)
        return jnp.exp(-0.5 * squared / self.lengthscale**2)


class Quadratic(eqx.Module):
    """k(x, x′) = (1 + x x′)², on the dense path (no features)."""

    def pairwise(self, x, x_prime):
        return (1.0 + jnp.sum(x * x_prime)) ** 2


class QuadraticWithFeatures(Quadratic):
    """The same kernel with its exact features φ(x) = (1, √2 x, x²)."""

    def features(self, x):
        column = x[:, 0]
        return jnp.stack([jnp.ones_like(column), jnp.sqrt(2.0) * column, column**2], -1)


class WeightsOnly(eqx.Module):
    """A `RuleLike` with weights and no nodes."""

    weights: jax.Array


def _unit_rule(n: int = 16) -> Rule:
    return gauss_legendre(n, (0.0, 1.0))


def _dense_matrix(kernel, rule: Rule, targets) -> np.ndarray:
    nodes = np.asarray(rule.nodes)
    weights = np.asarray(rule.weights)
    gram = np.array(
        [
            [float(kernel.pairwise(jnp.array(x), jnp.array([s]))) for s in nodes]
            for x in targets
        ]
    )
    return gram * weights[None, :]


def test_ones_give_the_kernel_mean() -> None:
    # the DoD gate: 𝒦 1 equals kernel_mean under U[0, 1] to 1e-12
    targets = jnp.linspace(0.0, 1.0, 50)[:, None]
    operator = IntegralOperator(RBF(), _unit_rule(32), targets, chunk=7)
    box = Box(jnp.array([0.0]), jnp.array([1.0]))
    expected = kernel_mean(RBF(), box, targets)
    np.testing.assert_allclose(operator(jnp.ones(32)), expected, rtol=0, atol=1e-12)


@pytest.mark.parametrize("chunk", [1, 3, 64])
def test_matches_the_dense_matrix(chunk: int) -> None:
    rng = np.random.default_rng(0)
    targets = rng.uniform(0.0, 1.0, (11, 1))
    rule = _unit_rule(8)
    values = rng.normal(size=(2, 8))
    operator = IntegralOperator(RBF(), rule, jnp.asarray(targets), chunk=chunk)
    expected = values @ _dense_matrix(RBF(), rule, targets).T
    np.testing.assert_allclose(operator(jnp.asarray(values)), expected, rtol=1e-13)


def test_adjoint_passes_the_dot_product_test() -> None:
    # ⟨𝒦f, r⟩ = ⟨f, 𝒦ᵀ r⟩ with plain dot products
    rng = np.random.default_rng(1)
    targets = jnp.asarray(rng.uniform(0.0, 1.0, (13, 1)))
    operator = IntegralOperator(RBF(), _unit_rule(9), targets, chunk=4)
    values = jnp.asarray(rng.normal(size=9))
    residual = jnp.asarray(rng.normal(size=13))
    left = jnp.dot(operator(values), residual)
    right = jnp.dot(values, operator.adjoint(residual))
    assert abs(float(left - right)) <= 1e-14 * float(jnp.abs(left))


def test_weighted_adjoint_passes_the_dot_product_test_on_a_target_rule() -> None:
    # ⟨𝒦f, r⟩_v = ⟨f, 𝒦* r⟩_w with the two rules' weights
    target_rule = trapezoid(jnp.linspace(0.0, 1.0, 21))
    rule = _unit_rule(9)
    operator = IntegralOperator(RBF(), rule, target_rule.nodes[:, None], chunk=5)
    rng = np.random.default_rng(2)
    values = jnp.asarray(rng.normal(size=9))
    residual = jnp.asarray(rng.normal(size=21))
    left = jnp.sum(target_rule.weights * residual * operator(values))
    adjoint = operator.weighted_adjoint(residual, target_rule.weights)
    right = jnp.sum(rule.weights * values * adjoint)
    assert abs(float(left - right)) <= 1e-14 * float(jnp.abs(left))


def test_low_rank_and_dense_paths_agree() -> None:
    rng = np.random.default_rng(3)
    targets = jnp.asarray(rng.uniform(-1.0, 1.0, (17, 1)))
    rule = gauss_legendre(6)
    values = jnp.asarray(rng.normal(size=(3, 6)))
    residual = jnp.asarray(rng.normal(size=(3, 17)))
    dense = IntegralOperator(Quadratic(), rule, targets, chunk=5)
    low_rank = IntegralOperator(QuadraticWithFeatures(), rule, targets)
    np.testing.assert_allclose(low_rank(values), dense(values), rtol=0, atol=1e-12)
    np.testing.assert_allclose(
        low_rank.adjoint(residual), dense.adjoint(residual), rtol=0, atol=1e-12
    )


def test_gradient_in_the_values_is_the_adjoint() -> None:
    targets = jnp.linspace(0.0, 1.0, 10)[:, None]
    operator = IntegralOperator(RBF(), _unit_rule(8), targets, chunk=3)
    residual = jnp.cos(jnp.arange(10.0))
    gradient = jax.grad(lambda f: jnp.dot(operator(f), residual))(jnp.ones(8))
    np.testing.assert_allclose(gradient, operator.adjoint(residual), rtol=1e-14)


def test_gradients_match_finite_differences() -> None:
    # reverse mode through the recomputed blocks: values, length scale and targets
    targets = jnp.linspace(0.1, 0.9, 5)[:, None]
    rule = _unit_rule(6)

    def apply(params):
        lengthscale, points, values = params
        operator = IntegralOperator(RBF(lengthscale), rule, points, chunk=2)
        return operator(values)

    params = (jnp.asarray(0.3), targets, jnp.sin(jnp.arange(6.0)))
    assert_grad_matches_fd(apply, params)


def test_jit_and_vmap_agree_with_a_loop() -> None:
    targets = jnp.linspace(0.0, 1.0, 7)[:, None]
    operator = IntegralOperator(RBF(), _unit_rule(5), targets, chunk=3)
    values = jnp.asarray(np.random.default_rng(4).normal(size=(3, 5)))
    assert_traces(lambda f: operator(f), values)
    assert_traces(lambda r: operator.adjoint(r), jnp.ones((2, 7)))


def test_lineax_view_and_its_transpose() -> None:
    targets = jnp.linspace(0.0, 1.0, 6)[:, None]
    operator = IntegralOperator(RBF(), _unit_rule(4), targets)
    linear = operator.operator()
    values = jnp.arange(4.0)
    residual = jnp.arange(6.0)
    np.testing.assert_allclose(linear.mv(values), operator(values), rtol=1e-14)
    np.testing.assert_allclose(
        linear.transpose().mv(residual), operator.adjoint(residual), rtol=1e-13
    )


def test_peak_memory_stays_flat_as_targets_grow() -> None:
    # XLA's temporary buffers hold one block, chunk × N, whatever M is
    rule = gauss_legendre(128, (0.0, 1.0))
    sizes = []
    for num_targets in (512, 8192):
        targets = jnp.linspace(0.0, 1.0, num_targets)[:, None]

        def apply(points, values):
            return IntegralOperator(RBF(), rule, points, chunk=64)(values)

        compiled = jax.jit(apply).lower(targets, jnp.ones(128)).compile()
        sizes.append(compiled.memory_analysis().temp_size_in_bytes)
    block_bytes = 64 * 128 * 8
    assert sizes[1] <= sizes[0] + block_bytes
    assert sizes[1] < 8192 * 128 * 8 / 4


def test_forward_mode_and_hessians() -> None:
    # jacfwd gives the dense K W; a Hessian of a quadratic in f is 2 (K W)ᵀ (K W)
    rng = np.random.default_rng(5)
    targets = rng.uniform(0.0, 1.0, (7, 1))
    rule = _unit_rule(5)
    operator = IntegralOperator(RBF(), rule, jnp.asarray(targets), chunk=3)
    matrix = _dense_matrix(RBF(), rule, targets)
    np.testing.assert_allclose(jax.jacfwd(operator)(jnp.ones(5)), matrix, rtol=1e-13)
    hessian = jax.hessian(lambda f: jnp.sum(operator(f) ** 2))(jnp.ones(5))
    np.testing.assert_allclose(hessian, 2 * matrix.T @ matrix, rtol=1e-12)


def test_reverse_mode_memory_stays_flat_as_targets_grow() -> None:
    # the backward pass recomputes each block, so it holds one block too
    rule = gauss_legendre(128, (0.0, 1.0))
    sizes = []
    for num_targets in (512, 8192):
        targets = jnp.linspace(0.0, 1.0, num_targets)[:, None]
        residual = jnp.ones(num_targets)

        def gradient(points, values, residual=residual):
            operator = IntegralOperator(RBF(), rule, points, chunk=64)
            return jax.grad(lambda f: jnp.dot(operator(f), residual))(values)

        compiled = jax.jit(gradient).lower(targets, jnp.ones(128)).compile()
        sizes.append(compiled.memory_analysis().temp_size_in_bytes)
    # the growth is the O(M) residual and padding, far below one M × N matrix
    assert sizes[1] - sizes[0] < 8192 * 128 * 8 / 16


def test_values_dtype_wins_over_the_rule_and_the_kernel() -> None:
    # float32 values on a float64 rule, and a float32 rule with a float64
    # length scale: every apply and adjoint comes back in the values' dtype
    rule = _unit_rule(6)
    targets = jnp.linspace(0.0, 1.0, 5)[:, None]
    operator = IntegralOperator(RBF(), rule, targets, chunk=2)
    assert operator(jnp.ones(6, jnp.float32)).dtype == jnp.float32
    rule32 = Rule(
        jnp.asarray(rule.nodes, jnp.float32), jnp.asarray(rule.weights, jnp.float32)
    )
    mixed = IntegralOperator(
        RBF(jnp.float64(0.2)), rule32, targets.astype(jnp.float32), chunk=2
    )
    residual = jnp.ones(5, jnp.float32)
    assert mixed(jnp.ones(6, jnp.float32)).dtype == jnp.float32
    assert mixed.adjoint(residual).dtype == jnp.float32
    assert mixed.weighted_adjoint(residual, residual).dtype == jnp.float32
    np.testing.assert_allclose(
        mixed.adjoint(residual), operator.adjoint(jnp.ones(5)), rtol=1e-6
    )
    low_rank = IntegralOperator(QuadraticWithFeatures(), gauss_legendre(4), targets)
    assert low_rank(jnp.ones(4, jnp.float32)).dtype == jnp.float32
    # lineax fixes the operator's input to the grid's dtype; a float32 grid with
    # a float64 length scale stays float32
    grid = trapezoid(jnp.linspace(0.0, 1.0, 9, dtype=jnp.float32))
    fft = convolution(RBF(jnp.float64(0.2)), grid)
    assert fft.mv(jnp.ones(9, jnp.float32)).dtype == jnp.float32


def test_validation() -> None:
    rule = _unit_rule(4)
    with pytest.raises(ValidationError, match="'targets' must be a matrix"):
        IntegralOperator(RBF(), rule, jnp.ones(3))
    with pytest.raises(ValidationError, match="nodes' dimension"):
        IntegralOperator(RBF(), rule, jnp.ones((3, 2)))
    with pytest.raises(ValidationError, match="'chunk'"):
        IntegralOperator(RBF(), rule, jnp.ones((3, 1)), chunk=0)
    with pytest.raises(ValidationError, match="'rule' must have"):
        IntegralOperator(RBF(), WeightsOnly(jnp.ones(4)), jnp.ones((3, 1)))
    operator = IntegralOperator(RBF(), rule, jnp.ones((3, 1)))
    with pytest.raises(ValidationError, match="'values' must have 4"):
        operator(jnp.ones(5))
    # jaxtyping's hook sees the mismatch first in the tests; the check is for users
    with pytest.raises((ValidationError, TypeCheckError)):
        operator.weighted_adjoint(jnp.ones(3), jnp.ones(2))


def test_grid_rule_is_read_in_row_major_order() -> None:
    x, y = jnp.meshgrid(jnp.linspace(0, 1, 3), jnp.linspace(0, 2, 4), indexing="ij")
    nodes = jnp.stack([x, y], -1)
    rule = Rule(nodes, jnp.full((3, 4), 0.5))
    operator = IntegralOperator(RBF(1.0), rule, jnp.zeros((1, 2)))
    flat = nodes.reshape(-1, 2)
    expected = 0.5 * jnp.sum(jnp.exp(-0.5 * jnp.sum(flat**2, -1)))
    np.testing.assert_allclose(operator(jnp.ones(12)), expected[None], rtol=1e-14)


@pytest.mark.parametrize("dim", [1, 2])
def test_convolution_matches_the_dense_operator(dim: int) -> None:
    if dim == 1:
        grid = trapezoid(jnp.linspace(0.0, 1.0, 9))
        values = jnp.cos(grid.nodes)
        flat_nodes = grid.nodes[:, None]
    else:
        x, y = jnp.meshgrid(jnp.linspace(0, 1, 5), jnp.linspace(0, 2, 7), indexing="ij")
        nodes = jnp.stack([x, y], -1)
        grid = Rule(nodes, jnp.full((5, 7), 0.3))
        values = jnp.sin(x + y)
        flat_nodes = nodes.reshape(-1, 2)
    fft = convolution(RBF(), grid)
    dense = IntegralOperator(RBF(), grid, flat_nodes)
    np.testing.assert_allclose(
        fft.mv(values).reshape(-1), dense(values.reshape(-1)), rtol=0, atol=1e-13
    )
    residual = jnp.cos(3.0 * values)
    left = jnp.vdot(fft.mv(values), residual)
    right = jnp.vdot(values, fft.transpose().mv(residual))
    assert abs(float(left - right)) <= 1e-13 * float(jnp.abs(left))


def test_convolution_wraps_with_the_minimum_image() -> None:
    n, length = 8, 1.0
    nodes = jnp.arange(n) * (length / n)
    grid = Rule(nodes, jnp.full(n, length / n))
    values = jnp.sin(2 * jnp.pi * nodes) + 0.3
    kernel = RBF()
    difference = nodes[:, None] - nodes[None, :]
    image = difference - length * jnp.round(difference / length)
    matrix = jnp.exp(-0.5 * image**2 / 0.2**2) * (length / n)
    np.testing.assert_allclose(
        convolution(kernel, grid, boundary="wrap").mv(values),
        matrix @ values,
        atol=1e-13,
    )


def test_convolution_validation() -> None:
    grid = trapezoid(jnp.linspace(0.0, 1.0, 5))
    with pytest.raises(ValidationError, match="'boundary'"):
        convolution(RBF(), grid, boundary="mirror")
    with pytest.raises(ValidationError, match="translation-invariant"):
        convolution(Quadratic(), grid, boundary="wrap")
    uneven = trapezoid(jnp.array([0.0, 0.1, 0.3, 0.4]))
    with pytest.raises(ValidationError, match="regular"):
        convolution(RBF(), uneven)
    assert isinstance(convolution(Quadratic(), grid), IntegralOperator)
