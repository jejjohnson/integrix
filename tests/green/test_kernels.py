"""Tests for `integrix.green` (#136).

The oracles are SciPy's K₀, adaptive integrals of the kernels over a cell, a
manufactured 2-D Poisson solution (a Gaussian source, its potential by radial
quadrature), and the heat kernel's mass and semigroup property.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from _harness import assert_grad_matches_fd
from functax.quad import Rule, gauss_legendre
from scipy import integrate, special

from integrix._src.green._kernels import _bessel_k0
from integrix.exceptions import ValidationError
from integrix.green import HeatGreen, PoissonGreen, ScreenedPoissonGreen, green_operator
from integrix.operator import IntegralOperator


def test_bessel_k0_matches_scipy() -> None:
    x = np.logspace(-12, 2.5, 300)
    np.testing.assert_allclose(_bessel_k0(jnp.asarray(x)), special.k0(x), rtol=5e-15)
    # K₀′ = −K₁ on both branches
    for point in (0.5, 2.0):
        gradient = jax.grad(_bessel_k0)(point)
        np.testing.assert_allclose(gradient, -special.k1(point), rtol=1e-13)


@pytest.mark.parametrize(
    ("kernel", "distance", "expected"),
    [
        (PoissonGreen(2), 0.5, -np.log(0.5) / (2 * np.pi)),
        (PoissonGreen(3), 0.5, 1 / (4 * np.pi * 0.5)),
        (ScreenedPoissonGreen(2, 3.0), 0.5, special.k0(1.5) / (2 * np.pi)),
        (ScreenedPoissonGreen(3, 3.0), 0.5, np.exp(-1.5) / (4 * np.pi * 0.5)),
        (HeatGreen(2, 0.5, 2.0), 0.5, np.exp(-0.25 / 4) / (4 * np.pi)),
    ],
)
def test_kernels_match_the_table(kernel, distance: float, expected: float) -> None:
    dim = kernel.dim
    target = jnp.zeros(dim).at[0].set(distance)
    np.testing.assert_allclose(
        kernel.pairwise(target, jnp.zeros(dim)), expected, rtol=1e-14
    )


def test_singular_kernels_are_infinite_on_the_diagonal() -> None:
    for kernel in (PoissonGreen(2), ScreenedPoissonGreen(3, 1.0)):
        point = jnp.ones(kernel.dim)
        assert jnp.isinf(kernel.pairwise(point, point))


def test_cell_average_of_log_r_over_a_square() -> None:
    # the DoD's closed form: ⟨ln r⟩ = ln h − ½ ln 2 − 3/2 + π/4 over a square of side h
    side = 0.3
    closed_form = np.log(side) - 0.5 * np.log(2) - 1.5 + np.pi / 4
    average = PoissonGreen(2).cell_average(jnp.array([side, side]))
    np.testing.assert_allclose(-2 * np.pi * average, closed_form, rtol=1e-14)
    # and the rectangle against an adaptive integral over one quadrant
    a, b = 0.3, 0.7
    quadrant, _ = integrate.dblquad(
        lambda y, x: np.log(np.hypot(x, y)), 0, a / 2, 0, b / 2, epsabs=1e-14
    )
    average = PoissonGreen(2).cell_average(jnp.array([a, b]))
    np.testing.assert_allclose(-2 * np.pi * average, quadrant / (a * b / 4), rtol=1e-12)


@pytest.mark.slow
def test_cell_average_of_inverse_r_over_a_box() -> None:
    a, b, c = 0.3, 0.7, 0.5
    octant, _ = integrate.tplquad(
        lambda z, y, x: 1 / np.sqrt(x * x + y * y + z * z),
        0,
        a / 2,
        0,
        b / 2,
        0,
        c / 2,
        epsabs=1e-13,
    )
    average = PoissonGreen(3).cell_average(jnp.array([a, b, c]))
    np.testing.assert_allclose(
        4 * np.pi * average, octant / (a * b * c / 8), rtol=1e-11
    )


def test_cell_average_of_the_unit_cube() -> None:
    # ∫ 1/r over the unit cube centred on 0 is 3 ln((√3 + 1)/(√3 − 1)) − π/2
    exact = 3 * np.log((np.sqrt(3) + 1) / (np.sqrt(3) - 1)) - np.pi / 2
    np.testing.assert_allclose(
        4 * np.pi * PoissonGreen(3).cell_average(jnp.ones(3)), exact, rtol=1e-14
    )


@pytest.mark.parametrize("dim", [2, 3])
def test_screened_cell_average_approaches_the_true_average(dim: int) -> None:
    # the remainder is taken at r = 0, so the error falls with the cell size
    kernel = ScreenedPoissonGreen(dim, 2.0)
    errors = []
    for side in (0.2, 0.1):
        rule = gauss_legendre(40, (-side / 2, side / 2))
        axes = [rule.nodes] * dim
        grid = jnp.stack(jnp.meshgrid(*axes, indexing="ij"), -1).reshape(-1, dim)
        weights = jnp.prod(
            jnp.stack(jnp.meshgrid(*([rule.weights] * dim), indexing="ij"), -1), -1
        ).reshape(-1)
        values = jax.vmap(lambda point: kernel.pairwise(point, jnp.zeros(dim)))(grid)
        reference = jnp.sum(weights * values) / side**dim
        errors.append(abs(float(kernel.cell_average(jnp.full(dim, side)) - reference)))
    assert errors[1] < errors[0] / 2


def _gaussian_source(radius, width):
    return np.exp(-(radius**2) / (2 * width**2)) / (2 * np.pi * width**2)


def _gaussian_potential(radius: float, width: float) -> float:
    # u(r) = −(1/2π) [ln r ∫_{ρ<r} f + ∫_{ρ>r} f ln ρ], the 2-D Newton potential
    inner = 1 - np.exp(-(radius**2) / (2 * width**2))
    outer, _ = integrate.quad(
        lambda rho: _gaussian_source(rho, width) * np.log(rho) * 2 * np.pi * rho,
        radius,
        20 * width,
        epsabs=1e-15,
        limit=200,
    )
    return -(np.log(radius) * inner + outer) / (2 * np.pi)


def _poisson_error(cells: int, *, offset: float = 0.0) -> float:
    width, half_length = 0.15, 1.0
    side = 2 * half_length / cells
    centres = -half_length + side * (np.arange(cells) + 0.5)
    x, y = np.meshgrid(centres, centres, indexing="ij")
    rule = Rule(jnp.stack([x, y], -1), jnp.full((cells, cells), side**2))
    picks = [
        (cells // 2, cells // 2),
        (5 * cells // 8, cells // 2),
        (3 * cells // 4, 3 * cells // 4),
    ]
    targets = np.array([[x[pick] + offset * side, y[pick]] for pick in picks])
    operator = green_operator(
        PoissonGreen(2), rule, jnp.asarray(targets), cell_size=jnp.array([side, side])
    )
    potential = operator(jnp.asarray(_gaussian_source(np.hypot(x, y), width).ravel()))
    reference = np.array(
        [_gaussian_potential(np.hypot(*point), width) for point in targets]
    )
    return float(np.max(np.abs(np.asarray(potential) - reference)))


def test_manufactured_poisson_solution_is_second_order() -> None:
    # −∇²u = f for a Gaussian f, targets on the nodes: error ∝ h² (GS-O3's limit)
    coarse, fine = _poisson_error(32), _poisson_error(64)
    assert fine < 2e-3
    assert np.log2(coarse / fine) > 1.8


def test_off_node_targets_inside_a_cell_lose_the_order() -> None:
    # a target a tenth of a cell off its node sees the singularity unaveraged
    assert _poisson_error(32, offset=0.1) > 3 * _poisson_error(32)


def test_heat_kernel_has_unit_mass_and_is_a_semigroup() -> None:
    first = HeatGreen(1, 0.5, 0.2)
    second = HeatGreen(1, 0.5, 0.3)
    total = HeatGreen(1, 0.5, 0.5)
    rule = gauss_legendre(200, (-8.0, 8.0))
    nodes = rule.nodes[:, None]
    mass = IntegralOperator(first, rule, jnp.array([[0.3]]))(jnp.ones(200))
    np.testing.assert_allclose(mass, 1.0, rtol=1e-13)
    # ∫ G_t(x, z) G_s(z, y) dz = G_(t+s)(x, y)
    source = jnp.array([0.4])
    values = jax.vmap(lambda node: second.pairwise(node, source))(nodes)
    targets = jnp.array([[-0.5], [0.0], [1.2]])
    composed = IntegralOperator(first, rule, targets)(values)
    expected = jax.vmap(lambda target: total.pairwise(target, source))(targets)
    np.testing.assert_allclose(composed, expected, rtol=1e-12)


def test_heat_cell_average_matches_an_integral() -> None:
    kernel = HeatGreen(2, 0.3, 0.1)
    cell = jnp.array([0.2, 0.5])
    integral, _ = integrate.dblquad(
        lambda y, x: float(kernel.pairwise(jnp.array([x, y]), jnp.zeros(2))),
        -0.1,
        0.1,
        -0.25,
        0.25,
        epsabs=1e-13,
    )
    np.testing.assert_allclose(kernel.cell_average(cell), integral / 0.1, rtol=1e-10)


def test_gradient_in_the_inverse_length() -> None:
    target = jnp.array([0.3, 0.4])

    def value(inverse_length):
        return ScreenedPoissonGreen(2, inverse_length).pairwise(target, jnp.zeros(2))

    assert_grad_matches_fd(value, jnp.asarray(1.7))


def test_validation() -> None:
    with pytest.raises(ValidationError, match="'dim'"):
        PoissonGreen(4)
    with pytest.raises(ValidationError, match="'dim'"):
        HeatGreen(0, 1.0, 1.0)
    with pytest.raises(ValidationError, match="'cell_size'"):
        PoissonGreen(2).cell_average(jnp.ones(3))
    rule = gauss_legendre(4)

    class Plain:
        def pairwise(self, x, x_prime):
            return jnp.sum(x * x_prime)

    with pytest.raises(ValidationError, match="cell_average"):
        green_operator(Plain(), rule, cell_size=jnp.ones(1))
