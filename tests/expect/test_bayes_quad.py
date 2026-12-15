"""Bayesian quadrature, kernel means and initial errors (#122).

References are SciPy's adaptive quadrature, split at each kernel's kink, and
closed forms; the calibration test bounds its statistics by their own
sampling distributions.
"""

import math

import equinox as eqx
import gaussx_infer
import jax
import jax.numpy as jnp
import jax.random as jr
import lineax as lx
import numpy as np
import pytest
from functax.quad import gauss_legendre, sphere_gauss_legendre
from jax.scipy.special import erf
from jaxtyping import TypeCheckError
from scipy import integrate, stats

from integrix.exceptions import ValidationError
from integrix.expect import (
    Box,
    Empirical,
    Expectation,
    Sphere,
    WeightedBox,
    bayes_quad,
    initial_error,
    kernel_mean,
    rule_error,
)


class RBF(eqx.Module):
    """k(x, x′) = σ² exp(−½ |x − x′|² / ℓ²)."""

    lengthscale: jax.Array = eqx.field(converter=jnp.asarray, default=0.7)
    variance: jax.Array = eqx.field(converter=jnp.asarray, default=1.3)

    def pairwise(self, x, x_prime):
        squared = jnp.sum((x - x_prime) ** 2)
        return self.variance * jnp.exp(-0.5 * squared / self.lengthscale**2)


class Matern52(eqx.Module):
    """k(r) = σ² (1 + a + a²/3) exp(−a), a = √5 r / ℓ."""

    lengthscale: jax.Array = eqx.field(converter=jnp.asarray, default=0.7)
    variance: jax.Array = eqx.field(converter=jnp.asarray, default=1.3)

    def pairwise(self, x, x_prime):
        # a safe norm: the gradient at r = 0 is zero, not NaN
        squared = jnp.sum((x - x_prime) ** 2)
        safe = jnp.where(squared > 0, squared, 1.0)
        r = jnp.where(squared > 0, jnp.sqrt(safe), 0.0)
        a = math.sqrt(5.0) * r / self.lengthscale
        return self.variance * (1.0 + a + a**2 / 3.0) * jnp.exp(-a)


class Brownian(eqx.Module):
    """k(x, x′) = min(x, x′) on [0, 1]."""

    def pairwise(self, x, x_prime):
        return jnp.minimum(x, x_prime)[0]


def _profile(kernel, r):
    """k as a function of the distance r, in NumPy for SciPy."""
    ell, var = float(kernel.lengthscale), float(kernel.variance)
    if isinstance(kernel, RBF):
        return var * np.exp(-0.5 * r**2 / ell**2)
    a = np.sqrt(5.0) * np.abs(r) / ell
    return var * (1.0 + a + a**2 / 3.0) * np.exp(-a)


def _quad(fn, lower, upper, kink):
    """Adaptive quadrature split at the kernel's kink."""
    kink = min(max(kink, lower), upper)
    pieces = [(lower, kink), (kink, upper)]
    return sum(
        integrate.quad(fn, a, b, epsabs=1e-15, epsrel=1e-14, limit=200)[0]
        for a, b in pieces
    )


_LOWER, _UPPER = -0.4, 1.3
_MEAN, _STD = 0.2, 0.6
_NODES_1D = jnp.array([[-0.3], [0.1], [0.55], [1.2]])
_BOX_1D = Box(jnp.array([_LOWER]), jnp.array([_UPPER]))
_GAUSSIAN_1D = gaussx_infer.GaussianState(
    jnp.array([_MEAN]),
    lx.MatrixLinearOperator(jnp.array([[_STD**2]]), lx.positive_semidefinite_tag),
)
_KERNELS = [pytest.param(RBF(), id="rbf"), pytest.param(Matern52(), id="matern52")]


# --- kernel means and initial errors against adaptive quadrature ---


@pytest.mark.parametrize("kernel", _KERNELS)
def test_box_kernel_mean_matches_quadrature(kernel):
    got = kernel_mean(kernel, _BOX_1D, _NODES_1D)
    width = _UPPER - _LOWER
    for value, node in zip(got, _NODES_1D[:, 0], strict=True):
        node = float(node)
        ref = _quad(
            lambda x, node=node: _profile(kernel, x - node), _LOWER, _UPPER, node
        )
        assert abs(float(value) - ref / width) < 1e-10


@pytest.mark.parametrize("kernel", _KERNELS)
def test_gaussian_kernel_mean_matches_quadrature(kernel):
    got = kernel_mean(kernel, _GAUSSIAN_1D, _NODES_1D)
    for value, node in zip(got, _NODES_1D[:, 0], strict=True):
        node = float(node)

        def fn(x, node=node):
            return _profile(kernel, x - node) * stats.norm.pdf(x, _MEAN, _STD)

        ref = _quad(fn, _MEAN - 12 * _STD, _MEAN + 12 * _STD, node)
        assert abs(float(value) - ref) < 1e-10


@pytest.mark.parametrize("kernel", _KERNELS)
def test_box_initial_error_matches_quadrature(kernel):
    # x − x′ for x, x′ uniform on [l, u] has the triangular density
    # (w − |r|) / w² on [−w, w], w = u − l
    width = _UPPER - _LOWER

    def fn(r):
        return _profile(kernel, r) * (width - abs(r)) / width**2

    ref = _quad(fn, -width, width, 0.0)
    assert abs(float(initial_error(kernel, _BOX_1D)) - ref) < 1e-10


@pytest.mark.parametrize("kernel", _KERNELS)
def test_gaussian_initial_error_matches_quadrature(kernel):
    # x − x′ ~ 𝒩(0, 2σ²)
    spread = math.sqrt(2.0) * _STD

    def fn(r):
        return _profile(kernel, r) * stats.norm.pdf(r, 0.0, spread)

    ref = _quad(fn, -12 * spread, 12 * spread, 0.0)
    assert abs(float(initial_error(kernel, _GAUSSIAN_1D)) - ref) < 1e-10


@pytest.mark.slow
def test_rbf_two_dimensional_closed_forms():
    """2-D, ARD-free RBF: a full-covariance Gaussian and a box, in closed form."""
    kernel = RBF()
    ell2, var = float(kernel.lengthscale) ** 2, float(kernel.variance)
    nodes = jnp.array([[0.1, -0.2], [0.6, 0.4], [-0.5, 0.3]])
    # Gaussian: z = σ² det(I + Σ/ℓ²)^{−1/2} exp(−½ dᵀ (ℓ² I + Σ)⁻¹ d)
    mean = jnp.array([0.2, -0.1])
    cov = jnp.array([[0.3, 0.1], [0.1, 0.2]])
    state = gaussx_infer.GaussianState(
        mean, lx.MatrixLinearOperator(cov, lx.positive_semidefinite_tag)
    )
    shifted = ell2 * jnp.eye(2) + cov
    diffs = nodes - mean
    quad_form = jnp.einsum("nd,de,ne->n", diffs, jnp.linalg.inv(shifted), diffs)
    scale = var / jnp.sqrt(jnp.linalg.det(jnp.eye(2) + cov / ell2))
    assert jnp.allclose(
        kernel_mean(kernel, state, nodes), scale * jnp.exp(-0.5 * quad_form), atol=1e-10
    )
    # ∬ k dΠ dΠ = σ² det(I + 2 Σ/ℓ²)^{−1/2}
    exact = var / jnp.sqrt(jnp.linalg.det(jnp.eye(2) + 2 * cov / ell2))
    assert abs(initial_error(kernel, state) - exact) < 1e-10
    # box: a product over dimensions of √(π/2) ℓ (erf(b) − erf(a)) / w
    lower, upper = jnp.array([-0.5, 0.0]), jnp.array([1.0, 0.8])
    ell = math.sqrt(ell2)
    a = (lower - nodes) / (math.sqrt(2) * ell)
    b = (upper - nodes) / (math.sqrt(2) * ell)
    factors = math.sqrt(math.pi / 2) * ell * (erf(b) - erf(a)) / (upper - lower)
    box = Box(lower, upper)
    assert jnp.allclose(
        kernel_mean(kernel, box, nodes), var * jnp.prod(factors, axis=1), atol=1e-10
    )


# --- invariants ---


@pytest.mark.slow
def test_brownian_posterior_mean_is_trapezoid():
    """Under min(x, x′) the posterior mean is the trapezoid rule (Briol et al. 2019)."""
    key_nodes, key_values = jr.split(jr.key(0))
    interior = jnp.sort(jr.uniform(key_nodes, (6,), minval=0.05, maxval=0.95))
    nodes = jnp.concatenate([interior, jnp.array([1.0])])[:, None]
    values = jr.normal(key_values, (7,))
    box = Box(jnp.array([0.0]), jnp.array([1.0]))
    result = bayes_quad(Brownian(), box, nodes, values, jitter=0.0)
    # the trapezoid rule through (0, 0) and the nodes
    ref = np.trapezoid(np.r_[0.0, values], np.r_[0.0, nodes[:, 0]])
    assert abs(float(result.value) - ref) < 1e-13


@pytest.mark.slow
@pytest.mark.parametrize("kernel", _KERNELS)
@pytest.mark.parametrize(
    "measure", [pytest.param(_BOX_1D, id="box"), pytest.param(_GAUSSIAN_1D, id="gauss")]
)
def test_rule_error_at_bayes_weights_is_posterior_std(kernel, measure):
    gram = jax.vmap(lambda x: jax.vmap(lambda y: kernel.pairwise(x, y))(_NODES_1D))(
        _NODES_1D
    )
    means = kernel_mean(kernel, measure, _NODES_1D)
    weights = jnp.linalg.solve(gram, means)
    values = jnp.ones(4)
    result = bayes_quad(kernel, measure, _NODES_1D, values, jitter=0.0)
    error = rule_error(kernel, measure, _NODES_1D, weights)
    assert jnp.allclose(error, result.standard_error, rtol=1e-6, atol=1e-12)
    assert jnp.allclose(result.value, weights @ values, rtol=1e-10)


def test_empirical_is_exact():
    samples = jr.normal(jr.key(1), (5, 2))
    weights = jnp.arange(1.0, 6.0)
    cloud = Empirical(samples, weights)
    nodes = jr.normal(jr.key(2), (3, 2))
    kernel = RBF()
    gram = jax.vmap(lambda x: jax.vmap(lambda y: kernel.pairwise(x, y))(nodes))(samples)
    probabilities = weights / weights.sum()
    assert jnp.allclose(kernel_mean(kernel, cloud, nodes), probabilities @ gram)
    assert jnp.allclose(Empirical(samples).weights, jnp.ones(5))


def test_sphere_rbf_matches_closed_form():
    # ∫ exp(−|x − xₙ|²/(2ℓ²)) dA / (4πR²) = ℓ²/(2R²) (1 − exp(−2R²/ℓ²))
    kernel = RBF(lengthscale=0.8, variance=1.0)
    radius = 1.5
    node = jnp.array([[0.0, 0.0, radius]])
    got = kernel_mean(kernel, Sphere(radius), node)
    ratio = 0.8**2 / radius**2
    exact = 0.5 * ratio * (1.0 - math.exp(-2.0 / ratio))
    assert abs(float(got[0]) - exact) < 1e-10
    coarse = kernel_mean(kernel, Sphere(radius), node, rule=sphere_gauss_legendre(40))
    assert abs(float(coarse[0]) - exact) < 1e-10


def test_weighted_box_matches_quadrature():
    def density(x):
        return 1.0 + jnp.sin(3.0 * x[0]) ** 2

    kernel = Matern52()
    band = WeightedBox(density, jnp.array([_LOWER]), jnp.array([_UPPER]))
    got = kernel_mean(kernel, band, _NODES_1D)
    norm = integrate.quad(lambda x: 1.0 + np.sin(3 * x) ** 2, _LOWER, _UPPER)[0]
    for value, node in zip(got, _NODES_1D[:, 0], strict=True):
        node = float(node)

        def fn(x, node=node):
            return _profile(kernel, x - node) * (1.0 + np.sin(3 * x) ** 2) / norm

        assert abs(float(value) - _quad(fn, _LOWER, _UPPER, node)) < 1e-10
    # a constant density is the uniform box
    flat = WeightedBox(lambda x: jnp.asarray(2.0), _BOX_1D.lower, _BOX_1D.upper)
    assert jnp.allclose(
        kernel_mean(kernel, flat, _NODES_1D), kernel_mean(kernel, _BOX_1D, _NODES_1D)
    )


# --- the kernel-mean protocol ---


class _ClosedFormBox(RBF):
    def box_kernel_mean(self, lower, upper, nodes):
        return jnp.full(nodes.shape[:1], 7.0)

    def box_initial_error(self, lower, upper):
        return jnp.asarray(5.0)


class _Declines(RBF):
    def gaussian_kernel_mean(self, mean, cov, nodes):
        raise NotImplementedError

    def gaussian_initial_error(self, mean, cov):
        raise NotImplementedError


class _Psi(RBF):
    def psi0(self, state):
        return jnp.asarray(0.0)

    def psi1(self, state, nodes):
        return jnp.full(nodes.shape[:1], 3.0)

    def psi2(self, state, nodes):
        return jnp.zeros((nodes.shape[0], nodes.shape[0]))


def test_closed_forms_are_called():
    assert jnp.all(kernel_mean(_ClosedFormBox(), _BOX_1D, _NODES_1D) == 7.0)
    assert initial_error(_ClosedFormBox(), _BOX_1D) == 5.0
    assert jnp.all(kernel_mean(_Psi(), _GAUSSIAN_1D, _NODES_1D) == 3.0)


def test_not_implemented_falls_back():
    ours = kernel_mean(_Declines(), _GAUSSIAN_1D, _NODES_1D)
    assert jnp.array_equal(ours, kernel_mean(RBF(), _GAUSSIAN_1D, _NODES_1D))
    ours = initial_error(_Declines(), _GAUSSIAN_1D)
    assert ours == initial_error(RBF(), _GAUSSIAN_1D)


@pytest.mark.slow
def test_gaussx_integrator_rule():
    rule = gaussx_infer.GaussHermiteIntegrator(order=40)
    numeric = kernel_mean(RBF(), _GAUSSIAN_1D, _NODES_1D)
    assert jnp.allclose(
        kernel_mean(RBF(), _GAUSSIAN_1D, _NODES_1D, rule=rule), numeric, atol=1e-10
    )
    assert jnp.allclose(
        initial_error(RBF(), _GAUSSIAN_1D, rule=rule),
        initial_error(RBF(), _GAUSSIAN_1D),
        atol=1e-10,
    )


def test_finer_base_rule_agrees():
    coarse = kernel_mean(Matern52(), _BOX_1D, _NODES_1D, rule=gauss_legendre(24))
    assert jnp.allclose(coarse, kernel_mean(Matern52(), _BOX_1D, _NODES_1D), atol=1e-12)


# --- calibration ---


@pytest.mark.slow
@pytest.mark.parametrize("kernel", _KERNELS)
def test_calibrated_on_prior_draws(kernel):
    """Over 1,000 draws of (g, I) from the prior, the normalised error is 𝒩(0, 1)."""
    draws = 1000
    nodes = jnp.linspace(_LOWER, _UPPER, 6)[:, None]
    gram = jax.vmap(lambda x: jax.vmap(lambda y: kernel.pairwise(x, y))(nodes))(nodes)
    means = kernel_mean(kernel, _BOX_1D, nodes)
    prior = initial_error(kernel, _BOX_1D)
    joint = jnp.block([[gram, means[:, None]], [means[None, :], prior[None, None]]])
    factor = jnp.linalg.cholesky(joint + 1e-12 * jnp.eye(7))
    samples = jr.normal(jr.key(3), (draws, 7)) @ factor.T
    values, integrals = samples[:, :6], samples[:, 6]

    results = jax.vmap(lambda v: bayes_quad(kernel, _BOX_1D, nodes, v))(values)
    errors = (integrals - results.value) / results.standard_error
    # the mean of S standard normals has standard deviation 1/√S, and their
    # sample variance about √(2/(S − 1)); four of each is the bound
    assert abs(float(errors.mean())) < 4 / math.sqrt(draws)
    assert abs(float(errors.var(ddof=1)) - 1.0) < 4 * math.sqrt(2 / (draws - 1))
    # coverage of the 95 % interval: binomial standard deviation √(p (1 − p)/S)
    coverage = float(jnp.mean(jnp.abs(errors) < 1.959964))
    assert abs(coverage - 0.95) < 4 * math.sqrt(0.95 * 0.05 / draws)


# --- transforms ---


@pytest.mark.slow
def test_jit_matches_eager():
    values = jnp.array([0.3, -0.2, 0.5, 1.0])

    def run(kernel):
        return bayes_quad(kernel, _GAUSSIAN_1D, _NODES_1D, values)

    eager = run(Matern52())
    jitted = eqx.filter_jit(run)(Matern52())
    assert isinstance(jitted, Expectation)
    assert jnp.allclose(eager.value, jitted.value, rtol=1e-12)
    assert jnp.allclose(eager.standard_error, jitted.standard_error, rtol=1e-10)


@pytest.mark.slow
def test_traced_rule_matches_eager():
    rule = gauss_legendre(16)
    values = jnp.array([0.3, -0.2, 0.5, 1.0])

    def run(nodes, weights):
        traced = eqx.tree_at(lambda r: (r.nodes, r.weights), rule, (nodes, weights))
        return bayes_quad(Matern52(), _BOX_1D, _NODES_1D, values, rule=traced)

    eager = run(rule.nodes, rule.weights)
    jitted = jax.jit(run)(rule.nodes, rule.weights)
    assert jnp.allclose(eager.value, jitted.value, rtol=1e-12)
    assert jnp.allclose(eager.standard_error, jitted.standard_error, rtol=1e-10)


def test_zero_error_has_zero_gradient():
    cloud = Empirical(jnp.array([[0.4]]))

    def error(variance):
        kernel = RBF(variance=variance)
        return rule_error(kernel, cloud, jnp.array([[0.4]]), jnp.array([1.0]))

    assert float(error(1.3)) == 0.0
    assert float(jax.grad(error)(1.3)) == 0.0


@pytest.mark.slow
@pytest.mark.parametrize("measure", [_BOX_1D, _GAUSSIAN_1D], ids=["box", "gauss"])
def test_grad_matches_finite_differences(measure):
    values = jnp.array([0.3, -0.2, 0.5, 1.0])

    def loss(params):
        kernel = Matern52(lengthscale=params[0], variance=params[1])
        result = bayes_quad(kernel, measure, _NODES_1D, values)
        return result.value + result.standard_error

    params = jnp.array([0.7, 1.3])
    grad = jax.grad(loss)(params)
    step = 1e-6
    for index in range(2):
        shift = step * jnp.eye(2)[index]
        fd = (loss(params + shift) - loss(params - shift)) / (2 * step)
        assert jnp.allclose(grad[index], fd, rtol=1e-5, atol=1e-8)


# --- validation ---


def test_validation():
    # jaxtyping's hook (tests/conftest.py) may reject a shape before the
    # function's own check, as in the other areas' tests
    with pytest.raises(ValidationError, match="'nodes'"):
        kernel_mean(RBF(), _BOX_1D, jnp.zeros((3, 2)))
    with pytest.raises((ValidationError, TypeCheckError), match="'values'"):
        bayes_quad(RBF(), _BOX_1D, _NODES_1D, jnp.zeros(3))
    with pytest.raises((ValidationError, TypeCheckError), match="'weights'"):
        rule_error(RBF(), _BOX_1D, _NODES_1D, jnp.zeros(3))
    with pytest.raises(ValidationError, match="on \\[-1, 1\\]"):
        kernel_mean(RBF(), _BOX_1D, _NODES_1D, rule=gauss_legendre(8, (0.0, 1.0)))
    with pytest.raises(ValidationError, match="sphere rule"):
        kernel_mean(RBF(), Sphere(1.0), jnp.zeros((1, 3)), rule=gauss_legendre(8))
    with pytest.raises(ValidationError, match="GaussianState"):
        kernel_mean(
            RBF(), _BOX_1D, _NODES_1D, rule=gaussx_infer.GaussHermiteIntegrator()
        )
    with pytest.raises((ValidationError, TypeCheckError), match="lower"):
        Box(jnp.zeros(2), jnp.ones(3))
    with pytest.raises((ValidationError, TypeCheckError), match="'weights'"):
        Empirical(jnp.zeros((3, 2)), jnp.ones(2))
    with pytest.raises((ValidationError, TypeCheckError), match="'samples'"):
        Empirical(jnp.zeros(3))
    with pytest.raises((ValidationError, TypeCheckError), match="'radius'"):
        Sphere(jnp.ones(2))


@pytest.mark.parametrize(
    "weights",
    [jnp.zeros(2), jnp.array([1.0, -0.5]), jnp.array([1.0, jnp.nan])],
    ids=["zero-sum", "negative", "nan"],
)
def test_empirical_rejects_invalid_weights(weights):
    with pytest.raises(Exception, match="'weights' must be finite"):
        Empirical(jnp.zeros((2, 1)), weights)
