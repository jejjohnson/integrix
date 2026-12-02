"""Tests for `taylor_coefficients` (#123): an IVP's first q derivatives at t₀.

Closed forms check the rows (ẋ = x, a polynomial field, a time-dependent
field); on Lorenz-63 the Taylor-mode path (`jax.experimental.jet`) must agree
with nested forward mode (`jax.jvp`), the fallback the module keeps in case
``jet`` goes away.
"""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import pytest
from _harness import assert_grad_matches_fd, assert_traces
from jaxtyping import TypeCheckError

from integrix._src.march import _taylor
from integrix.exceptions import ValidationError
from integrix.march import taylor_coefficients


def _lorenz63(t, x, args):
    sigma, rho, beta = 10.0, 28.0, 8.0 / 3.0
    return jnp.stack(
        [sigma * (x[1] - x[0]), x[0] * (rho - x[2]) - x[1], x[0] * x[1] - beta * x[2]]
    )


def _autonomous(field):
    # f(t, x) with no args, as the private paths take it
    return lambda t, x: field(t, x, None)


def test_exponential_growth_repeats_the_state():
    # ẋ = x: every derivative equals x₀
    x0 = jnp.array([1.0, -2.0, 0.5])
    derivs = taylor_coefficients(lambda t, x, args: x, x0, 0.0, order=5)
    assert derivs.shape == (6, 3)
    assert jnp.allclose(derivs, x0, rtol=0.0, atol=1e-14)


def test_polynomial_field_matches_the_closed_form():
    # ẋ = x², x(0) = 1: x(t) = 1/(1 − t), so x⁽ᵏ⁾(0) = k!
    derivs = taylor_coefficients(lambda t, x, args: x**2, jnp.ones(1), 0.0, order=6)
    expected = jnp.array([math.factorial(k) for k in range(7)], dtype=float)
    assert jnp.allclose(derivs[:, 0], expected, rtol=1e-14)


def test_time_dependent_field_and_start_time():
    # ẋ = cos t, x(t₀) = 0: x⁽ᵏ⁾(t₀) = cos⁽ᵏ⁻¹⁾(t₀) = cos(t₀ + (k − 1) π/2)
    t0 = 0.3
    derivs = taylor_coefficients(
        lambda t, x, args: jnp.cos(t) * jnp.ones_like(x), jnp.zeros(1), t0, order=5
    )
    expected = [0.0] + [math.cos(t0 + (k - 1) * math.pi / 2) for k in range(1, 6)]
    assert jnp.allclose(derivs[:, 0], jnp.array(expected), atol=1e-14)


def test_args_reach_the_vector_field():
    # ẋ = a x: x⁽ᵏ⁾ = aᵏ x₀
    derivs = taylor_coefficients(
        lambda t, x, a: a * x, jnp.array([2.0]), 0.0, order=3, args=3.0
    )
    assert jnp.allclose(derivs[:, 0], jnp.array([2.0, 6.0, 18.0, 54.0]))


@pytest.mark.parametrize("order", [0, 1, 2, 3, 4])
def test_jet_matches_nested_jvp_on_lorenz63(order):
    # skipped, not failed, if a JAX release drops jax.experimental.jet
    jet = pytest.importorskip("jax.experimental.jet")
    x0 = jnp.array([1.0, 1.0, 1.0])
    t0 = jnp.asarray(0.0)
    field = _autonomous(_lorenz63)
    by_jet = _taylor._taylor_jet(jet.jet, field, x0, t0, order)
    by_jvp = _taylor._taylor_jvp(field, x0, t0, order)
    assert by_jet.shape == (order + 1, 3)
    scale = jnp.maximum(jnp.abs(by_jvp), 1.0)
    assert jnp.max(jnp.abs(by_jet - by_jvp) / scale) < 1e-12


def test_falls_back_to_jvp_without_jet(monkeypatch):
    # the fallback the module keeps in case jax.experimental.jet goes away
    x0 = jnp.array([1.0, 1.0, 1.0])
    with_jet = taylor_coefficients(_lorenz63, x0, 0.0, order=3)
    monkeypatch.setattr(_taylor, "_jet", None)
    without_jet = taylor_coefficients(_lorenz63, x0, 0.0, order=3)
    assert jnp.allclose(with_jet, without_jet, rtol=1e-12)


def test_jet_path_is_used_when_available():
    pytest.importorskip("jax.experimental.jet")
    assert _taylor._jet is not None


def test_traces_and_gradients():
    x0s = jnp.array([[1.0, 1.0, 1.0], [0.5, -1.0, 2.0]])
    assert_traces(lambda x: taylor_coefficients(_lorenz63, x, 0.0, order=3), x0s)
    assert_grad_matches_fd(
        lambda x: taylor_coefficients(_lorenz63, x, 0.0, order=3),
        x0s[0],
        rtol=1e-6,
    )


def test_float32_stays_float32():
    x0 = jnp.ones(3, dtype=jnp.float32)
    derivs = taylor_coefficients(_lorenz63, x0, 0.0, order=3)
    assert derivs.dtype == jnp.float32


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"x0": jnp.ones((2, 2)), "order": 2}, "'x0' must be a vector"),
        ({"x0": jnp.ones(2), "order": -1}, "'order' must be non-negative"),
        ({"x0": jnp.ones(2), "order": 2.0}, "'order' must be a Python integer"),
    ],
)
def test_validation(kwargs, match):
    # Under the test suite's jaxtyping hook a wrong shape or type fails the
    # annotation first; without it (as users run) the ValidationError fires.
    with pytest.raises((ValidationError, TypeCheckError)):
        taylor_coefficients(lambda t, x, args: x, t0=0.0, **kwargs)


def test_jit_with_static_order():
    compiled = jax.jit(taylor_coefficients, static_argnums=0, static_argnames="order")
    derivs = compiled(_lorenz63, jnp.ones(3), 0.0, order=2)
    assert derivs.shape == (3, 3)
