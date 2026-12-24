"""Tests for `integrix.special.exprel` (#111), with SciPy as the reference."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.special
from _harness import assert_grad_matches_fd, assert_matches_scipy, assert_traces
from hypothesis import given, settings, strategies as st

from integrix.special import exprel


# 801 points in [−31.6, 31.6] that crowd towards 0
MAGNITUDES = np.logspace(-12, 1.5, 400)
POINTS = np.concatenate([-MAGNITUDES, [0.0], MAGNITUDES])


def test_matches_scipy_in_float64() -> None:
    expected = scipy.special.exprel(POINTS)
    assert_matches_scipy(exprel(jnp.asarray(POINTS)), expected, rtol=1e-15)


def test_matches_scipy_in_float32_and_keeps_the_dtype() -> None:
    points = POINTS.astype(np.float32)
    values = exprel(jnp.asarray(points))
    assert values.dtype == jnp.float32
    expected = scipy.special.exprel(points.astype(np.float64))
    np.testing.assert_allclose(values, expected, rtol=2e-6)


def test_limits() -> None:
    values = exprel(jnp.array([-jnp.inf, 0.0, jnp.inf, jnp.nan]))
    np.testing.assert_array_equal(values, [0.0, 1.0, np.inf, np.nan])


@given(st.floats(min_value=-30.0, max_value=30.0))
@settings(deadline=None)
def test_reflection(x: float) -> None:
    # exprel(x) = eˣ exprel(−x)
    np.testing.assert_allclose(
        float(exprel(x)), np.exp(x) * float(exprel(-x)), rtol=1e-14
    )


@pytest.mark.parametrize("x", [-jnp.inf, 0.0, jnp.inf])
def test_the_gradient_is_finite_at_zero_and_at_infinity(x: float) -> None:
    gradient = float(jax.grad(exprel)(x))
    assert np.isfinite(gradient)
    if x == 0.0:
        assert gradient == 0.5


@pytest.mark.parametrize("x", [-3.0, 0.5, 4.0])
def test_the_gradient_matches_central_differences(x: float) -> None:
    assert_grad_matches_fd(exprel, jnp.asarray(x))


def test_transforms_agree() -> None:
    assert_traces(exprel, jnp.array([-20.0, -1e-4, 0.0, 1e-4, 3.0]))
