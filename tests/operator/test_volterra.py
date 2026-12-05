"""Tests for `integrix.operator.VolterraOperator` and `causal_quadrature` (#138).

The oracles are SciPy's adaptive integral of the exponential kernel against
a linear input (where the scan is exact), the dense causal quadrature on a
fine grid, and the closed-form exponential Hawkes intensity for point masses.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from _harness import assert_grad_matches_fd, assert_traces
from jaxtyping import TypeCheckError
from scipy import integrate

from integrix._src.operator._volterra import _check_series
from integrix.exceptions import ValidationError
from integrix.operator import VolterraOperator, causal_quadrature


class Exponential:
    """k(t, s) = α e^(−β(t − s)), the scan's kernel as a `KernelLike`."""

    def __init__(self, scale: float, decay: float) -> None:
        self.scale = scale
        self.decay = decay

    def pairwise(self, t, s):
        return self.scale * jnp.exp(-self.decay * jnp.sum(t - s))


def _irregular_times(count: int = 30) -> np.ndarray:
    rng = np.random.default_rng(0)
    return np.sort(np.concatenate([[0.0], rng.uniform(0.0, 5.0, count)]))


@pytest.mark.parametrize("decay", [0.0, 1e-3, 0.7, 40.0])
def test_scan_is_exact_for_a_linear_input_on_irregular_times(decay: float) -> None:
    times = _irregular_times()
    operator = VolterraOperator(1.3, decay)
    result = operator(jnp.asarray(times), jnp.asarray(1.0 + 2.0 * times))
    reference = [
        integrate.quad(
            lambda s, end=end: 1.3 * np.exp(-decay * (end - s)) * (1.0 + 2.0 * s),
            0.0,
            end,
            epsabs=1e-13,
            epsrel=1e-12,
        )[0]
        for end in times
    ]
    np.testing.assert_allclose(result, reference, rtol=1e-12, atol=1e-13)


def test_scan_matches_the_dense_causal_quadrature_on_a_fine_grid() -> None:
    times = jnp.linspace(0.0, 4.0, 801)
    values = jnp.sin(3.0 * times) + times
    scan = VolterraOperator(1.5, 0.8)(times, values)
    dense = causal_quadrature(Exponential(1.5, 0.8), times, values)
    # both are second order in the spacing h = 0.005: the gap is O(h²)
    np.testing.assert_allclose(scan, dense, rtol=0, atol=5e-5)


def test_atoms_reproduce_the_exponential_hawkes_intensity() -> None:
    # λ(t) = μ + ∑_{τⱼ < t} α e^(−β(t − τⱼ)), read on a grid merged with the events
    baseline, jump, decay = 0.4, 0.8, 1.7
    events = np.array([0.3, 0.9, 1.0, 2.6, 4.1])
    grid = np.linspace(0.0, 5.0, 26)
    # grid first, so a grid time equal to an event's sorts before it (λ(t⁻))
    times = np.concatenate([grid, events])
    order = np.argsort(times, kind="stable")
    masses = np.concatenate([np.zeros(grid.size), np.ones(events.size)])[order]
    times = times[order]
    excitation = VolterraOperator(jump, decay).atoms(
        jnp.asarray(times), jnp.asarray(masses)
    )
    intensity = baseline + np.asarray(excitation)
    past = events[None, :] < times[:, None]
    lags = times[:, None] - events[None, :]
    closed_form = baseline + np.sum(
        np.where(past, jump * np.exp(-decay * lags), 0.0), -1
    )
    np.testing.assert_allclose(intensity, closed_form, rtol=1e-13)


def test_batch_axes_and_transforms() -> None:
    times = jnp.linspace(0.0, 2.0, 9)
    operator = VolterraOperator(0.9, 1.1)
    values = jnp.asarray(np.random.default_rng(1).normal(size=(3, 9)))
    batched = operator(times, values)
    for row in range(3):
        np.testing.assert_allclose(
            batched[row], operator(times, values[row]), rtol=1e-14
        )
    assert_traces(lambda f: operator(times, f), values)
    assert_traces(lambda m: operator.atoms(times, m), values)


def test_gradients_match_finite_differences() -> None:
    times = jnp.array([0.0, 0.3, 0.35, 1.2, 2.0])

    def apply(params):
        scale, decay, values = params
        return VolterraOperator(scale, decay)(times, values)

    params = (jnp.asarray(1.2), jnp.asarray(0.6), jnp.array([1.0, -0.5, 2.0, 0.3, 0.7]))
    assert_grad_matches_fd(apply, params)
    # the series branch at small βΔ
    assert_grad_matches_fd(apply, (jnp.asarray(1.2), jnp.asarray(0.05), params[2]))


def test_cost_is_linear_in_the_number_of_times() -> None:
    # the compiled scan's temporaries grow like T, never T²
    operator = VolterraOperator(1.0, 0.5)
    sizes = []
    for count in (1000, 8000):
        times = jnp.linspace(0.0, 1.0, count)

        def apply(values, times=times):
            return operator(times, values)

        compiled = jax.jit(apply).lower(jnp.ones(count)).compile()
        sizes.append(compiled.memory_analysis().temp_size_in_bytes)
    assert sizes[1] <= 8 * sizes[0] + 4096


def test_validation() -> None:
    operator = VolterraOperator(1.0, 1.0)
    # jaxtyping's hook sees shape mismatches first here; the checks are for users
    mismatched = (ValidationError, TypeCheckError)
    with pytest.raises(mismatched):
        operator(jnp.ones((2, 2)), jnp.ones(2))
    with pytest.raises(mismatched):
        operator(jnp.arange(3.0), jnp.ones(4))
    with pytest.raises(mismatched):
        operator.atoms(jnp.arange(3.0), jnp.ones(2))
    with pytest.raises(mismatched):
        causal_quadrature(Exponential(1.0, 1.0), jnp.arange(3.0), jnp.ones(2))
    with pytest.raises(ValidationError, match="scalars"):
        VolterraOperator(jnp.ones(2), 1.0)
    with pytest.raises(ValidationError, match="'times' must be a non-empty vector"):
        _check_series(jnp.ones((2, 2)), jnp.ones(2), "values")
    with pytest.raises(ValidationError, match="'masses' must have 3"):
        _check_series(jnp.arange(3.0), jnp.ones(2), "masses")
