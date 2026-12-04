"""Tests for the resampling schemes in `integrix.expect` (#132).

Oracles: every scheme is unbiased, 𝔼[Oₖ] = M Wₖ for the copies Oₖ of sample k,
checked over many keys within a number of standard errors; systematic and
stratified copies obey their deterministic bounds for every key; multinomial
copies have the multinomial variance; residual copies are at least ⌊M Wₖ⌋.
A weight of −∞ is never selected, a constant shift of the log weights changes
nothing, and jit and vmap over a batch agree with a loop.
"""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from _harness import assert_traces
from jaxtyping import TypeCheckError

import integrix as ix
from integrix.expect import (
    resample_conditional,
    resample_multinomial,
    resample_residual,
    resample_stratified,
    resample_systematic,
)


SCHEMES = {
    "systematic": resample_systematic,
    "stratified": resample_stratified,
    "multinomial": resample_multinomial,
    "residual": resample_residual,
}
# one dominant weight, several moderate and two tiny ones
WEIGHTS = np.array([0.55, 0.15, 0.1, 0.08, 0.06, 0.04, 0.019, 0.001])
NUM_SAMPLES = 8
NUM_KEYS = 20_000


def _counts(scheme, log_weights, num_samples, num_keys, seed=0):
    keys = jax.random.split(jax.random.key(seed), num_keys)
    ancestors = jax.jit(jax.vmap(lambda key: scheme(key, log_weights, num_samples)))(
        keys
    )
    size = log_weights.shape[0]
    # Oₖ per key: (num_keys, size)
    return np.asarray(jax.nn.one_hot(ancestors, size).sum(axis=1))


@pytest.mark.parametrize("name", list(SCHEMES))
def test_every_scheme_is_unbiased(name: str) -> None:
    counts = _counts(
        SCHEMES[name], jnp.log(jnp.asarray(WEIGHTS)), NUM_SAMPLES, NUM_KEYS
    )
    mean = counts.mean(axis=0) / NUM_SAMPLES
    stderr = counts.std(axis=0, ddof=1) / NUM_SAMPLES / np.sqrt(NUM_KEYS)
    # 4 standard errors of the mean over 20,000 independent keys; a floor for
    # schemes whose count is deterministic for some k (zero sample variance)
    tolerance = 4 * stderr + 1e-12
    np.testing.assert_array_less(
        np.abs(mean - WEIGHTS), tolerance + 1e-3 * (stderr == 0)
    )


def test_systematic_copies_are_floor_or_ceiling() -> None:
    counts = _counts(resample_systematic, jnp.log(jnp.asarray(WEIGHTS)), 50, 2_000)
    scaled = 50 * WEIGHTS
    assert (counts >= np.floor(scaled - 1e-9)).all()
    assert (counts <= np.ceil(scaled + 1e-9)).all()


def test_stratified_copies_are_within_two() -> None:
    counts = _counts(resample_stratified, jnp.log(jnp.asarray(WEIGHTS)), 50, 2_000)
    assert (np.abs(counts - 50 * WEIGHTS) < 2).all()


def test_multinomial_copies_have_the_multinomial_variance() -> None:
    counts = _counts(
        resample_multinomial, jnp.log(jnp.asarray(WEIGHTS)), NUM_SAMPLES, NUM_KEYS
    )
    expected = NUM_SAMPLES * WEIGHTS * (1 - WEIGHTS)
    # the sample variance of a binomial count over 20,000 keys is within 10 %
    # of its mean for these weights (relative sd ≈ √(2/n) ≈ 1 %, plus kurtosis)
    np.testing.assert_allclose(counts.var(axis=0, ddof=1), expected, rtol=0.1)


def test_residual_keeps_the_deterministic_copies() -> None:
    counts = _counts(resample_residual, jnp.log(jnp.asarray(WEIGHTS)), 50, 2_000)
    # softmax of log W can round 50 Wₖ = 3 down to 2.999…, so floor a hair lower
    assert (counts >= np.floor(50 * WEIGHTS - 1e-9)).all()
    np.testing.assert_allclose(counts.sum(axis=1), 50)


@pytest.mark.parametrize("name", list(SCHEMES))
def test_a_zero_weight_is_never_selected(name: str) -> None:
    log_weights = jnp.array([0.0, -jnp.inf, 1.0, -jnp.inf, -2.0])
    counts = _counts(SCHEMES[name], log_weights, 5, 2_000)
    assert (counts[:, 1] == 0).all()
    assert (counts[:, 3] == 0).all()


def test_equal_weights_give_each_index_once_under_systematic() -> None:
    keys = jax.random.split(jax.random.key(3), 50)
    for key in keys:
        np.testing.assert_array_equal(
            resample_systematic(key, jnp.zeros(7), 7), np.arange(7)
        )


@pytest.mark.parametrize("name", list(SCHEMES))
def test_a_constant_shift_changes_nothing(name: str) -> None:
    log_weights = jnp.log(jnp.asarray(WEIGHTS))
    key = jax.random.key(11)
    np.testing.assert_array_equal(
        SCHEMES[name](key, log_weights, 16), SCHEMES[name](key, log_weights + 37.5, 16)
    )


@pytest.mark.parametrize("name", list(SCHEMES))
def test_jit_and_vmap_agree_with_a_loop(name: str) -> None:
    batch = 4
    keys = jax.random.split(jax.random.key(5), batch)
    log_weights = jax.random.normal(jax.random.key(6), (batch, 9))
    assert_traces(lambda key, log_w: SCHEMES[name](key, log_w, 9), keys, log_weights)


@pytest.mark.parametrize("name", list(SCHEMES))
def test_float32_weights_spread_over_700_nats(name: str) -> None:
    log_weights = jnp.linspace(-700.0, 0.0, 64, dtype=jnp.float32)
    ancestors = SCHEMES[name](jax.random.key(0), log_weights, 64)
    assert ancestors.shape == (64,)
    assert ((ancestors >= 0) & (ancestors < 64)).all()
    # the largest weight dominates by e¹¹ per step, so almost all go to the last
    assert (ancestors >= 60).all()


@pytest.mark.parametrize("name", ["systematic", "stratified"])
def test_a_float32_position_rounding_to_one_never_picks_a_trailing_zero(
    name: str,
) -> None:
    # (1023 + U)/1024 rounds to 1.0 in float32 for U near 1; scan many keys
    log_weights = jnp.array([0.0, -jnp.inf], dtype=jnp.float32)
    keys = jax.random.split(jax.random.key(9), 256)
    ancestors = jax.vmap(lambda key: SCHEMES[name](key, log_weights, 1024))(keys)
    assert (ancestors == 0).all()


def test_the_largest_float32_uniform_is_kept_below_one() -> None:
    from integrix._src.expect._resampling import _inverse_cdf

    log_weights = jnp.array([0.0, -jnp.inf], dtype=jnp.float32)
    ancestors = _inverse_cdf(log_weights, jnp.ones(3, dtype=jnp.float32))
    assert (ancestors == 0).all()


@pytest.mark.parametrize("name", list(SCHEMES))
def test_every_weight_minus_infinity_gives_uniform_ancestors(name: str) -> None:
    ancestors = SCHEMES[name](jax.random.key(0), jnp.full(6, -jnp.inf), 6)
    assert ((ancestors >= 0) & (ancestors < 6)).all()


@pytest.mark.parametrize("name", list(SCHEMES))
def test_more_or_fewer_ancestors_than_samples(name: str) -> None:
    log_weights = jnp.log(jnp.asarray(WEIGHTS))
    assert SCHEMES[name](jax.random.key(0), log_weights, 3).shape == (3,)
    assert SCHEMES[name](jax.random.key(0), log_weights, 21).shape == (21,)


class TestConditional:
    def test_keep_is_at_slot_for_every_key(self) -> None:
        keys = jax.random.split(jax.random.key(2), 500)
        log_weights = jnp.log(jnp.asarray(WEIGHTS))
        ancestors = jax.vmap(
            lambda key: resample_conditional(key, log_weights, 8, keep=6, slot=3)
        )(keys)
        assert (ancestors[:, 3] == 6).all()

    def test_the_other_entries_are_unbiased(self) -> None:
        keys = jax.random.split(jax.random.key(4), NUM_KEYS)
        log_weights = jnp.log(jnp.asarray(WEIGHTS))
        ancestors = jax.jit(
            jax.vmap(
                lambda key: resample_conditional(key, log_weights, 8, keep=7, slot=0)
            )
        )(keys)
        others = np.asarray(jax.nn.one_hot(ancestors[:, 1:], 8).sum(axis=1))
        mean = others.mean(axis=0) / 7
        stderr = others.std(axis=0, ddof=1) / 7 / np.sqrt(NUM_KEYS)
        np.testing.assert_array_less(np.abs(mean - WEIGHTS), 4 * stderr + 1e-12)

    @pytest.mark.parametrize(("keep", "slot"), [(8, 0), (-1, 0), (0, 8), (0, -1)])
    def test_out_of_range_keep_or_slot_raises(self, keep: int, slot: int) -> None:
        # eqx.error_if raises EquinoxRuntimeError eagerly; under jit the error
        # can surface wrapped in JaxRuntimeError, so accept either
        with pytest.raises(
            (eqx.EquinoxRuntimeError, jax.errors.JaxRuntimeError),
            match=r"keep|slot",
        ):
            jax.jit(
                lambda k, s: resample_conditional(
                    jax.random.key(0), jnp.zeros(8), 8, keep=k, slot=s
                )
            )(keep, slot)

    def test_only_multinomial_is_implemented(self) -> None:
        with pytest.raises((ix.ValidationError, TypeCheckError)):
            resample_conditional(
                jax.random.key(0),
                jnp.zeros(4),
                4,
                keep=0,
                scheme="systematic",  # type: ignore[arg-type]
            )


class TestValidation:
    # the jaxtyping import hook in conftest checks annotations first; without it
    # (a user's run) the ValidationError names the argument
    @pytest.mark.parametrize("name", list(SCHEMES))
    def test_a_scalar_is_rejected(self, name: str) -> None:
        with pytest.raises((ix.ValidationError, TypeCheckError)):
            SCHEMES[name](jax.random.key(0), jnp.asarray(0.0), 4)

    @pytest.mark.parametrize("name", list(SCHEMES))
    def test_a_matrix_is_rejected(self, name: str) -> None:
        with pytest.raises((ix.ValidationError, TypeCheckError)):
            SCHEMES[name](jax.random.key(0), jnp.zeros((2, 3)), 4)

    @pytest.mark.parametrize("num_samples", [0, -1, 2.5])
    def test_num_samples_must_be_a_positive_int(self, num_samples) -> None:
        with pytest.raises((ix.ValidationError, TypeCheckError)):
            resample_systematic(jax.random.key(0), jnp.zeros(4), num_samples)
