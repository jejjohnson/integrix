"""Resampling: ancestor indices that make a weighted cloud equally weighted."""

from __future__ import annotations

from typing import Literal

import einx
import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, ArrayLike, Float, Int, PRNGKeyArray

from integrix._src.expect._diagnostics import _as_log_weights
from integrix.exceptions import ValidationError


__all__ = [
    "resample_conditional",
    "resample_multinomial",
    "resample_residual",
    "resample_stratified",
    "resample_systematic",
]


def resample_systematic(
    key: PRNGKeyArray,
    log_weights: Float[ArrayLike, " sample"],
    num_samples: int,
) -> Int[Array, " num_samples"]:
    """Systematic resampling: aᵐ = F⁻¹((m − 1 + U)/M) with one U uniform on [0, 1).

    F is the cumulative sum of the normalised weights W = softmax(log w). Each
    sample k is copied ⌊M Wₖ⌋ or ⌈M Wₖ⌉ times, and 𝔼[copies of k] = M Wₖ. One
    uniform for the whole cloud gives the lowest variance of the four schemes
    in most problems (Douc & Cappé, 2005).

    Args:
        key: A JAX PRNG key.
        log_weights: Unnormalised log weights log wₖ, one per sample. A weight
            of −∞ is never selected.
        num_samples: The number M of ancestors to draw (a static int).

    Returns:
        Sorted ancestor indices in [0, N), one per new sample.

    Raises:
        ValidationError: If ``log_weights`` is not a vector or
            ``num_samples`` is not positive.

    Examples:
        >>> import jax, jax.numpy as jnp
        >>> ancestors = resample_systematic(jax.random.key(0), jnp.zeros(4), 4)
        >>> ancestors.tolist()
        [0, 1, 2, 3]
    """
    log_weights = _as_log_weight_vector(log_weights)
    _check_num_samples(num_samples)
    dtype = log_weights.dtype
    # uᵐ = (m − 1 + U) / M
    uniform = jax.random.uniform(key, (), dtype=dtype)
    uniforms = (jnp.arange(num_samples, dtype=dtype) + uniform) / num_samples
    return _inverse_cdf(log_weights, uniforms)


def resample_stratified(
    key: PRNGKeyArray,
    log_weights: Float[ArrayLike, " sample"],
    num_samples: int,
) -> Int[Array, " num_samples"]:
    """Stratified resampling: aᵐ = F⁻¹((m − 1 + Uᵐ)/M), one Uᵐ per stratum.

    F is the cumulative sum of W = softmax(log w). Each of the M strata
    [(m − 1)/M, m/M) gets its own uniform, so the number of copies of k is
    within 2 of M Wₖ and its mean is M Wₖ.

    Args:
        key: A JAX PRNG key.
        log_weights: Unnormalised log weights log wₖ, one per sample.
        num_samples: The number M of ancestors to draw (a static int).

    Returns:
        Sorted ancestor indices in [0, N), one per new sample.

    Raises:
        ValidationError: If ``log_weights`` is not a vector or
            ``num_samples`` is not positive.

    Examples:
        >>> import jax, jax.numpy as jnp
        >>> log_w = jnp.log(jnp.array([0.5, 0.5, 0.0]))
        >>> ancestors = resample_stratified(jax.random.key(0), log_w, 4)
        >>> ancestors.tolist()
        [0, 0, 1, 1]
    """
    log_weights = _as_log_weight_vector(log_weights)
    _check_num_samples(num_samples)
    dtype = log_weights.dtype
    # uᵐ = (m − 1 + Uᵐ) / M
    uniform = jax.random.uniform(key, (num_samples,), dtype=dtype)
    uniforms = (jnp.arange(num_samples, dtype=dtype) + uniform) / num_samples
    return _inverse_cdf(log_weights, uniforms)


def resample_multinomial(
    key: PRNGKeyArray,
    log_weights: Float[ArrayLike, " sample"],
    num_samples: int,
) -> Int[Array, " num_samples"]:
    """Multinomial resampling: M i.i.d. draws aᵐ ~ Cat(W), W = softmax(log w).

    Drawn as F⁻¹ of M sorted uniforms, so the copies (O₁, …, O_N) are
    multinomial with 𝔼[Oₖ] = M Wₖ and 𝕍[Oₖ] = M Wₖ(1 − Wₖ), the largest
    variance of the four schemes.

    Args:
        key: A JAX PRNG key.
        log_weights: Unnormalised log weights log wₖ, one per sample.
        num_samples: The number M of ancestors to draw (a static int).

    Returns:
        Sorted ancestor indices in [0, N), one per new sample.

    Raises:
        ValidationError: If ``log_weights`` is not a vector or
            ``num_samples`` is not positive.

    Examples:
        >>> import jax, jax.numpy as jnp
        >>> log_w = jnp.array([0.0, -jnp.inf, 0.0])
        >>> ancestors = resample_multinomial(jax.random.key(0), log_w, 6)
        >>> bool((ancestors != 1).all())
        True
    """
    log_weights = _as_log_weight_vector(log_weights)
    _check_num_samples(num_samples)
    # uᵐ i.i.d. uniform on [0, 1), sorted so the ancestors come out sorted
    uniforms = jnp.sort(
        jax.random.uniform(key, (num_samples,), dtype=log_weights.dtype)
    )
    return _inverse_cdf(log_weights, uniforms)


def resample_residual(
    key: PRNGKeyArray,
    log_weights: Float[ArrayLike, " sample"],
    num_samples: int,
) -> Int[Array, " num_samples"]:
    """Residual resampling: ⌊M Wₖ⌋ copies of each k, the rest multinomial.

    The R = M − ∑ₖ ⌊M Wₖ⌋ remaining ancestors are drawn i.i.d. from the
    residual weights M Wₖ − ⌊M Wₖ⌋, so Oₖ ≥ ⌊M Wₖ⌋ and 𝔼[Oₖ] = M Wₖ. The
    output keeps a static length M: the deterministic copies come first,
    then the residual draws fill the remaining slots.

    Args:
        key: A JAX PRNG key.
        log_weights: Unnormalised log weights log wₖ, one per sample.
        num_samples: The number M of ancestors to draw (a static int).

    Returns:
        Ancestor indices in [0, N), one per new sample.

    Raises:
        ValidationError: If ``log_weights`` is not a vector or
            ``num_samples`` is not positive.

    Examples:
        >>> import jax, jax.numpy as jnp
        >>> log_w = jnp.log(jnp.array([0.75, 0.25]))
        >>> ancestors = resample_residual(jax.random.key(0), log_w, 4)
        >>> sorted(ancestors.tolist())
        [0, 0, 0, 1]
    """
    log_weights = _as_log_weight_vector(log_weights)
    _check_num_samples(num_samples)
    size = log_weights.shape[0]
    weights = _normalised(log_weights)
    # M Wₖ, split into ⌊M Wₖ⌋ deterministic copies and a residual
    scaled = num_samples * weights
    copies = jnp.floor(scaled)
    residual = scaled - copies
    num_copies = einx.sum("sample ->", copies).astype(jnp.int32)
    # the deterministic part, padded to M; slots ≥ ∑⌊M Wₖ⌋ are overwritten
    deterministic = jnp.repeat(
        jnp.arange(size), copies.astype(jnp.int32), total_repeat_length=num_samples
    )
    # R residual draws from Cat(residual / R); draw M and keep what is needed
    log_residual = jnp.where(residual > 0, jnp.log(residual), -jnp.inf)
    log_residual = jnp.where(
        jnp.isneginf(log_residual).all(), jnp.zeros_like(log_residual), log_residual
    )
    # unsorted, so the first R slots past the copies are an i.i.d. draw
    uniforms = jax.random.uniform(key, (num_samples,), dtype=log_weights.dtype)
    drawn = _inverse_cdf(log_residual, uniforms)
    # the draws fill slots ∑⌊M Wₖ⌋, …, M − 1
    drawn = jnp.roll(drawn, num_copies)
    slot = jnp.arange(num_samples)
    return jnp.where(slot < num_copies, deterministic, drawn)


def resample_conditional(
    key: PRNGKeyArray,
    log_weights: Float[ArrayLike, " sample"],
    num_samples: int,
    *,
    keep: Int[ArrayLike, ""],
    slot: Int[ArrayLike, ""] = 0,
    scheme: Literal["multinomial"] = "multinomial",
) -> Int[Array, " num_samples"]:
    """Conditional resampling: ancestor ``keep`` at ``slot``, the rest drawn.

    Particle Gibbs holds one reference trajectory fixed across resampling.
    The returned ancestors satisfy a[slot] = keep, and the other M − 1 are
    drawn i.i.d. from Cat(W), W = softmax(log w), which is the exact
    conditional of multinomial resampling given that one ancestor (Chopin &
    Singh, 2015). Only the multinomial base is implemented; a systematic
    base needs the conditional uniform of Chopin & Singh, §3.

    Args:
        key: A JAX PRNG key.
        log_weights: Unnormalised log weights log wₖ, one per sample.
        num_samples: The number M of ancestors to draw (a static int).
        keep: The ancestor index held fixed.
        slot: The position at which ``keep`` is placed.
        scheme: The base scheme; only ``"multinomial"``.

    Returns:
        Ancestor indices in [0, N) with ``keep`` at ``slot``. They are not
        sorted.

    Raises:
        ValidationError: If ``log_weights`` is not a vector, ``num_samples``
            is not positive or ``scheme`` is not ``"multinomial"``.
        EquinoxRuntimeError: If ``keep`` is outside [0, N) or ``slot`` outside
            [0, M) (checked with ``eqx.error_if``, so traced values are
            checked too).

    Examples:
        >>> import jax, jax.numpy as jnp
        >>> ancestors = resample_conditional(
        ...     jax.random.key(0), jnp.zeros(5), 5, keep=3, slot=2
        ... )
        >>> int(ancestors[2])
        3
    """
    if scheme != "multinomial":
        raise ValidationError(
            f"'scheme' must be 'multinomial', got {scheme!r}; a systematic "
            "conditional resampler is not implemented"
        )
    log_weights = _as_log_weight_vector(log_weights)
    _check_num_samples(num_samples)
    size = log_weights.shape[0]
    keep = jnp.asarray(keep, dtype=jnp.int32)
    slot = jnp.asarray(slot, dtype=jnp.int32)
    # an out-of-range keep would insert an invalid index, and an out-of-range
    # slot would drop the update silently; both may be traced
    keep = eqx.error_if(
        keep, (keep < 0) | (keep >= size), f"'keep' must be in [0, {size})"
    )
    slot = eqx.error_if(
        slot,
        (slot < 0) | (slot >= num_samples),
        f"'slot' must be in [0, {num_samples})",
    )
    # M i.i.d. draws, unsorted so the draws carry no information about the slot
    uniforms = jax.random.uniform(key, (num_samples,), dtype=log_weights.dtype)
    ancestors = _inverse_cdf(log_weights, uniforms)
    return ancestors.at[slot].set(keep)


def _inverse_cdf(
    log_weights: Float[Array, " sample"],
    uniforms: Float[Array, " num_samples"],
) -> Int[Array, " num_samples"]:
    """aᵐ = min{k : Fₖ > uᵐ}, F the cumulative sum of softmax(log w)."""
    size = log_weights.shape[0]
    # (m − 1 + U)/M can round up to 1 in float32; keep every u < 1 so that
    # u < F_N = 1 and a trailing zero weight is never selected
    below_one = jnp.nextafter(jnp.asarray(1.0, uniforms.dtype), 0.0)
    uniforms = jnp.minimum(uniforms, below_one)
    # Fₖ = ∑_{j ≤ k} Wⱼ, with F_N = 1 exactly so rounding never yields N
    cumulative = jnp.cumsum(_normalised(log_weights))
    cumulative = cumulative.at[-1].set(1.0)
    ancestors = jnp.searchsorted(cumulative, uniforms, side="right")
    return jnp.clip(ancestors, 0, size - 1).astype(jnp.int32)


def _normalised(log_weights: Float[Array, " sample"]) -> Float[Array, " sample"]:
    """W = softmax(log w); uniform when every weight is −∞."""
    all_zero = jnp.isneginf(log_weights).all()
    safe = jnp.where(all_zero, jnp.zeros_like(log_weights), log_weights)
    return jax.nn.softmax(safe)


def _as_log_weight_vector(log_weights: ArrayLike) -> Float[Array, " sample"]:
    """Log weights as a floating vector (callers vmap over batches)."""
    array = _as_log_weights(log_weights)
    if array.ndim != 1:
        raise ValidationError(
            f"'log_weights' must be a vector, got shape {array.shape}; "
            "vmap over a batch of weight vectors"
        )
    return array


def _check_num_samples(num_samples: int) -> None:
    """``num_samples`` is a positive Python int."""
    if not isinstance(num_samples, int) or num_samples < 1:
        raise ValidationError(
            f"'num_samples' must be a positive int, got {num_samples!r}"
        )
