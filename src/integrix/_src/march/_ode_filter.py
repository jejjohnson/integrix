"""`ODEFilter`: a probabilistic ODE solver, a Gaussian filter under a Wiener prior.

The state ξ = [x, ẋ, …, x⁽q⁾] follows a q-times integrated Wiener prior, and
each step conditions it on the ODE's residual observed as zero. The mean is
a classical solution of order q, and the covariance estimates its error.
Every Kalman step is gaussx's square-root form in its preconditioned
coordinates (Krämer and Hennig 2024).
"""

from __future__ import annotations

import operator
from collections.abc import Callable
from typing import Any, Literal

import einx
import equinox as eqx
import gaussx
import jax
import jax.numpy as jnp
import lineax as lx
from jaxtyping import Array, Float, Int, ScalarLike

from integrix._src.march._loop import AbstractStepper
from integrix._src.march._taylor import taylor_coefficients
from integrix.exceptions import ValidationError


__all__ = ["ODEFilter", "ODEFilterState"]


_LINEARISATIONS = ("ek0", "ek1", "diagonal_ek1")
_STRATEGIES = ("filter", "smoother")
_CALIBRATIONS = ("none", "mle", "dynamic")


class ODEFilterState(eqx.Module):
    """The Gaussian over ξ = [x; ẋ; …; x⁽q⁾] at one step, or at every step.

        ξ ~ 𝒩(μ, σ² L Lᵀ)

    The coefficients are stacked derivative first: entries k D_x to
    (k + 1) D_x − 1 hold x⁽ᵏ⁾, so ``mean[..., :D_x]`` is the solution. `run`
    with ``saveat=SaveAt(steps=True)`` stacks every field on a leading time
    axis; `ODEFilter.solution` turns that march into the posterior.

    The last three fields are the backward conditional of the step that
    reached this state, p(ξ_k−1 | ξ_k) = 𝒩(G ξ_k + b, σ² L_b L_bᵀ), for the
    ``"smoother"`` strategy, and ``None`` for the ``"filter"``. The chain of
    them is the posterior as a Gauss–Markov process run backwards in time,
    which a likelihood for an ODE's parameters reads.

    Attributes:
        mean: The mean μ, length (q + 1) D_x.
        chol: The lower-triangular factor L.
        output_scale: The scale σ of the covariance: fixed (``"none"``),
            the running maximum-likelihood estimate (``"mle"``), or one
            (``"dynamic"``, whose factor carries its local scales).
        num_steps: The number of steps taken.
        gain: The backward gain G, or ``None``.
        offset: The backward offset b, or ``None``.
        chol_backward: The factor L_b of the backward noise, or ``None``.
    """

    mean: Float[Array, "*time latent"]
    chol: Float[Array, "*time latent latent"]
    output_scale: Float[Array, "*time"]
    num_steps: Int[Array, "*time"]
    gain: Float[Array, "*time latent latent"] | None = None
    offset: Float[Array, "*time latent"] | None = None
    chol_backward: Float[Array, "*time latent latent"] | None = None

    @property
    def cov(self) -> Float[Array, "*time latent latent"]:
        """The covariance σ² L Lᵀ."""
        # L Lᵀ
        gram = einx.dot("... row k, ... col k -> ... row col", self.chol, self.chol)
        return einx.multiply(
            "..., ... row col -> ... row col", self.output_scale**2, gram
        )

    @property
    def std(self) -> Float[Array, "*time latent"]:
        """The marginal standard deviations, √ of the covariance's diagonal."""
        # √(σ² ∑ₖ L_ik²)
        row_norms = jnp.sqrt(einx.sum("... row [k]", self.chol**2))
        return einx.multiply("..., ... row -> ... row", self.output_scale, row_norms)


class ODEFilter(AbstractStepper):
    """A probabilistic ODE solver: a Gaussian filter under an integrated Wiener prior.

        ẋ = f(t, x, args),    ξ = [x; ẋ; …; x⁽q⁾] ~ q-times integrated Wiener prior
        r_k = E₁ ξ_k − f(t_k, E₀ ξ_k) = 0 observed at each step t_k = t₀ + k h

    with E₀ and E₁ selecting x and ẋ from ξ. Each step predicts ξ under the
    prior and conditions it exactly on the residual r_k linearised at the
    predicted mean. The mean converges at order q, and the covariance
    estimates its error once its scale σ is calibrated.

    Algorithm:
        1. ``init`` builds ξ₀ from x₀ and its first q derivatives by Taylor
           mode (`taylor_coefficients`), with zero covariance.
        2. Each step works in the preconditioned coordinates ξ̄ = T⁻¹ ξ of
           `gaussx.preconditioned_transition`, where the transition F̄ and
           the noise Σ̄ do not depend on h.
        3. Linearise f at the predicted mean: J_f for ``"ek1"``, its
           diagonal for ``"diagonal_ek1"``, zero for ``"ek0"``.
        4. Predict with `gaussx.sqrt_kalman_predict` and condition on r = 0
           with `gaussx.sqrt_kalman_update` (no observation noise), so no
           covariance is formed.
        5. ``"mle"`` keeps the running mean of the whitened residuals
           σ̂² = (1 / (k D_x)) ∑ⱼ rⱼᵀ Sⱼ⁻¹ rⱼ; ``"dynamic"`` estimates
           σ̂_k² = r_kᵀ (H Σ_η Hᵀ)⁻¹ r_k / D_x from the predicted mean before
           each predict, and scales the process noise by it; ``"none"``
           keeps ``output_scale``.
        6. ``"smoother"`` also stores each step's backward conditional
           (`gaussx.sqrt_backward_conditional`), and `ODEFilter.solution`
           runs `gaussx.sqrt_rts_step` back through them.

    Note:
        `run` returns the forward march: filtered states whose ``"mle"``
        scale is the running estimate up to each step. `ODEFilter.solution`
        turns the saved steps into the posterior, with the final scale at
        every step and, for the smoother, the smoothed states. The
        ``"dynamic"`` scale passes no gradient, as in probdiffeq.

    Attributes:
        num_derivatives: The number of derivatives q ≥ 1 in the prior.
        linearisation: ``"ek1"`` (the Jacobian, for stiff and nonlinear
            problems), ``"ek0"`` (zero, explicit and cheapest) or
            ``"diagonal_ek1"`` (the Jacobian's diagonal).
        strategy: ``"filter"`` (each state conditioned on the residuals up
            to it) or ``"smoother"`` (on all of them).
        calibration: ``"mle"``, ``"dynamic"`` or ``"none"`` (Bosch, Hennig
            and Tronarp 2021 compare them).
        output_scale: The prior's fixed scale σ for ``"none"``.

    Examples:
        ẋ = −x from x₀ = 1: the mean follows e⁻ᵗ, and the standard deviation
        is small:

        >>> import jax.numpy as jnp
        >>> from diffrax import SaveAt
        >>> from integrix.march import ODEFilter, run
        >>> solver = ODEFilter(num_derivatives=3)
        >>> states = run(
        ...     solver,
        ...     lambda t, x, args: -x,
        ...     0.0,
        ...     jnp.array([1.0]),
        ...     0.1,
        ...     10,
        ...     saveat=SaveAt(steps=True),
        ... )
        >>> posterior = solver.solution(states)
        >>> posterior.mean.shape
        (10, 4)
        >>> bool(jnp.allclose(posterior.mean[-1, 0], jnp.exp(-1.0), atol=1e-6))
        True
        >>> bool(posterior.std[-1, 0] < 1e-4)
        True

        The smoother also returns the backward chain, one conditional per
        step:

        >>> smoother = ODEFilter(num_derivatives=3, strategy="smoother")
        >>> states = run(
        ...     smoother,
        ...     lambda t, x, args: -x,
        ...     0.0,
        ...     jnp.array([1.0]),
        ...     0.1,
        ...     10,
        ...     saveat=SaveAt(steps=True),
        ... )
        >>> smoother.solution(states).gain.shape
        (10, 4, 4)

    References:
        Schober, Särkkä and Hennig (2019), A probabilistic model for the
        numerical solution of initial value problems, Statistics and
        Computing 29(1). Krämer and Hennig (2024), Stable implementation of
        probabilistic ODE solvers, JMLR 25(111). Bosch, Hennig and Tronarp
        (2021), Calibrated adaptive probabilistic ODE solvers, AISTATS.
    """

    num_derivatives: int = eqx.field(static=True, default=4)
    linearisation: Literal["ek0", "ek1", "diagonal_ek1"] = eqx.field(
        static=True, default="ek1"
    )
    strategy: Literal["filter", "smoother"] = eqx.field(static=True, default="filter")
    calibration: Literal["none", "mle", "dynamic"] = eqx.field(
        static=True, default="mle"
    )
    output_scale: ScalarLike = 1.0

    def __check_init__(self) -> None:
        try:
            num_derivatives = operator.index(self.num_derivatives)
        except TypeError as err:
            raise ValidationError(
                f"'num_derivatives' must be a Python integer, got "
                f"{type(self.num_derivatives).__name__}"
            ) from err
        if num_derivatives < 1:
            raise ValidationError(
                f"'num_derivatives' must be at least 1, got {num_derivatives}"
            )
        for name, allowed in (
            ("linearisation", _LINEARISATIONS),
            ("strategy", _STRATEGIES),
            ("calibration", _CALIBRATIONS),
        ):
            if getattr(self, name) not in allowed:
                raise ValidationError(
                    f"'{name}' must be one of {allowed}, got {getattr(self, name)!r}"
                )

    @property
    def order(self) -> int:
        """The order q of the prior, the rate the mean is quoted with.

        The tests measure q + 1 on smooth problems (a damped linear system,
        the logistic equation), for EK0 and EK1 alike.
        """
        return self.num_derivatives

    def init(
        self,
        rhs: Callable[..., Float[Array, " state"]],
        t0: ScalarLike,
        y0: Float[Array, " state"],
        dt: ScalarLike,
        args: Any,
    ) -> tuple[None, ODEFilterState]:
        """Build ξ₀ from x₀ by Taylor mode and take the first step: ``(None, y₁)``."""
        # [x₀; ẋ₀; …; x₀⁽q⁾], derivative first
        derivatives = taylor_coefficients(
            rhs, y0, t0, order=self.num_derivatives, args=args
        )
        mean = einx.id("derivative state -> (derivative state)", derivatives)
        size = mean.shape[0]
        start_scale = {
            "none": self.output_scale,
            "mle": 0.0,
            "dynamic": 1.0,
        }[self.calibration]
        start = ODEFilterState(
            mean=mean,
            chol=jnp.zeros((size, size), dtype=mean.dtype),
            output_scale=jnp.asarray(start_scale, dtype=mean.dtype),
            num_steps=jnp.asarray(0),
        )
        return None, self._step(rhs, t0, start, dt, args)

    def step(
        self,
        rhs: Callable[..., Float[Array, " state"]],
        t: ScalarLike,
        y: ODEFilterState,
        dt: ScalarLike,
        state: None,
        args: Any,
    ) -> tuple[ODEFilterState, None]:
        """One predict–condition step from tₙ to tₙ + h: ``(yₙ₊₁, None)``."""
        return self._step(rhs, t, y, dt, args), state

    def solution(self, states: ODEFilterState) -> ODEFilterState:
        """The posterior from the march `run` returns.

        ``"mle"`` sets every step's scale to the final estimate σ̂, and
        ``"smoother"`` runs the RTS pass back through the stored backward
        conditionals, from the last filtered state:

            μ_k|K = G_k+1 μ_k+1|K + b_k+1,    L_k|K = tria([G_k+1 L_k+1|K, L_b,k+1])

        Args:
            states: The states of every step, from `run` with
                ``saveat=SaveAt(steps=True)``; the filter also takes the final
                state alone.

        Returns:
            The posterior at every step (or the final one), with the backward
            chain unchanged.

        Raises:
            ValidationError: If the smoother gets states that are not stacked
                over steps, or that carry no backward chain.
        """
        stacked = states.mean.ndim == 2
        if self.strategy == "smoother" and not stacked:
            raise ValidationError(
                "'states' must hold every step for the smoother: run with "
                "saveat=SaveAt(steps=True)"
            )
        if self.calibration == "mle" and stacked:
            # σ̂ of the whole march at every step
            final = jnp.broadcast_to(states.output_scale[-1], states.output_scale.shape)
            states = eqx.tree_at(lambda s: s.output_scale, states, final)
        if self.strategy == "filter":
            return states

        def back(carry, backward):
            # μ_k|K, L_k|K from step k + 1 and its backward conditional
            smoothed = gaussx.sqrt_rts_step(*carry, *backward)
            return smoothed, smoothed

        last = (states.mean[-1], states.chol[-1])
        # the conditional stored at step k + 1 points back to step k
        gain, offset, chol_backward = states.gain, states.offset, states.chol_backward
        if gain is None or offset is None or chol_backward is None:
            raise ValidationError(
                "'states' carry no backward chain: march them with this smoother"
            )
        chain = (gain[1:], offset[1:], chol_backward[1:])
        _, (means, chols) = jax.lax.scan(back, last, chain, reverse=True)
        mean = jnp.concatenate([means, states.mean[-1:]])
        chol = jnp.concatenate([chols, states.chol[-1:]])
        return eqx.tree_at(lambda s: (s.mean, s.chol), states, (mean, chol))

    def _step(
        self,
        rhs: Callable[..., Float[Array, " state"]],
        t: ScalarLike,
        y: ODEFilterState,
        dt: ScalarLike,
        args: Any,
    ) -> ODEFilterState:
        """Predict ξ to t + h and condition it on the residual there."""
        order = self.num_derivatives
        dtype = y.mean.dtype
        size = y.mean.shape[0]
        dim = size // (order + 1)
        identity = jnp.eye(dim, dtype=dtype)
        t_next = t + dt

        # --- the prior in preconditioned coordinates ξ̄ = T⁻¹ ξ ---
        kernel = gaussx.IntegratedWienerSDE(
            diffusion=jnp.ones((), dtype=dtype), order=order
        )
        scale, transition, noise = gaussx.preconditioned_transition(
            kernel, jnp.asarray(dt, dtype=dtype)
        )
        # T, F̄ and L̄_η, each one block per derivative, Kronecker with I_D
        scale = einx.multiply("k, d -> (k d)", scale, jnp.ones(dim, dtype=dtype))
        transition = jnp.kron(transition, identity)
        chol_noise = jnp.kron(jnp.linalg.cholesky(noise), identity)
        # ξ̄ = T⁻¹ ξ, L̄ = T⁻¹ L
        mean = y.mean / scale
        chol = einx.divide("row col, row -> row col", y.chol, scale)

        # --- linearise the residual at the predicted mean ---
        # ξ⁻ = T F̄ ξ̄, whose first block is the predicted state
        predicted_mean = transition @ mean
        state = (scale * predicted_mean)[:dim]

        def field(x: Float[Array, " state"]) -> Float[Array, " state"]:
            return jnp.asarray(rhs(t_next, x, args), dtype=dtype)

        value = field(state)
        if self.linearisation == "ek0":
            jacobian = jnp.zeros((dim, dim), dtype=dtype)
        else:
            jacobian = jax.jacfwd(field)(state)
            if self.linearisation == "diagonal_ek1":
                jacobian = jnp.diag(jnp.diagonal(jacobian))
        # H = E₁ − J E₀, then H̄ = H T
        obs_model = jnp.block(
            [[-jacobian, identity, jnp.zeros((dim, (order - 1) * dim), dtype=dtype)]]
        )
        obs_model = einx.multiply("obs latent, latent -> obs latent", obs_model, scale)
        # r(ξ) ≈ H ξ − (f − J x) observed as 0: condition H ξ on f − J x
        target = value - jacobian @ state

        # --- the process noise's scale ---
        chol_process = chol_noise
        if self.calibration == "dynamic":
            chol_process = (
                self._dynamic_scale(obs_model, chol_noise, predicted_mean, target)
                * chol_noise
            )

        # --- predict and condition, in the factor form ---
        if self.strategy == "smoother":
            gain, offset, chol_backward = gaussx.sqrt_backward_conditional(
                mean, chol, transition, chol_process
            )
            # back to ξ: G = T Ḡ T⁻¹, b = T b̄, L_b = T L̄_b
            gain = einx.multiply("row col, row -> row col", gain, scale)
            gain = einx.divide("row col, col -> row col", gain, scale)
            offset = scale * offset
            chol_backward = einx.multiply(
                "row col, row -> row col", chol_backward, scale
            )
        else:
            gain = offset = chol_backward = None
        predicted_mean, predicted_chol = gaussx.sqrt_kalman_predict(
            mean, chol, transition, chol_process
        )
        mean, chol, innovation, chol_innovation = gaussx.sqrt_kalman_update(
            predicted_mean, predicted_chol, obs_model, None, target
        )

        # --- calibrate the scale ---
        num_steps = y.num_steps + 1
        output_scale = y.output_scale
        if self.calibration == "mle":
            # rᵀ S⁻¹ r = ‖L_y⁻¹ r‖²
            whitened = lx.linear_solve(
                lx.MatrixLinearOperator(chol_innovation, lx.lower_triangular_tag),
                innovation,
                lx.Triangular(),
            ).value
            # σ̂_k² = ((k − 1) σ̂_k−1² + rᵀ S⁻¹ r / D_x) / k
            total = y.output_scale**2 * y.num_steps + whitened @ whitened / dim
            output_scale = jnp.sqrt(total / num_steps)

        return ODEFilterState(
            mean=scale * mean,
            chol=einx.multiply("row col, row -> row col", chol, scale),
            output_scale=output_scale,
            num_steps=num_steps,
            gain=gain,
            offset=offset,
            chol_backward=chol_backward,
        )

    @staticmethod
    def _dynamic_scale(
        obs_model: Float[Array, "obs latent"],
        chol_noise: Float[Array, "latent latent"],
        predicted_mean: Float[Array, " latent"],
        target: Float[Array, " obs"],
    ) -> Float[Array, ""]:
        """σ̂ from the residual of the predicted mean against the process noise alone."""
        # r = H̄ ξ̄⁻ − (f − J x), the residual at the predicted mean
        residual = obs_model @ predicted_mean - target
        # H̄ L̄_η, and S = H̄ Σ̄ H̄ᵀ
        projected = obs_model @ chol_noise
        innovation_cov = einx.dot("row k, col k -> row col", projected, projected)
        solved = lx.linear_solve(
            lx.MatrixLinearOperator(innovation_cov, lx.positive_semidefinite_tag),
            residual,
            lx.Cholesky(),
        ).value
        # σ̂² = rᵀ S⁻¹ r / D_x, with no gradient, as probdiffeq
        local_scale = jnp.sqrt(residual @ solved / residual.shape[0])
        return jax.lax.stop_gradient(local_scale)
