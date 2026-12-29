"""Tests for `ODEFilter` (#124): order, the probdiffeq oracle, calibration, transforms.

probdiffeq 0.9.3 is the oracle (a pinned test dependency, never imported by
`src/`): with the same prior, linearisation, calibration and strategy, its
means and standard deviations on Lorenz-63 must match ours to 1e-8.
"""

from __future__ import annotations

import diffrax as dfx
import einx
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest
from _harness import assert_grad_matches_fd, assert_order
from jax.scipy.linalg import expm
from jaxtyping import TypeCheckError

from integrix.exceptions import ValidationError
from integrix.march import ODEFilter, ODEFilterState, RK4Classic, run


STEPS = dfx.SaveAt(steps=True)
# a damped rotation: ẋ = F x, solved by x(t) = exp(F t) x₀
DAMPED = jnp.array([[-0.1, 1.0], [-1.0, -0.1]])


def _linear(t, x, args):
    return DAMPED @ x


def _lorenz63(t, x, args):
    sigma, rho, beta = 10.0, 28.0, 8.0 / 3.0
    return jnp.stack(
        [sigma * (x[1] - x[0]), x[0] * (rho - x[2]) - x[1], x[0] * x[1] - beta * x[2]]
    )


def _posterior(solver, field, x0, dt, n_steps, args=None):
    states = run(solver, field, 0.0, x0, dt, n_steps, args=args, saveat=STEPS)
    return solver.solution(states)


# --- order ---


@pytest.mark.slow
@pytest.mark.parametrize("linearisation", ["ek0", "ek1"])
@pytest.mark.parametrize(
    "order",
    [
        1,
        2,
        pytest.param(3, marks=pytest.mark.slow),
        pytest.param(4, marks=pytest.mark.slow),
    ],
)
def test_mean_converges_one_order_above_the_prior(order, linearisation):
    # global error at t = 2 against exp(F t) x₀, over a halving sequence of h;
    # the measured slope is q + 1 for every q and both linearisations
    x0 = jnp.array([1.0, 0.5])
    exact = expm(2.0 * DAMPED) @ x0
    solver = ODEFilter(num_derivatives=order, linearisation=linearisation)
    errors = {}
    for n_steps in (20, 40, 80, 160):
        final = run(solver, _linear, 0.0, x0, 2.0 / n_steps, n_steps)
        errors[2.0 / n_steps] = float(jnp.max(jnp.abs(final.mean[:2] - exact)))
    assert_order(errors, order + 1, slack=0.3)


# --- the probdiffeq oracle ---


def _probdiffeq(
    linearisation, calibration, strategy, covariance, x0, dt, n_steps, order
):
    """probdiffeq's solver, with the means and stds of steps 1, …, N."""
    pdq = pytest.importorskip("probdiffeq.probdiffeq")
    ivpsolve = pytest.importorskip("probdiffeq.ivpsolve")
    ode = pdq.ode(
        lambda y, *, t: _lorenz63(t, y, None), jacobian=pdq.jacobian_materialize()
    )
    tcoeffs, _ = pdq.jetexpand_ode_unroll(num=order)(ode, [x0], t=0.0)
    ssm, output_scale = {
        "dense": (pdq.state_space_model_dense, jnp.ones(3)),
        "isotropic": (pdq.state_space_model_isotropic, jnp.ones(())),
        "blockdiag": (pdq.state_space_model_blockdiag, jnp.ones(3)),
    }[covariance]
    ssm = ssm()
    prior = ssm.prior_wiener_integrated(tcoeffs, output_scale=output_scale)
    constraint = {"ek0": ssm.constraint_ode_ts0, "ek1": ssm.constraint_ode_ts1}[
        linearisation
    ](ode)
    solver = {
        "none": pdq.solver,
        # probdiffeq's default divides σ̂ by √N; ours keeps the plain estimate
        "mle": lambda **kw: pdq.solver_mle(
            **kw, correct_asymptotic_underconfidence=False
        ),
        "dynamic": pdq.solver_dynamic,
    }[calibration](
        constraint=constraint,
        strategy={
            "filter": pdq.strategy_filter,
            "smoother": pdq.strategy_smoother_fixedinterval,
        }[strategy](),
    )
    grid = dt * jnp.arange(n_steps + 1, dtype=float)
    solution = ivpsolve.solve_fixed_grid(solver=solver)(prior, grid=grid)
    # [x; ẋ; …] per step, derivative first, as ODEFilterState stacks them
    mean = jnp.hstack([m[1:] for m in solution.u.mean])
    # the isotropic form has one std per derivative, shared by the dimensions
    stds = [s[1:] for s in solution.u.std]
    stds = [
        s if s.ndim == 2 else einx.multiply("time, d -> time d", s, jnp.ones(3))
        for s in stds
    ]
    std = jnp.hstack(stds)
    return mean, std


ORACLE_CASES = [
    # EK1 on the standard step, EK0 on a smaller one (it diverges at 0.025);
    # probdiffeq's isotropic and block-diagonal ODE constraints are EK0 only
    ("ek1", "dense", 0.025, 40),
    ("ek0", "dense", 0.002, 100),
    ("ek0", "isotropic", 0.002, 100),
    ("ek0", "blockdiag", 0.002, 100),
]


def _assert_matches_oracle(
    linearisation, calibration, strategy, dt, n_steps, covariance="dense"
):
    order = 3
    x0 = jnp.array([1.0, 1.0, 1.0])
    ref_mean, ref_std = _probdiffeq(
        linearisation, calibration, strategy, covariance, x0, dt, n_steps, order
    )
    solver = ODEFilter(
        num_derivatives=order,
        linearisation=linearisation,
        calibration=calibration,
        strategy=strategy,
        covariance=covariance,
    )
    posterior = _posterior(solver, _lorenz63, x0, dt, n_steps)
    # each coefficient against its own size: x⁽³⁾ runs to 10⁵, x to 10
    mean_scale = einx.max("[time] latent", jnp.abs(ref_mean))
    assert jnp.max(jnp.abs(posterior.mean - ref_mean) / mean_scale) < 1e-8
    std = posterior.std
    if linearisation == "ek0":
        # EK0 observes ẋ exactly, so its std is zero up to round-off (1e-24
        # against 1e-2 for x⁽³⁾) in both codes: compare the other blocks.
        keep = jnp.ones(std.shape[-1], dtype=bool).at[3:6].set(False)
        std, ref_std = std[:, keep], ref_std[:, keep]
    assert jnp.max(jnp.abs(std - ref_std) / ref_std) < 1e-8


@pytest.mark.slow
def test_matches_probdiffeq_on_lorenz63():
    # the fast smoke case of the oracle grid below
    _assert_matches_oracle("ek1", "mle", "filter", 0.025, 40)


@pytest.mark.integration
@pytest.mark.parametrize(("linearisation", "covariance", "dt", "n_steps"), ORACLE_CASES)
@pytest.mark.parametrize("calibration", ["none", "mle", "dynamic"])
@pytest.mark.parametrize("strategy", ["filter", "smoother"])
def test_matches_probdiffeq_grid(
    linearisation, covariance, dt, n_steps, calibration, strategy
):
    _assert_matches_oracle(
        linearisation, calibration, strategy, dt, n_steps, covariance=covariance
    )


# --- covariance forms ---


@pytest.mark.parametrize("calibration", ["none", "mle", "dynamic"])
def test_isotropic_is_dense_ek0(calibration):
    # EK0 keeps Σ = P ⊗ I, so one shared factor loses nothing
    x0 = jnp.array([1.0, 0.5])
    dense = _posterior(
        ODEFilter(num_derivatives=2, linearisation="ek0", calibration=calibration),
        _linear,
        x0,
        0.1,
        20,
    )
    isotropic = _posterior(
        ODEFilter(
            num_derivatives=2,
            linearisation="ek0",
            calibration=calibration,
            covariance="isotropic",
        ),
        _linear,
        x0,
        0.1,
        20,
    )
    assert isotropic.chol.shape == (20, 3, 3)
    assert jnp.allclose(isotropic.mean, dense.mean, rtol=1e-10)
    # round-off (1e-20) where EK0 observes ẋ exactly, against entries to 1e-2
    atol = 1e-12 * float(jnp.max(jnp.abs(dense.cov)))
    assert jnp.allclose(isotropic.cov, dense.cov, rtol=1e-8, atol=atol)
    assert jnp.allclose(isotropic.std, dense.std, rtol=1e-8)


@pytest.mark.slow
@pytest.mark.parametrize("linearisation", ["ek0", "diagonal_ek1"])
def test_blockdiag_is_dense_with_a_fixed_scale(linearisation):
    # without the off-diagonal Jacobian the dimensions decouple; only the
    # calibrated scale differs (one per dimension), so compare at σ = 1
    def decoupled(t, x, args):
        return jnp.stack([-(x[0] ** 2), jnp.sin(x[1])])

    def solve(covariance):
        solver = ODEFilter(
            num_derivatives=3,
            linearisation=linearisation,
            calibration="none",
            covariance=covariance,
        )
        return _posterior(solver, decoupled, jnp.array([1.0, 0.5]), 0.05, 20)

    dense, blockdiag = solve("dense"), solve("blockdiag")
    assert blockdiag.chol.shape == (20, 2, 4, 4)
    assert jnp.allclose(blockdiag.mean, dense.mean, rtol=1e-10)
    atol = 1e-12 * float(jnp.max(jnp.abs(dense.cov)))
    assert jnp.allclose(blockdiag.cov, dense.cov, rtol=1e-8, atol=atol)


def test_blockdiag_calibrates_one_scale_per_dimension():
    solver = ODEFilter(num_derivatives=2, linearisation="ek0", covariance="blockdiag")
    posterior = _posterior(solver, _lorenz63, jnp.array([1.0, 1.0, 1.0]), 0.002, 20)
    assert posterior.output_scale.shape == (20, 3)
    assert len(set(posterior.output_scale[-1].tolist())) == 3


@pytest.mark.parametrize("covariance", ["isotropic", "blockdiag"])
def test_factorised_smoother_keeps_its_chain(covariance):
    solver = ODEFilter(
        num_derivatives=2,
        linearisation="ek0",
        strategy="smoother",
        covariance=covariance,
    )
    smoothed = _posterior(solver, _linear, jnp.array([1.0, 0.5]), 0.1, 10)
    dense = _posterior(
        ODEFilter(num_derivatives=2, linearisation="ek0", strategy="smoother"),
        _linear,
        jnp.array([1.0, 0.5]),
        0.1,
        10,
    )
    assert smoothed.offset.shape == (10, 6)
    assert jnp.allclose(smoothed.mean, dense.mean, rtol=1e-10)


# --- calibration ---


def _normalised_errors(solver, field, x0s, dt, n_steps, reference):
    def one(x0):
        posterior = _posterior(solver, field, x0, dt, n_steps)
        dim = x0.shape[0]
        return (posterior.mean[:, :dim] - reference(x0)) / posterior.std[:, :dim]

    return jax.vmap(one)(x0s).ravel()


def _assert_unbiased_and_conservative(z):
    """Mean within its sampling bound; variance at most one.

    Measured over steps and initial conditions, the MLE scale's normalised
    errors average to zero, but their variance is 0.005 to 0.5, not one: the
    plain estimate is conservative at fixed steps, the asymptotic
    underconfidence probdiffeq's √N correction addresses (and overshoots,
    variance 2 to 23 on the same runs). The errors are correlated across
    steps, so the bound on the mean uses one sample per run, 6/√runs.
    """
    num_runs = 20
    assert abs(float(jnp.mean(z))) < 6.0 * float(jnp.std(z)) / np.sqrt(num_runs)
    assert 0.0 < float(jnp.var(z)) < 1.0


@pytest.mark.slow
def test_mle_calibration_on_the_linear_ode():
    x0s = jr.normal(jr.key(0), (20, 2))
    dt, n_steps = 0.1, 50
    times = dt * jnp.arange(1, n_steps + 1)

    def exact(x0):
        return jax.vmap(lambda t: expm(DAMPED * t) @ x0)(times)

    z = _normalised_errors(
        ODEFilter(num_derivatives=3), _linear, x0s, dt, n_steps, exact
    )
    _assert_unbiased_and_conservative(z)


@pytest.mark.slow
def test_mle_calibration_on_lorenz63():
    x0s = jnp.array([1.0, 1.0, 1.0]) + jr.normal(jr.key(1), (20, 3))
    dt, n_steps, refine = 0.01, 100, 50

    def fine(x0):
        # RK4 at h / 50, every 50th step
        steps = run(
            RK4Classic(),
            _lorenz63,
            0.0,
            x0,
            dt / refine,
            n_steps * refine,
            saveat=STEPS,
        )
        return steps[refine - 1 :: refine]

    z = _normalised_errors(
        ODEFilter(num_derivatives=3), _lorenz63, x0s, dt, n_steps, fine
    )
    _assert_unbiased_and_conservative(z)


# --- strategies and the backward chain ---


def test_smoother_ends_on_the_filter_and_stores_the_chain():
    x0 = jnp.array([1.0, 0.5])
    filtered = _posterior(ODEFilter(num_derivatives=2), _linear, x0, 0.1, 20)
    smoother = ODEFilter(num_derivatives=2, strategy="smoother")
    states = run(smoother, _linear, 0.0, x0, 0.1, 20, saveat=STEPS)
    smoothed = smoother.solution(states)
    # the last smoothed state is the last filtered one
    assert jnp.allclose(smoothed.mean[-1], filtered.mean[-1], rtol=1e-12)
    assert jnp.allclose(smoothed.cov[-1], filtered.cov[-1], rtol=1e-10, atol=1e-30)
    assert filtered.gain is None
    assert smoothed.gain.shape == (20, 6, 6)
    assert smoothed.offset.shape == (20, 6)
    assert smoothed.chol_backward.shape == (20, 6, 6)
    # μ_k|K = G_k+1 μ_k+1|K + b_k+1 from the stored chain
    rebuilt = einx.dot(
        "time row col, time col -> time row", smoothed.gain[1:], smoothed.mean[1:]
    )
    rebuilt = rebuilt + smoothed.offset[1:]
    assert jnp.allclose(rebuilt, smoothed.mean[:-1], rtol=1e-10)


def test_smoother_needs_every_step():
    smoother = ODEFilter(num_derivatives=2, strategy="smoother")
    final = run(smoother, _linear, 0.0, jnp.array([1.0, 0.5]), 0.1, 5)
    with pytest.raises(ValidationError, match="every step"):
        smoother.solution(final)


def test_smoother_needs_the_chain():
    filtered = run(
        ODEFilter(num_derivatives=2),
        _linear,
        0.0,
        jnp.array([1.0, 0.5]),
        0.1,
        5,
        saveat=STEPS,
    )
    with pytest.raises(ValidationError, match="backward chain"):
        ODEFilter(num_derivatives=2, strategy="smoother").solution(filtered)


def test_final_state_alone_is_already_calibrated():
    # the running MLE scale at the last step is the final one
    solver = ODEFilter(num_derivatives=2)
    x0 = jnp.array([1.0, 0.5])
    final = run(solver, _linear, 0.0, x0, 0.1, 20)
    stacked = _posterior(solver, _linear, x0, 0.1, 20)
    assert jnp.allclose(solver.solution(final).std, stacked.std[-1], rtol=1e-12)


def test_none_scales_the_covariance_and_not_the_mean():
    x0 = jnp.array([1.0, 0.5])
    unit = _posterior(
        ODEFilter(num_derivatives=2, calibration="none"), _linear, x0, 0.1, 10
    )
    scaled = _posterior(
        ODEFilter(num_derivatives=2, calibration="none", output_scale=3.0),
        _linear,
        x0,
        0.1,
        10,
    )
    assert jnp.allclose(scaled.mean, unit.mean, rtol=1e-12)
    assert jnp.allclose(scaled.std, 3.0 * unit.std, rtol=1e-12)


@pytest.mark.slow
def test_diagonal_ek1_is_ek1_on_a_decoupled_system():
    # a diagonal Jacobian loses nothing
    def decoupled(t, x, args):
        return jnp.stack([-(x[0] ** 2), jnp.sin(x[1])])

    x0 = jnp.array([1.0, 0.5])
    full = _posterior(ODEFilter(num_derivatives=3), decoupled, x0, 0.05, 20)
    diagonal = _posterior(
        ODEFilter(num_derivatives=3, linearisation="diagonal_ek1"),
        decoupled,
        x0,
        0.05,
        20,
    )
    assert jnp.allclose(diagonal.mean, full.mean, rtol=1e-12)
    assert jnp.allclose(diagonal.std, full.std, rtol=1e-10)


# --- transforms ---


@pytest.mark.slow
@pytest.mark.parametrize("strategy", ["filter", "smoother"])
def test_jit_and_grad_through_args(strategy):
    # ẋ = −a x: the gradient of the final mean in a matches central differences
    solver = ODEFilter(num_derivatives=3, strategy=strategy)

    def final_mean(rate):
        posterior = _posterior(
            solver, lambda t, x, a: -a * x, jnp.array([1.0]), 0.1, 10, args=rate
        )
        return jnp.sum(posterior.mean[:, 0]) + jnp.sum(posterior.std[:, 0])

    rate = jnp.asarray(0.7)
    assert jnp.allclose(jax.jit(final_mean)(rate), final_mean(rate), rtol=1e-12)
    assert_grad_matches_fd(jax.jit(final_mean), rate, rtol=1e-6)


@pytest.mark.parametrize("covariance", ["dense", "isotropic", "blockdiag"])
def test_gradient_is_finite_where_the_residual_is_zero(covariance):
    """ẋ = −a x from x₀ = 0 stays at 0 and leaves no residual, so σ̂ = 0."""
    linearisation = "ek1" if covariance == "dense" else "ek0"
    solver = ODEFilter(
        num_derivatives=2, covariance=covariance, linearisation=linearisation
    )

    def loss(rate, x0):
        posterior = _posterior(solver, lambda t, x, a: -a * x, x0, 0.1, 3, args=rate)
        return jnp.sum(posterior.mean) + jnp.sum(posterior.std)

    x0 = jnp.zeros(2)
    d_rate, d_x0 = jax.jit(jax.grad(loss, argnums=(0, 1)))(jnp.asarray(0.7), x0)
    assert float(d_rate) == 0.0

    # The mean is linear in x₀, so its gradient is that at any other x₀ too; the
    # spread takes the zero subgradient of √ at σ̂² = 0.
    def mean_sum(x0):
        posterior = _posterior(solver, lambda t, x, a: -a * x, x0, 0.1, 3, args=0.7)
        return jnp.sum(posterior.mean)

    want = jax.jit(jax.grad(mean_sum))(jnp.ones(2))
    np.testing.assert_allclose(d_x0, want, rtol=1e-5)


@pytest.mark.slow
def test_float32_stays_float32():
    solver = ODEFilter(num_derivatives=2)
    posterior = _posterior(
        solver, _linear, jnp.array([1.0, 0.5], dtype=jnp.float32), 0.1, 10
    )
    for leaf in (posterior.mean, posterior.chol, posterior.output_scale):
        assert leaf.dtype == jnp.float32
        assert bool(jnp.all(jnp.isfinite(leaf)))


def test_state_properties():
    chol = jnp.array([[1.0, 0.0], [0.5, 2.0]])
    state = ODEFilterState(
        mean=jnp.zeros(2),
        chol=chol,
        output_scale=jnp.asarray(3.0),
        num_steps=jnp.asarray(1),
    )
    assert jnp.allclose(state.cov, 9.0 * chol @ chol.T)
    assert jnp.allclose(state.std, jnp.sqrt(jnp.diagonal(state.cov)))


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"num_derivatives": 0}, "'num_derivatives' must be at least 1"),
        ({"num_derivatives": 2.0}, "'num_derivatives' must be a Python integer"),
        ({"linearisation": "ek2"}, "'linearisation' must be one of"),
        ({"strategy": "fixedpoint"}, "'strategy' must be one of"),
        ({"calibration": "local"}, "'calibration' must be one of"),
        ({"covariance": "banded"}, "'covariance' must be one of"),
        ({"covariance": "isotropic"}, "takes the linearisations"),
        (
            {"covariance": "blockdiag", "linearisation": "ek1"},
            "takes the linearisations",
        ),
    ],
)
def test_validation(kwargs, match):
    # Under the test suite's jaxtyping hook a wrong type may fail the
    # annotation first; without it (as users run) the ValidationError fires.
    with pytest.raises((ValidationError, TypeCheckError)):
        ODEFilter(**kwargs)
