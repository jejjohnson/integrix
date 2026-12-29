# Marches

A march steps a solution in time, $\vect{y}_{n+1} = \Phi(\vect{y}_n, t_n, h)$. The single-step schemes are diffrax solvers (design decision 8), so `diffrax.diffeqsolve` runs them with its step-size controllers, `SaveAt` and adjoints. Schemes without an embedded error estimate (`ForwardEulerDfx`, `RK4Classic`, `SSP_RK104`, `AB3Solver`) run under constant steps only, and an adaptive controller raises. The schemes that carry history between steps (`AB2Solver`, `LeapfrogRAFSolver`, `SplitExplicitRKSolver`) are `AbstractStepper`s instead. `run` marches them with `jax.lax.scan`, keeping the history in the loop carry, never on the module, and it also accepts the diffrax solvers, so one entry point covers every stepper. Its `adjoint=` takes `integrix.adjoint.Checkpointed` or `Truncated` for long rollouts. Each scheme also has a pure step function for an autonomous right-hand side $f(\vect{y})$.

For a model with a stiff term, `imex_solver` returns diffrax's `KenCarp3` (or `KenCarp4`, `KenCarp5` with `order`) with a matrix-free Newton–GMRES implicit stage, or a dense one with `matrix_free=False`; use it rather than `diffrax.KenCarp3()`, whose default root finder rejects most steps, `imex_stepsize_controller` the PID controller to run it under, and `stable_step` the forward-Euler CFL bound $h \le \text{CFL} / (\sum_i \lvert u_i \rvert / \Delta x_i + 2 \sum_i K_i / \Delta x_i^2 + 8 K_4 (\sum_i 1 / \Delta x_i^2)^2)$ for speeds $u_i$, diffusivities $K_i$ and a biharmonic diffusivity $K_4$, which traces.

Semi-Lagrangian advection reads the old field at departure points: `departure_points` integrates the trajectory back from each node with the midpoint rule, $\vect{x}_d = \vect{x} - h \vect{u}(t + h/2, (\vect{x} + \vect{x}_d)/2)$, and `semi_lagrangian_step` (or `SemiLagrangianSolver` under `diffeqsolve`) reads the field there with any functax interpolation plan the caller passes in. It has no CFL limit and no grid of its own.

`SampledPath` is a functax fit of samples $(t_k, \vect{u}_k)$ as a diffrax path, so any functax 1-D scheme can force an ODE or drive a CDE. A step that straddles a sample loses order there, so `imex_stepsize_controller(step_ts=path.ts)` makes the adaptive steps land on the samples.

`DiffraxForwardModel` is one `diffeqsolve`, of an ODE or an SDE, as a forward model: `step(state, dt)` for an assimilation cycle, and `as_dynamics()` with an explicit span for a filter. Its adjoint is a diffrax adjoint, or a pipekit-cycle spec that `to_diffrax_adjoint` resolves.

`taylor_coefficients` gives the state of an initial-value problem and its first $q$ time derivatives at $t_0$ by Taylor-mode automatic differentiation, which a probabilistic ODE solver needs to start from.

`ODEFilter` is that solver, an `AbstractStepper` for `run`: it conditions the state and its first $q$ derivatives, under a $q$-times integrated Wiener prior, on the ODE's residual at each step, and returns a Gaussian over the solution whose covariance estimates the error of the time stepping. `ODEFilter.solution` turns the saved steps into the posterior, with the calibrated scale and, for the smoother, the backward chain as arrays (`ODEFilterState`). Its covariance is dense, or for a large state isotropic (EK0) or block-diagonal (EK0 or diagonal EK1), which cost a step linear in $D_x$. Every Kalman step is gaussx's square-root form, and probdiffeq is its test oracle.

The steppers moved in from finitevolX at `82090a3`, the IMEX solver and step control from sesmax-core at `f08f59d`, and `DiffraxForwardModel` from pipekit-jax at `5fb9a12`, with their interfaces unchanged; the source libraries' tests run against them (gate G1-port).

The theory is in the [Marches](../marches/) chapter of the mathematical reference.

::: integrix.march
