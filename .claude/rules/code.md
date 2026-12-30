---
paths:
  - "src/**"
  - "scripts/**"
---

# Code

## What it is built on

Each foundation brings a rule. Breaking one runs fine on your example and fails in someone else's pipeline or in CI.

| Foundation | The package uses it for | The rule it brings |
|---|---|---|
| **JAX** | everything | Traceable: static shapes, no Python control flow on traced values, no host round-trips, no host RNG. `jit`, `vmap` and `grad` agree with an eager loop. |
| **Equinox** | results, steppers and adjoint options as `eqx.Module`s | Arrays are always leaves; configuration is `eqx.field(static=True)`. Field checks in `__check_init__`, checks on traced values with `eqx.error_if`. |
| **diffrax** (minor version pinned) | the solver protocol the steppers subclass, `diffeqsolve`, its controllers and adjoints | A stepper that subclasses a diffrax solver keeps its protocol exactly; the pin moves only with a test run of every stepper. |
| **functax** (`functax[jax]`) | rules: nodes and weights on intervals, cells and the sphere | integrix reads a rule's `nodes` and `weights`; it never builds a rule functax already has. |
| **gaussx**, **lineax**, **optimistix** | the linear and nonlinear solves of implicit steps | Solve, never invert; never `jnp.linalg.solve` or `inv`. |
| **einx** | reductions, contractions, broadcasts and rearranges | No `axis=`, `.T`, `reshape` or `[:, None]` on dense arrays. |
| **jaxtyping** | array annotations | Named dims from the shared vocabulary ("House style"); checked at runtime in tests through the import hook in `tests/conftest.py`. |
| **SciPy**, **quadax** (test group) | the references every rule, scan and stepper is tested against | Test references, never imported by `src/` (SciPy is installed anyway, as a dependency of JAX). |
| **pytest + `--doctest-modules`** | the suite and every docstring `Examples:` block | An example's expected output is what the code prints; a stale example is a failing test. |

## Reuse before you write

| You are about to write… | Use instead |
|---|---|
| Trapezoid, Simpson, Gauss–Legendre or Clenshaw–Curtis nodes and weights, a rule along a transect, the cell areas of a grid | functax's rules (`functax.quad`: `trapezoid`, `simpson`, `gauss_legendre`, `clenshaw_curtis`, `polyline`, `cell_area` in the grid's shape); never a private copy here |
| Gauss–Hermite, unscented or sigma-point expectations | gaussx |
| A hand-written average over posterior draws, `scipy.stats.qmc`, importance weights | `integrix.expect.monte_carlo`, `qmc`, `importance` (an `Expectation` with a standard error) |
| `scipy.integrate.quad`, `quadax.quadgk`, an integral to a tolerance inside a jitted model | `integrix.adapt.GaussKronrod` (an `Integral` with `error` and `converged`) |
| An endpoint singularity, an infinite limit, `quadax.quadts`, `scipy.integrate.romberg` | `integrix.adapt.TanhSinh`, `Romberg`; `cumulative_adaptive` for ∫ to each node |
| `jnp.trapezoid`, `np.trapz`, `jnp.sum(w * f)`, a weighted mean over a band | `integrix.rule.integrate` and `weighted_mean`, with a functax rule or a weights array |
| A long sum written left to right | `pairwise_sum` (`integrix._src.rule._pairwise`) |
| `cumulative_trapezoid`, a `cumsum` of trapezoid increments, optical depth from the top | `integrix.scan.cumulative` (with `reverse=True` from the far end) |
| Moving axes first, flattening node axes, normalising `axis` | `normalise_axes`, `nodes_first`, `move_first`, `move_back` (`integrix._src._axes`) |
| A square root whose argument can be zero under `grad` | `safe_sqrt` (`integrix._src._sqrt`) |
| A class with `nodes` and `weights` to pass a rule in | `RuleLike` (`integrix._typing`), which functax's `Rule` satisfies structurally |
| A new exception for bad input | `ValidationError` |
| `jnp.linalg.solve`, `jnp.linalg.inv`, a hand-rolled Newton or CG | lineax, optimistix or gaussx |
| A time-stepping loop around a diffrax solver | `diffrax.diffeqsolve` |
| An SSP-RK, RK4, IMEX or Adams–Bashforth step, a Butcher tableau | `integrix.march` (`RK3SSP`, `SSP_RK104`, `IMEX_SSP2`, `AB3Solver`, … and `rk3_ssp_step`, `imex_ssp2_step`, …) |
| A `dfx.LinearInterpolation` or `CubicInterpolation` of a sampled forcing, a diffrax path around a functax fit | `integrix.march.SampledPath`, with `imex_stepsize_controller(step_ts=path.ts)` |
| A `lax.scan` loop for a multistep, leapfrog or split-explicit scheme, history kept on a module | `integrix.march.AbstractStepper` and `run` (`AB2Solver`, `LeapfrogRAFSolver`, `SplitExplicitRKSolver`) |
| `jax.lax.stop_gradient` on a scan carry before the last k steps, mapping a pipekit adjoint spec to diffrax | `integrix.adjoint.truncated_scan` / `Truncated`, `to_diffrax_adjoint` |
| `jax.checkpoint` blocks over a `lax.scan`, a long rollout that runs out of memory in reverse mode | `integrix.adjoint.checkpointed_scan`, or `ix.march.run(..., adjoint=Checkpointed(every=k))` |
| Time in a state's float precision | `state_time_dtype` (`integrix._src.march._loop`) |
| `diffrax.KenCarp3()`, `KenCarp4()` or `KenCarp5()` (the default root finder rejects most steps), a CFL or diffusive step bound | `integrix.march.imex_solver` and `imex_stepsize_controller` (matrix-free Newton–GMRES, or dense with `matrix_free=False`), `stable_step` |
| `jnp.expm1(x) / x`, a series for (eˣ − 1)/x near 0 | `integrix.special.exprel` |
| `x.T`, `x.reshape(...)`, `x[:, None]`, `jnp.sum(x, axis=…)` | `einx.rearrange`, `einx.sum` and friends |

## The contracts

Everything composes because it keeps these contracts; the tests in "What enforces them" check most of them. The helpers named in contract 2 live in `tests/_harness.py` (#15).

### 1. Public functions and modules

- **Validate once, at the boundary.** A public function or module checks its inputs and raises `ValidationError` whose message names the argument: `'weights' must have one entry per node, got shape (4,) for 5 nodes`. Static checks go in `__check_init__`; checks on traced arrays use `eqx.error_if`, so they survive `jit`. Internal helpers assume well-formed data.
- **Pure and traceable.** Never mutate an input. An apply runs under `jit`, `vmap` and `grad` with static shapes.
- **Precision is the caller's.** Preserve the input dtype and never cast silently; create constants in the input's dtype (`jnp.asarray(c, dtype=x.dtype)`) or as Python scalars.
- **Documented.** Google-style docstring in the `python-style` layout: a one-line summary, the defining equation in Unicode (`eman-style-math`, no `$…$` in docstrings), `Algorithm:` for a function that implements a method, `Args:` (meaning and symbol, no type), `Returns:`, `Raises:` and an executable `Examples:` block whose outputs are shapes, `allclose` booleans or reprs, never raw floats.

### 2. Rules, scans and marches

- **Exactness and references.** A rule procedure integrates the polynomials its rule must integrate exactly to 1e-13 relative (gate G0-exact), and a trapezoid sum or scan equals `scipy.integrate.trapezoid` or `cumulative_trapezoid` to 1e-14 on random non-uniform nodes (G0-scipy).
- **Order of accuracy.** A stepper of order p shows a log–log error slope of p against h over a halving sequence (`assert_order`).
- **Long sums.** A sum over many samples is pairwise, not left to right, and its float32 result stays close to float64 (`assert_float32_drift`).
- **Statistics.** An estimator is accepted within a number of its own standard errors (`assert_within_stderr`), never a tolerance tuned on one draw.
- **Transforms.** `jit`, `vmap` and a Python loop agree (`assert_traces`); gradients match central differences (`assert_grad_matches_fd`).

### 3. Steppers (from Wave 1)

- A stepper that subclasses a diffrax solver keeps the protocol (`init`, `step`, `func`, `order`) and runs under `diffeqsolve`; an `AbstractStepper` carries its history in the loop carry, never on the module.

### 4. Exceptions

- Every error derives from `IntegrixError` **and** the closest standard-library exception, so `except ValueError` keeps working. A new error goes into `exceptions.py`, is exported, and joins the parametrised lists in `tests/test_exceptions.py`.

### The public API

- Logic lives in `integrix._src.<area>`; the public area module only re-exports, from its own sorted `__all__`. The top-level `integrix.__all__` holds only the exceptions and `__version__`; both stay sorted (ruff's `RUF022` and `test_all_is_sorted_and_unique` agree on the order, except when SCREAMING_CASE names such as `IMEX_SSP2` appear: `integrix.march` keeps plain `sorted()` order under a `# noqa: RUF022`).
- A new top-level module joins `SUBMODULES` (a subpackage joins `SUBPACKAGES`) in `tests/test_public_api.py`, and gets its own page in `docs/api/` (a `::: integrix.<module>` block), a `nav` entry in `mkdocs.yml` and a row in `docs/api/index.md`; a name on an existing module's page is picked up by its `:::` block.
- Run `uv run poe capabilities` after any public API change.
- Downstream agents read integrix through the Claude Code plugin in `plugins/integrix/` (published by `.claude-plugin/marketplace.json`). It is a shelf: `plugins/integrix/tree/shelf.toml` lists two listed skills, two units and one entry per job. When you add, rename or remove a public name, put it in an entry of `shelf.toml`, name it in that entry's file (`plugins/integrix/skills/<skill>/shelf/<entry>.md`) and run `uv run poe skill-shelf`. A new public module also gets a line under `[modules]`.
- `scripts/skill_shelf.py` is the copy of the shelf check that every GeoStack library carries: geostack owns it (`scripts/templates/skill_shelf.py` there) and rewrites it here with `python scripts/skill_tree.py --shelf-check integrix`, so never edit it in this repository. It is an exception to the `cyclopts` and `loguru` rule below, for that reason. The "Builds on" block at the end of each `SKILL.md` is generated by geostack too.
- Link prose to the API by the public name (``[`IntegrixError`](xref:api#integrix.IntegrixError)``), see "Documentation".

## House style: Python

`python-style` is the house style. Its general rules:

- Python 3.12+, `from __future__ import annotations` in every module, type hints on every public function, `X | None` over `Optional`, specific exceptions with `raise … from …`, pure functions with side effects isolated and explicit.
- Every module opens with a docstring saying what it holds, in one or two sentences.
- Docstrings follow the layout in "The contracts" above; `Examples:` gives two or three cases (typical, edge, composition), each building its own small data, and `References:` names the paper when one defines the method.
- Comments go above the line, never beside it. A mathematical line has its Unicode equation above it (`# x̄ = (1/N) ∑ᵢ xᵢ`), a long function is split into stages with step headers (`# --- whiten ---`), and every other comment says why, not what.
- Names are descriptive (`posterior_precision`, not `Lam`); the symbol lives only in the equation comment.
- One operation per line, no nested calls that hide an intermediate result, 88 columns.
- One package base error; subclasses are named by what failed.
- Extract only real duplicates (code that must change together); code that merely looks alike stays separate.

## House style: JAX and Equinox

integrix uses JAX, so the JAX/Equinox rules of `python-style` apply in full:

- **Layout.** Logic lives only under `integrix/_src/`; a public module only re-exports (`from integrix._src.rule._rule import integrate`). One concept per file: a protocol and its implementations share a file, and a file splits when a second concept appears, not at a line count.
- **Imports.** Modules under fixed aliases, never bare function imports: `import einx`, `import equinox as eqx`, `import jax`, `import jax.numpy as jnp`, `import lineax as lx`. jaxtyping names (`from jaxtyping import Array, Bool, Float, Int, PRNGKeyArray`) are the one exception.
- **Types and shapes.** Every array argument and return is annotated with jaxtyping and named dims (`Float[Array, "obs channel"]`); shapes live in types, never in comments. Dims come from the shared vocabulary of `python-style` (`sample`, `test`, `member`, `batch`, `time`, `cell`, `obs`, `channel`, `var`, `level`, `inducing`, `state`, `latent`, `param`); a integrix-specific dim is added to this list with the first module that needs it. Types are checked at runtime in tests only, through the jaxtyping import hook in `tests/conftest.py`.
- **Array operations.** einx for reductions, contractions, broadcasts and rearranges, never `axis=`, `.T`, `reshape` or `[:, None]`. einx is for dense arrays: a linear operator keeps its own methods (`.mv`, `.T`, the solve primitives) and is never materialised to use einx. Two axes of the same dim are named by role (`row col`, `next prev`), never `i j`. lineax for linear solves: solve, never invert.
- **Modules and functions.** Arrays live in `eqx.Module`s and are always leaves, never static fields; host-side records that are never traced are frozen dataclasses. Modules carry state, functions carry transforms. Fixed parameters (a stepper's order, a filter coefficient α) are fields; data goes into `__call__`. One parameterisation per module. Inputs that travel together form their own small module. Protocols are abstract modules with `eqx.AbstractVar`. Few positionals, the rest keyword-only after `*`. Updates go through public `with_*` methods: config fields with `dataclasses.replace` (so `__check_init__` re-runs), array leaves with `eqx.tree_at`. `vmap` sits outside `jacrev`.
- **PRNG keys** are keyword-only, named `key`, and last; split once at the top into one named key per stochastic stage.
- **Validation.** Static checks on fields in `__check_init__`; value checks on traced arrays with `eqx.error_if`.
- **Precision.** The caller decides: preserve the input dtype, never cast silently, and create constants in the input's dtype or as Python scalars. Tests that need float64 get it from `tests/conftest.py`.
- **Configuration.** Objects round-trip through `get_config()` / `from_config()`, with arrays excluded (strict JSON).
- **Tests.** Every public function gets four: a closed-form or SciPy reference at a stated tolerance in float64, hypothesis properties, a gradient check against central differences, and transform invariance (eager, `jit` and `vmap` agree with a Python loop). A stepper adds the order-of-accuracy slope; an estimator, the standard-error bound.

integrix departs from `python-style` in one place, on purpose: every error inherits the closest standard-library exception as well as `IntegrixError` (an open question in `python-style`, settled here).

**CLIs and scripts** use `cyclopts` for arguments and `loguru` for output; never argparse, click, typer, progress `print`s or stdlib `logging`. For a repo script they are in the `dev` group already; for a package CLI they are runtime dependencies and need the usual discussion. One exception remains: `scripts/capabilities.py` still uses `argparse` and `print`; move it over when you next change it (`scripts/build_docs.py` shows the pattern: a `cyclopts.App` with `@app.default`, and `loguru` for every message).
