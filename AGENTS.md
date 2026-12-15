# AGENTS.md

Standing instructions for **every** coding agent working in this repository (Claude Code, Copilot, Codex, Gemini, …). This is the single source of truth: `CLAUDE.md` and `.github/copilot-instructions.md` point here.

The house style (Python, maths notation, prose, pseudocode, reports) comes from the maintainer's personal skills in [jejagents](https://github.com/jejjohnson/jejagents); "House style" and "Personal skills" below say which skill covers what and carry the essentials, so an agent without those skills installed can still follow them.

## What this repo is

integrix is the GeoStack's integration library. It computes one integral, I = ∫ f dμ, in three ways: a rule (weights against samples), a scan (a cumulative integral) or a march (a time stepper, where the integrand depends on the solution). Adaptivity and adjoints are shared by all three.

The design lives in the geostack repository, in [`docs/design/libraries/integrix.md`](https://github.com/jejjohnson/geostack/blob/main/docs/design/libraries/integrix.md) and [`integrix_details.md`](https://github.com/jejjohnson/geostack/blob/main/docs/design/libraries/integrix_details.md). The backlog is six wave epics, [#8](https://github.com/jejjohnson/integrix/issues/8) to [#13](https://github.com/jejjohnson/integrix/issues/13), under [geostack#136](https://github.com/jejjohnson/geostack/issues/136). The issues are newer than the design page where the two disagree, so read the live issue before starting work.

People build on this package, so **the package is a library of primitives**: new code composes what is here, and anything genuinely new lands where the next person will find and reuse it.

It is one package, `src/integrix/`. Logic lives in `integrix._src.<area>`, and each area has one public module that only re-exports it. The top-level `integrix.__all__` holds the exceptions and `__version__`; everything else is reached through its area module (`integrix.rule`, `integrix.scan`, …). Imports only point down this table, and each area module appears with the first feature issue that needs it:

| Module | Owns | Lands in |
|---|---|---|
| `_typing.py` | PEP 695 aliases and protocols shared across areas (`Axes`, `RuleLike`) | #14, #16 |
| `exceptions.py` | `IntegrixError` and its subclasses `ValidationError` (also a `ValueError`) and `ConvergenceError` (also a `RuntimeError`) | #14, #137 |
| `rule` | `Integral`, `integrate` and `weighted_mean`: weights against samples over one axis or several | Wave 0 (#16) |
| `scan` | `cumulative`: running integrals, forward and reverse, by `associative_scan` | Wave 0 (#17) |
| `march` | the steppers: eight diffrax solvers moved in from finitevolX, and `AbstractStepper` with its own loop for AB2, leapfrog-RAF and split-explicit; IMEX and step-size control | Wave 1 (#19, #20, #21) |
| `adjoint` | `Checkpointed` and `Truncated` backward sweeps, reverse scans, `to_diffrax_adjoint` | Wave 2 (#22, #23) |
| `adapt` | adaptive Gauss–Kronrod, tanh–sinh, Romberg and cumulative adaptive integrals | Wave 3 (#24, #25) |
| `expect` | Monte Carlo, randomised quasi-Monte Carlo and importance-sampling expectations | Wave 4 (#27) |
| `operator` | integral operators: a kernel summed against a rule at any targets, its adjoints and FFT form; Fredholm equations of the second kind; Volterra operators | geostack#372 (#135, #137, #138) |
| `green` | free-space Green's kernels (Poisson, screened Poisson, heat) with cell averages, and `green_operator` | geostack#372 (#136) |

### Boundaries

- **Core tier 1.** integrix imports functax (its rules) and gaussx (its solves), and extends diffrax. It never imports pipekit, pipekit-cycle, argminax, finitevolX or any GeoModels library; a model passes its integrand, measure or right-hand side in as an argument.
- **Who owns what** (integrix design decision 3). functax owns rules: a `Rule` is data, nodes and weights, with no `integrate` method. integrix owns every procedure that sums, scans, adapts or marches with them. Gaussian expectations with a closed rule (Gauss–Hermite, unscented, sigma points) stay in gaussx.
- **Steppers extend diffrax** (decision 8, [#18](https://github.com/jejjohnson/integrix/issues/18)). The eight single-step schemes subclass diffrax's solvers, so `diffeqsolve`, its controllers and its adjoints keep working; the multistep and split schemes are `AbstractStepper`s run by integrix's own `lax.scan` loop.
- **No dependency on quadax.** Its adaptive rules inform `integrix.adapt`, and its results appear only as references in tests.
- **The caller jits.** Library code is never wrapped in `jax.jit`; the caller jits once at the top.

Dependencies point one way. The consumers are finitevolX, sesmax, pipekit, plumax, radtrax, xrtoolz and vardax (their issues sit under [#9](https://github.com/jejjohnson/integrix/issues/9), [#10](https://github.com/jejjohnson/integrix/issues/10) and [#13](https://github.com/jejjohnson/integrix/issues/13)). Keep their imports working: a rename or removal of a public name goes through a deprecation (the old name keeps working with a `DeprecationWarning` that names the replacement for at least one release).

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

Before writing a helper, a validator, a rule, a stepper or an adjoint, find out whether it exists:

1. **Search the capability index.** [`docs/api/capabilities.md`](docs/api/capabilities.md) lists every public name once, at its public home, grouped by the module that defines it, with a one-line summary, and the top-level API of JAX, Equinox, diffrax, lineax, optimistix, functax and gaussx. It is generated (`uv run poe capabilities`) and checked by `tests/test_capabilities.py`, so it is current.
2. **Search the private helpers** in the table below: several invariants live in exactly one place each.
3. **If it is missing, add it to the area that owns the concept**, at the lowest layer every caller can reach, not inline in the one caller you have today; a helper two areas need goes into `integrix._src`.
4. **One object, one name.** A name means one thing across the package and its submodules (`tests/test_capabilities.py`); a deliberate exception is listed with its reason in `ALLOWED_SHARED_NAMES` in `scripts/capabilities.py`.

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
| `diffrax.KenCarp3()` on a large field, a CFL or diffusive step bound | `integrix.march.imex_solver` and `imex_stepsize_controller` (matrix-free Newton–GMRES), `stable_step` |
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

## What enforces them

Most rules here are tests, so CI tells you when one breaks. Read a test's docstring before changing what it checks.

| Test | Enforces |
|---|---|
| `tests/test_public_api.py` | `__all__` sorted, unique and importable; `SUBMODULES` and `SUBPACKAGES` are exactly the modules and packages; every module declares a sorted `__all__`; the `py.typed` marker ships; `__version__` is dotted |
| The `base-install` job in `environments.yml` | A fresh `pip install .` (no test group) has no quadax or hypothesis, and `integrix` imports there |
| `tests/test_capabilities.py` | `docs/api/capabilities.md` is current; no name is bound to two different objects |
| `tests/test_plugin_skill.py` | The plugin's shelf (`plugins/integrix/tree/shelf.toml`): every public name of every public module is in exactly one entry whose file names it; the generated parts of each `SKILL.md` are current; every `integrix.module.name` the plugin writes is public |
| `tests/test_plugin_examples.py` | Every `python` block of the plugin runs (slow tier) |
| `--doctest-modules` on `src/integrix` (`addopts`) | Every docstring `Examples:` block runs and prints what it says |
| `tests/test_exceptions.py` | The hierarchy: every error is a `IntegrixError` and its stdlib base |
| `tests/test_build_docs.py` | The two-tool docs pipeline: inventory parsing, anchor repair, link checking, the inventory port and the absolute nav URL in `docs/myst.yml`, the files copied to the site root (`ROOT_FILES`) |
| `[tool.coverage.report] fail_under = 90` | Coverage of `src/integrix` in the unit tier's run in CI |
| `strict_markers = true` | Only the registered tier markers (`slow`, `integration`) exist |
| ruff (`select = E, F, I, UP, B, SIM, RUF`), ty | Lint (the whole repo, notebook code cells included), format, types on `src/integrix` and `scripts` |

## Recipes

Step-by-step recipes for the common jobs live as plain Markdown in `.claude/skills/<name>/SKILL.md` (Claude Code loads them automatically; any agent can read and follow them), and two read-only review checklists in `.claude/agents/`:

| Job | Recipe |
|---|---|
| Add a procedure that sums or scans with a rule | `add-rule-procedure` |
| Add a time stepper | `add-stepper` |
| Add or update a guide page (MyST prose) | `add-guide-page` |
| Add or update an example notebook | `add-notebook` |
| Verify before a PR | `pre-pr-check` |
| Review a change | `integrix-review` (+ the read-only `.claude/agents/reuse-reviewer.md` and `numerics-reviewer.md`) |
| Write a squash commit message | `squash-commit` |
| Link GitHub issues | `link-gh-issues` (templates in `.github/ISSUE_TEMPLATE/`; `uv run poe gh-labels`, `gh-sub`, `gh-block`, `gh-show`) |

Downstream projects get the Claude Code plugin in `plugins/integrix/`: two skills (`quadrature-and-expectations-with-integrix`, `time-stepping-with-integrix`) and the read-only `integrix-reuse-reviewer` agent, published by `.claude-plugin/marketplace.json`. There is no `llms.txt` yet.

## Working in the repo

Always run Python tools through `uv run` (never the system Python); `git`, `ls` and other non-Python commands need no `uv run`.

```bash
uv run poe                  # list every task (they live in [tool.poe.tasks] in pyproject.toml)
uv run poe install          # uv sync --all-groups + pre-commit hooks
uv run poe test             # the unit tier: unmarked tests and doctests, no coverage (the inner loop)
uv run poe test-docs        # the docs tier: tests that read a README, a page or a notebook
uv run poe test-extended    # the slow and integration tiers, where the gates live (CI runs them after the merge)
uv run poe test-all         # every tier
uv run poe lint             # ruff check .   (entire repo)
uv run poe format           # ruff format . && ruff check --fix .
uv run poe typecheck        # ty check src/integrix scripts (what CI runs)
uv run poe check            # lint + format-check + typecheck + the unit tier (what every PR checks)
uv run poe capabilities     # regenerate docs/api/capabilities.md
uv run poe skill-shelf      # regenerate the generated parts of the plugin's skills
uv run poe docs             # build both docs halves into public/ and check every link
uv run poe docs-check       # strict validation of both halves, no themed render
uv run poe docs-api         # Zensical API reference only (zensical build --strict)
uv run poe docs-serve       # build, then serve public/ at :8000
uv run poe precommit        # every pre-commit hook on every file
uv run poe build            # wheel + sdist into dist/
```

Extra arguments after a task name are passed to its command (`uv run poe test tests/test_exceptions.py -k stdlib`).

A partial run never reaches the coverage gate; `ci.py` passes `--no-cov` outside CI, and a plain `pytest` does not measure coverage:

```bash
uv run pytest tests/test_exceptions.py::test_every_error_derives_from_the_base -v
```

### Test tiers

The tiers, their names and the workflows are the same in every repository of the stack; the rules are in geostack's [testing strategy](https://github.com/jejjohnson/geostack/blob/main/docs/design/testing_strategy.md).

- **Unmarked (unit):** offline, deterministic, at most 5 s. The job summary lists every test over that, and CI fails one that takes over 10 s in a file the pull request changes. The margin is for slow runners and for compilation, which the first test to need a function pays for.
- **`@pytest.mark.docs`:** reads a README, a docs page, a notebook or a skill card. A docs-only pull request runs only these, so CI fails an unmarked test that opens such a file.
- **`@pytest.mark.slow`:** correct but over 5 s (an order-of-accuracy sweep, a long rollout, a hypothesis property sweep, a stiff solve). Make it smaller first. For a parametrised test, mark only the expensive cases (`pytest.param(..., marks=pytest.mark.slow)`). The gates (G0-exact, G0-scipy, G1-order, …) mostly live here.
- **`@pytest.mark.integration`:** parity with another library's suite (every `tests/**/test_ported_*.py` sets `pytestmark = pytest.mark.integration`), end-to-end workflows, external tools.
- **`@pytest.mark.validation`:** compares with a reference outside the repository: published numbers, data, another implementation.

| Event | Tiers |
|---|---|
| Pull request | unit and docs, by what changed |
| Pull request with the `ci:full` label (add it when a scheme, a gate or a ported suite changes) | slow and integration too |
| Push to main, or `gh workflow run ci.yml --ref <branch>` | unit, docs, slow, integration |
| Weekly (`full-tests.yml`) | all, on the lowest and the newest Python |

Coverage of the unit tier is gated by `fail_under` in `pyproject.toml`. A failure on main files an issue labelled `ci-failure`, and the next run that passes the same tests closes it. `uv run --script .github/scripts/ci.py plan origin/main` shows what a branch would run. What differs from other repositories goes in `[tool.geostack.ci]` in `pyproject.toml`; `ci.yml` and the `ci*.py` scripts are synced from pypackage_template and are never edited here. The bare install is checked by `environments.yml`. A new test goes into the cheapest tier that still checks what it must: a gate that needs a sweep is slow, the smoke test beside it is unit.

### Tests that assert on random draws

integrix's tests draw random nodes, samples and integrands, and the expectation tests draw Monte Carlo samples; JAX's 64-bit mode is on for the whole suite (`tests/conftest.py`).

- **Incidental randomness** (any draw would do): seed it (`random.Random(0)`, `numpy.random.default_rng(0)`, a fixed key) so a failure reproduces.
- **Sampling behaviour under test** (a Monte Carlo estimate, a statistical property): bound the statistic by its own sampling distribution (a number of standard errors, a test's p-value floor), not by a tolerance tuned on one draw, and say in a comment where the bound comes from.

### Before every commit

All of these must pass, from the repo root:

1. `uv run poe test`: zero failures (doctests included); after changing a scheme, a gate or a ported suite, `uv run poe test-extended` too.
2. `uv run --group lint ruff check .`: the **entire** repo, which includes `tests/`, `scripts/` and the code cells of `docs/notebooks/*.ipynb`. Never lint a subdirectory: `ruff check src/integrix/` misses errors CI catches.
3. `uv run --group lint ruff format --check .`
4. `uv run poe typecheck` (`ty check src/integrix scripts`, as CI runs it).
5. After changing a public API: `uv run poe capabilities`, and the `docs/api` page.
6. After changing docs, docstrings, `mkdocs.yml` or `docs/myst.yml`: `uv run poe docs` (or at least `uv run poe docs-api` when only docstrings changed).
7. After changing a dependency: `uv lock`, and commit `uv.lock`.

## Coding principles

1. **Think before coding.** State assumptions; if a request has several readings, name them instead of picking one silently; if something is unclear, stop and ask; push back when a simpler approach exists.
2. **Simplicity first.** The minimum code that solves the problem: no speculative features, no single-use abstractions, no configurability nobody asked for, no error handling for impossible cases.
3. **Surgical changes.** Touch only what the task needs; match the existing style; don't refactor or add docstrings to code you didn't change; remove only what your change made unused, and mention (don't delete) unrelated dead code.
4. **Goal-driven.** Turn the task into a check (a failing test, a reproduced bug, a closed form to match) and loop until it passes; for multi-step work, state the plan with a check per step.

These are the `karpathy-coding-principles` skill in four lines. When you suggest a change, propose the code; when you fix a bug or add a feature, add the test that checks it.

## House style

### Python

`python-style` is the house style. Its general rules:

- Python 3.12+, `from __future__ import annotations` in every module, type hints on every public function, `X | None` over `Optional`, specific exceptions with `raise … from …`, pure functions with side effects isolated and explicit.
- Every module opens with a docstring saying what it holds, in one or two sentences.
- Docstrings follow the layout in "The contracts" above; `Examples:` gives two or three cases (typical, edge, composition), each building its own small data, and `References:` names the paper when one defines the method.
- Comments go above the line, never beside it. A mathematical line has its Unicode equation above it (`# x̄ = (1/N) ∑ᵢ xᵢ`), a long function is split into stages with step headers (`# --- whiten ---`), and every other comment says why, not what.
- Names are descriptive (`posterior_precision`, not `Lam`); the symbol lives only in the equation comment.
- One operation per line, no nested calls that hide an intermediate result, 88 columns.
- One package base error; subclasses are named by what failed.
- Extract only real duplicates (code that must change together); code that merely looks alike stays separate.

### JAX and Equinox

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

### Maths notation

Maths follows `eman-style-math` in every format: the letter says what kind of object a symbol is, the subscript says which variable it belongs to, and every symbol is defined, with its shape, before it is used.

- **Code and docstrings:** Unicode only (x̄, σ², Σ⁻¹, ∑, 𝔼, ⊙), never `$…$`; identifiers stay ASCII.
- **MyST prose and MkDocs pages:** `$…$` and `$$…$$` with the kind-named macros (`\vect{x}`, `\gvect{\mu}`, `\mat{K}`, `\gmat{\Sigma}`). The macros are installed in `docs/myst.yml` (`math:`) and `docs/api/javascripts/mathjax.js`; regenerate both with the skill's `scripts/emit_macros.py` when the macros change.
- **GitHub issues and PRs:** expand the macros first (`scripts/expand_macros.py`), display maths in a `math` fence.
- **Everywhere:** each `$…$` expression on one source line; no spacing or sizing macros (`\,`, `\;`, `\quad`, `\qquad`, `\big`, `\tfrac`, `\boxed`, `\cdots`, `\operatorname`). Check a page with `uv run --with cyclopts --with loguru --with pyyaml python ~/.claude/skills/eman-style-math/scripts/check_math.py <file> --target myst` (the skill's scripts need those three packages, which this repo does not install).

### Prose and diagrams

- Markdown prose is never hard-wrapped: one line per paragraph or list item in docs, skills and agent instructions; issue bodies follow `report` (one sentence per line); PR text, one line per paragraph. Don't rewrap untouched text in a file you edit.
- Docs, READMEs and release notes written in the maintainer's voice follow `eman-prose-tech` (the docs register): plain words, "we" for the maintainers, parentheses rather than em dashes.
- Pseudocode in design pages, issues and READMEs follows `code-sketch`: a shapes header, the equation above each line, an aligned shape column and a status marker (`today (pkg)`, `proposed (X)`, `user`) on every call into the stack.
- Never draw ASCII box-and-arrow diagrams; use Mermaid (both docs halves render it). Directory trees stay plain text.

## Personal skills

The maintainer's skills live in [jejagents](https://github.com/jejjohnson/jejagents) and install into `~/.claude/skills/` with its `install.sh`. Use them when they are installed; the sections above carry what an agent without them needs. Where a skill and this file disagree, this file wins: it records the template's deliberate departures.

| Job | Skill |
|---|---|
| Write, review or refactor Python | `python-style` |
| Maths in docstrings, docs pages, issues or PRs | `eman-style-math` |
| Pseudocode in a design page, issue or README | `code-sketch` |
| Prose in the maintainer's voice (docs, README, release notes, PR descriptions) | `eman-prose-tech` |
| Write up a research, feature, bug, design, epic or chore report | `report`, then file it with `gh-issue` |
| File or link issues in another of the maintainer's repos | `gh-issue` (in this repo, `link-gh-issues` follows it) |
| A derivation walkthrough for the docs | `derivation`, with `derivation-myst` for a page in `docs/` |
| A learning explainer page | `explainer` |
| General coding discipline | `karpathy-coding-principles` ("Coding principles" above) |

## Git, commits and pull requests

- **Never** push to or merge into `main` unless explicitly told to ("push to main", "merge to main"). Work on a feature branch and commit locally; never run `git push` unless asked. "Merge the branch" means push the feature branch, not merge into `main`. Confirm before any action that affects a shared branch.
- Commit messages and PR titles follow [Conventional Commits](https://www.conventionalcommits.org/) with a lowercase subject (`feat(rule): add …`); CI validates PR titles (`conventional-commits.yml`). Types: `feat`, `fix`, `docs`, `style`, `refactor`, `perf`, `test`, `build`, `ci`, `chore`, `revert`. Breaking changes use `!` and a `BREAKING CHANGE:` footer.
- **No AI attribution.** No `Co-Authored-By:` trailer for an AI on any commit and no "Generated with …" line in a PR description, unless the maintainer asks for one; keep human co-authors' trailers. The one standing request is the PR template's short "Who did the work" section, which names the model and harness when an agent did the work and is deleted otherwise.
- **PR descriptions are for a human who did not watch the work:** why first, a small before/after table, what stays the same, one or two bullets on how it was tested. Label behaviour as "Today (bug): …" and "After this PR: …". Link review comments rather than naming reviewers.
- Write one `Closes #N` line per issue.
- Releases are cut by release-please (`release-please-config.json`): it bumps the version and writes `CHANGELOG.md` from the `feat`, `fix`, `perf` and `revert` commits; don't bump versions by hand.
- **Never replace or remove an existing PR title or description.** An agent called for a small follow-up tends to write a fresh description scoped to its own work and silently discard the rest: read the existing description first and only append checklist items or update their status. Change the title only to fix a Conventional Commits violation.
- Code review follows [`CODE_REVIEW.md`](CODE_REVIEW.md); issues follow the label taxonomy and epic model in [`docs/contributing.md`](docs/contributing.md).

### Pull Request Review Comments

Fix a review comment in code, push the fix to the PR branch, then resolve its thread; don't post a reply comment. Don't resolve threads you didn't address.

```bash
# 1. List the review threads and their IDs
gh api graphql -f query='
  query($owner: String!, $repo: String!, $pr: Int!) {
    repository(owner: $owner, name: $repo) {
      pullRequest(number: $pr) {
        reviewThreads(first: 100) {
          nodes { id isResolved comments(first: 1) { nodes { body path line } } }
        }
      }
    }
  }' -f owner=OWNER -f repo=REPO -F pr=PR_NUMBER

# 2. Resolve an addressed thread
gh api graphql -f query='mutation($threadId: ID!) {
  resolveReviewThread(input: {threadId: $threadId}) { thread { isResolved } } }' \
  -f threadId=THREAD_ID
```

GraphQL is blocked in Claude sessions; there, and whenever the `gh` CLI is unavailable, use the GitHub MCP tools for the same operations (they can resolve review threads).

## Documentation

The docs are built by **two tools** and deployed as one site (`docs/README.md` has the rationale); `docs.yml` builds them on every PR and push to `main`, and `pages.yml` deploys `public/` to GitHub Pages from `main`.

| Half | Tool | Source | Deployed at |
|---|---|---|---|
| Prose — home, guides, example notebooks | mystmd | `docs/*.md`, `docs/guide/`, `docs/notebooks/` (toc in `docs/myst.yml`) | `/` |
| API reference | Zensical + mkdocstrings | `docs/api/` (`docs_dir` in `mkdocs.yml`) | `/reference/` |

`uv run poe docs` runs `scripts/build_docs.py`: it builds the API with `zensical build --strict` (Zensical reads `mkdocs.yml`), serves `site/` on port 8910 so mystmd can read its `objects.inv` (mystmd loads inventories only over http), runs `myst build --html --strict`, rewrites the localhost API URLs to `/reference/`, repairs anchors lowercased by mystmd's `$`-expansion bug, and fails if any internal link in the assembled `public/` site does not resolve. mystmd is a Node CLI (`npm install -g mystmd`), not a uv dependency; if its theme download is blocked, `docs/README.md` says how to build against a local clone of the theme.

- **Prose is MyST Markdown**, not MkDocs-Material syntax: `:::{note}`, `:::{tab-set}`, `:::{dropdown}` directives, not `!!!` / `===` / `???`.
- **Link to the API** with the `xref:` protocol and the **top-level** exported name: ``[`IntegrixError`](xref:api#integrix.IntegrixError)``, not `integrix.exceptions.IntegrixError` (mystmd lowercases `$`-abbreviated anchors; see `docs/README.md`). A missing target fails `myst build --strict`.
- **URLs are flat**: a page's URL is its basename, with `_` turned into `-` (`guide/quickstart.md` → `/quickstart/`, `notebooks/gap_fill.ipynb` → `/gap-fill/`), so keep basenames unique across `docs/`, `docs/guide/` and `docs/notebooks/`; frontmatter `slug:` is ignored.
- **Site-nav URLs stay absolute** (`site.nav` in `docs/myst.yml`): the theme prefixes root-relative ones with `BASE_URL` a second time (`tests/test_build_docs.py` checks it).
- **API pages** (`docs/api/*.md`) are MkDocs-format pages, built by Zensical (which runs only the plugins it supports and ignores the rest silently; check its plugin list before adding one): prose plus `:::` blocks, `!!!` admonitions, listed in the `nav` of `mkdocs.yml`; docstrings are Google style (`docstring_style: google`) with Unicode maths; maths in the API pages themselves goes through MathJax (`pymdownx.arithmatex`), with the `eman-style-math` macros loaded by `docs/api/javascripts/mathjax.js`.
- **Notebooks** in `docs/notebooks/` are committed as executed `.ipynb` files, authored as jupytext percent `.py` and deleted after conversion; mystmd renders the stored outputs without re-executing, so each must be listed in the `docs/myst.yml` toc. Figures render inline with `plt.show()`: no `savefig`, no committed PNGs. `notebooks/` at the root holds scratch notebooks, outside the docs. Full standards: `.github/instructions/docs-examples.instructions.md`.

## Plans

Plans and scratch design notes go in `.plans/` (gitignored, never committed); track work in GitHub issues. Draft a whole wave of issues from `docs/templates/wave-backlog.md` (see `docs/contributing.md`).
