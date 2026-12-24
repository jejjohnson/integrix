# AGENTS.md

Standing instructions for **every** coding agent working in this repository (Claude Code, Copilot, Codex, Gemini, …). This is the single source of truth: `CLAUDE.md` and `.github/copilot-instructions.md` point here. Rules that matter only for some files are in `.claude/rules/`: see "Rules by path".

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
| `special` | special functions defined by an integral: `exprel`, (eˣ − 1)/x | geostack#326 (#111) |

### Boundaries

- **Core tier 1.** integrix imports functax (its rules) and gaussx (its solves), and extends diffrax. It never imports pipekit, pipekit-cycle, argminax, finitevolX or any GeoModels library; a model passes its integrand, measure or right-hand side in as an argument.
- **Who owns what** (integrix design decision 3). functax owns rules: a `Rule` is data, nodes and weights, with no `integrate` method. integrix owns every procedure that sums, scans, adapts or marches with them. Gaussian expectations with a closed rule (Gauss–Hermite, unscented, sigma points) stay in gaussx.
- **Steppers extend diffrax** (decision 8, [#18](https://github.com/jejjohnson/integrix/issues/18)). The eight single-step schemes subclass diffrax's solvers, so `diffeqsolve`, its controllers and its adjoints keep working; the multistep and split schemes are `AbstractStepper`s run by integrix's own `lax.scan` loop.
- **No dependency on quadax.** Its adaptive rules inform `integrix.adapt`, and its results appear only as references in tests.
- **The caller jits.** Library code is never wrapped in `jax.jit`; the caller jits once at the top.

Dependencies point one way. The consumers are finitevolX, sesmax, pipekit, plumax, radtrax, xrtoolz and vardax (their issues sit under [#9](https://github.com/jejjohnson/integrix/issues/9), [#10](https://github.com/jejjohnson/integrix/issues/10) and [#13](https://github.com/jejjohnson/integrix/issues/13)). Keep their imports working: a rename or removal of a public name goes through a deprecation (the old name keeps working with a `DeprecationWarning` that names the replacement for at least one release).

## Rules by path

Claude Code loads a rule file when it opens a matching file. With any other agent, read the file before you change anything on its paths.

| Before you change… | Read | It holds |
|---|---|---|
| `src/**`, `scripts/**` | [`.claude/rules/code.md`](.claude/rules/code.md) | What it is built on, Reuse before you write, The contracts, House style: Python, House style: JAX and Equinox |
| `src/**`, `scripts/**`, `docs/**`, `README.md`, `mkdocs.yml` | [`.claude/rules/maths.md`](.claude/rules/maths.md) | Maths notation |
| `tests/**` | [`.claude/rules/tests.md`](.claude/rules/tests.md) | What enforces them, Test tiers, Tests that assert on random draws |
| `docs/**`, `README.md`, `mkdocs.yml` | [`.claude/rules/docs.md`](.claude/rules/docs.md) | Prose and diagrams, Documentation |

## Reuse before you write

Before writing a helper, a validator, a rule, a stepper or an adjoint, find out whether it exists:

1. **Search the capability index.** [`docs/api/capabilities.md`](docs/api/capabilities.md) lists every public name once, at its public home, grouped by the module that defines it, with a one-line summary, and the top-level API of JAX, Equinox, diffrax, lineax, optimistix, functax and gaussx. It is generated (`uv run poe capabilities`) and checked by `tests/test_capabilities.py`, so it is current.
2. **Search the private helpers** in the table of `.claude/rules/code.md`: several invariants live in exactly one place each.
3. **If it is missing, add it to the area that owns the concept**, at the lowest layer every caller can reach, not inline in the one caller you have today; a helper two areas need goes into `integrix._src`.
4. **One object, one name.** A name means one thing across the package and its submodules (`tests/test_capabilities.py`); a deliberate exception is listed with its reason in `ALLOWED_SHARED_NAMES` in `scripts/capabilities.py`.

The table of what to use instead of the usual hand-written code is in [`.claude/rules/code.md`](.claude/rules/code.md), under the same heading.

## Recipes

The step-by-step recipes for the common jobs are the skills in `.claude/skills/<name>/SKILL.md`, plain Markdown that any agent can follow; the read-only reviewers are in `.claude/agents/`.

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

### Before every commit

While you work, run the tests of what you changed, once. Before the pull request, run the checks below once, from the repo root, and fix every failure. While you fix one, re-run only what failed; do not repeat a check that passed on the same files. For a bug that is hard to reproduce or a risky change, check as much as you need to.

1. `uv run poe test`: zero failures (doctests included); after changing a scheme, a gate or a ported suite, `uv run poe test-extended` too.
2. `uv run --group lint ruff check .`: the **entire** repo, which includes `tests/`, `scripts/` and the code cells of `docs/notebooks/*.ipynb`. Never lint a subdirectory: `ruff check src/integrix/` misses errors CI catches.
3. `uv run --group lint ruff format --check .`
4. `uv run poe typecheck` (`ty check src/integrix scripts`, as CI runs it).
5. After changing a public API: `uv run poe capabilities`, and the `docs/api` page.
6. After changing docs, docstrings, `mkdocs.yml` or `docs/myst.yml`: `uv run poe docs` (or at least `uv run poe docs-api` when only docstrings changed).
7. After changing a dependency: `uv lock`, and commit `uv.lock`.

If a check cannot run where you are, say which one and leave it to CI.

## How to work

- State your assumptions. If a request has several readings, name them; if something is unclear, stop and ask; say so when a simpler approach exists.
- Do what was asked, with the least code that solves it, in the style of the file you are in. If you notice other work worth doing, list it at the end and leave it alone.
- A bug fix or a feature comes with the test that would have caught it.

## Git, commits and pull requests

- **Never** push to or merge into `main` unless explicitly told to ("push to main", "merge to main"). Work on a feature branch and commit locally; never run `git push` unless asked. "Merge the branch" means push the feature branch, not merge into `main`. Confirm before any action that affects a shared branch.
- Commit messages and PR titles follow [Conventional Commits](https://www.conventionalcommits.org/) with a lowercase subject (`feat(rule): add …`); CI validates PR titles (`conventional-commits.yml`). Types: `feat`, `fix`, `docs`, `style`, `refactor`, `perf`, `test`, `build`, `ci`, `chore`, `revert`. Breaking changes use `!` and a `BREAKING CHANGE:` footer.
- **No AI attribution.** No `Co-Authored-By:` trailer for an AI on any commit and no "Generated with …" line in a PR description, unless the maintainer asks for one; keep human co-authors' trailers. The one standing request is the PR template's short "Who did the work" section, which names the model and harness when an agent did the work and is deleted otherwise.
- **PR descriptions are for a human who did not watch the work:** why first, a small before/after table, what stays the same, one or two bullets on how it was tested. Label behaviour as "Today (bug): …" and "After this PR: …". Link review comments rather than naming reviewers.
- Write one `Closes #N` line per issue.
- Releases are cut by release-please (`release-please-config.json`): it bumps the version and writes `CHANGELOG.md` from the `feat`, `fix`, `perf` and `revert` commits; don't bump versions by hand.
- **Never replace or remove an existing PR title or description.** An agent called for a small follow-up tends to write a fresh description scoped to its own work and silently discard the rest: read the existing description first and only append checklist items or update their status. Change the title only to fix a Conventional Commits violation.
- Code review follows [`CODE_REVIEW.md`](CODE_REVIEW.md); issues follow the label taxonomy and epic model in [`docs/contributing.md`](docs/contributing.md).
- After you fix a review comment, resolve its thread. Fix it in code and push the fix first; do not post a reply. Don't resolve threads you didn't address. Where GraphQL is refused (Claude's cloud sessions), use the GitHub tools the session offers for review threads.

## Plans

Plans and scratch design notes go in `.plans/` (gitignored, never committed); track work in GitHub issues. Draft a whole wave of issues from `docs/templates/wave-backlog.md` (see `docs/contributing.md`).
