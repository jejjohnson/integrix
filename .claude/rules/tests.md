---
paths:
  - "tests/**"
---

# Tests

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
| `strict_markers = true` | Only the registered markers (`docs`, `slow`, `integration`, `validation`) exist |
| ruff (`select = E, F, I, UP, B, SIM, RUF`), ty | Lint (the whole repo, notebook code cells included), format, types on `src/integrix` and `scripts` |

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
