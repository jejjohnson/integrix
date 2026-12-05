"""Tests for the exception hierarchy.

The hierarchy is part of the public contract: downstream code catches these,
so a change in the inheritance graph is a breaking change.
"""

from __future__ import annotations

import pytest

from integrix import ConvergenceError, IntegrixError, ValidationError


@pytest.mark.parametrize("error", [ConvergenceError, ValidationError])
def test_every_error_derives_from_the_base(error: type[Exception]) -> None:
    assert issubclass(error, IntegrixError)


@pytest.mark.parametrize(
    ("error", "stdlib_base"),
    [(ConvergenceError, RuntimeError), (ValidationError, ValueError)],
)
def test_errors_alias_the_closest_stdlib_exception(
    error: type[Exception], stdlib_base: type[Exception]
) -> None:
    assert issubclass(error, stdlib_base)
