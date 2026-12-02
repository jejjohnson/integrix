"""Expectations: 𝔼[f] by Monte Carlo, randomised QMC and importance sampling.

Each estimator returns an `Expectation` with a standard error. `monte_carlo`
averages draws already made (NumPyro's posterior samples, say) or drawn from
a sampler; `qmc` averages over randomly shifted Sobol or Halton points;
`importance` reweights draws from a proposal. `log_gauss_hermite` and
`log_simpson` return log-integrals for heavy-tailed integrands that underflow.
`effective_sample_size` and `pareto_smoothed_log_weights` diagnose importance
weights. `kernel_expectations` and `compute_psi_statistics` integrate a
kernel against a Gaussian input, the Ψ statistics of uncertain-input GPs.
`bayes_quad` returns an integral with a posterior standard deviation from a
few evaluations, against a measure (`Box`, `WeightedBox`, `Sphere`,
`Empirical` or a `gaussx.GaussianState`), through `kernel_mean` and
`initial_error`; `rule_error` scores any rule against the same measure.
integrix averages; sampling from a posterior stays in NumPyro and pyrox.
"""

from __future__ import annotations

from integrix._src.expect._bayes_quad import (
    KernelLike,
    bayes_quad,
    initial_error,
    kernel_mean,
    rule_error,
)
from integrix._src.expect._diagnostics import (
    effective_sample_size,
    pareto_smoothed_log_weights,
)
from integrix._src.expect._expectation import (
    Expectation,
    importance,
    monte_carlo,
    qmc,
)
from integrix._src.expect._kernel_expectations import (
    AnalyticalPsiStatistics,
    compute_psi_statistics,
    kernel_expectations,
)
from integrix._src.expect._log import log_gauss_hermite, log_simpson
from integrix._src.expect._measures import Box, Empirical, Sphere, WeightedBox


__all__ = [
    "AnalyticalPsiStatistics",
    "Box",
    "Empirical",
    "Expectation",
    "KernelLike",
    "Sphere",
    "WeightedBox",
    "bayes_quad",
    "compute_psi_statistics",
    "effective_sample_size",
    "importance",
    "initial_error",
    "kernel_expectations",
    "kernel_mean",
    "log_gauss_hermite",
    "log_simpson",
    "monte_carlo",
    "pareto_smoothed_log_weights",
    "qmc",
    "rule_error",
]
