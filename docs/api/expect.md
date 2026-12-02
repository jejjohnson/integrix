# Expectations

An expectation is an integral over a probability space, $\mathbb{E}[f] = \int f(x) p(x) \mathrm{d}x$, and each estimator here returns it with a standard error. `monte_carlo` averages draws $x_s \sim p$, given (a NumPyro posterior, say) or drawn from a sampler, with $\hat\sigma / \sqrt{S}$. `qmc` averages over $R$ randomly shifted copies of a Sobol (Joe–Kuo) or Halton point set, and takes its error from the spread of the shifted estimates. On a smooth integrand that error falls faster than $S^{-1/2}$. `importance` reweights draws from a proposal $q$ by $w_s = p(x_s) / q(x_s)$, self-normalised, so $p$ is needed only up to a constant. It reports the effective sample size $(\sum_s w_s)^2 / \sum_s w_s^2$, because heavy-tailed weights make the estimate unreliable long before its standard error looks large.

integrix averages; sampling from a posterior stays in NumPyro and pyrox.

The theory is in the [Expectations](../expectations/) chapter of the mathematical reference.

For integrands that underflow, two conveniences return log-integrals through `integrix.rule.log_integrate`. `log_gauss_hermite` computes $\log \mathbb{E}[f(Q)]$ for a lognormal $Q$ by Gauss–Hermite quadrature in $\log Q$, and `log_simpson` computes $\log \int_a^b f(q) \mathrm{d}q$ by Simpson's rule on a uniform grid in $\log q$, which resolves a lognormal body and a power-law tail alike.

Two diagnostics check importance weights. `effective_sample_size` is $(\sum_s w_s)^2 / \sum_s w_s^2$, computed from $\log w_s$ so no weight is exponentiated. `pareto_smoothed_log_weights` replaces the largest weights by the quantiles of a generalised Pareto distribution fitted to their tail (Vehtari et al.'s Pareto-smoothed importance sampling) and returns the tail shape $\hat{k}$, where $\hat{k} > 0.7$ means the importance estimate should not be trusted. Both are written in JAX and batch over leading axes, and `importance(..., diagnostics=True)` reports $\hat{k}$ as `pareto_k`.

Three names integrate a kernel against a Gaussian input $x \sim \mathcal{N}(\mu_x, \Sigma_x)$, the Gaussian-measure case of a kernel mean. `kernel_expectations` returns $\Psi_0 = \mathbb{E}[k(x, x)]$, $\Psi_1 = \mathbb{E}[k(x, Z)]$ and $\Psi_2 = \mathbb{E}[k(Z, x) k(x, Z)]$ by a gaussx rule (Gauss–Hermite, unscented, cubature, Taylor or Monte Carlo), evaluating the kernel once per point of the rule. `compute_psi_statistics` uses a kernel's closed forms when it implements the `AnalyticalPsiStatistics` protocol and falls back to `kernel_expectations` otherwise. The Gaussian is a `gaussx.GaussianState`; integrix adds no Gaussian class. These are the statistics that GPs at uncertain inputs need, and pyrox-gp builds its uncertain-input predictions on them.

::: integrix.expect
